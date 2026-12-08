# Copyright 2026, Lawrence Livermore National Security, LLC and MADA contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Open WebUI pipe that runs MADA's orchestrator.

Open WebUI stores a one-line function that imports `Pipe` from here (see `main.PIPE_SOURCE`),
so the code lives in the MADA package. One orchestrator is created per config file and model, on
the first message, and shared by all chats. Each Open WebUI chat is a MADA chat session.

The model picker shows MADA with the config's model, plus the other chat models the provider
lists at `<base_url>/models`; those run the same agents with that model. The MODELS valve
narrows the list.

Tool calls, including the MCP tools specialist agents call, arrive as `ToolEvent`s from
`mada.core.tool_events` and are shown as collapsible blocks, with pictures and viewers in the chat.
"""

from __future__ import annotations

import asyncio
import fnmatch
import functools
import json
import logging
import os
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

from openai import (
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    DefaultAsyncHttpxClient,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import BaseModel, Field

from mada.core import load_config_from_json
from mada.core.config import OpenAIModelConfig, OrchestrationConfig
from mada.core.orchestration.stream_events import (
    InternalError,
    error_message,
    response_replacement,
    tool_call_name,
)
from mada.core.orchestrator import MADAOrchestrator
from mada.core.skills.skill_setup import initialize_skill_state
from mada.core.tls import resolve_httpx_verify_value
from mada.core.tool_events import ToolEvent, collect_tool_events
from mada.interfaces.startup_errors import format_startup_error_message

LOG = logging.getLogger(__name__)

CONFIG_ENV = "MADA_OPENWEBUI_CONFIG"
DEFAULT_PIPE = "mada"  # the config's own model
# OpenAI lists embedding, speech, image and dated snapshot models too; these aren't tried
_NOT_CHAT = re.compile(
    r"embedding|tts|whisper|transcribe|audio|realtime|dall-e|image|moderation|sora|"
    r"search|computer-use|deep-research|instruct|babbage|davinci|-\d{4}(-\d{2}-\d{2})?$"
)
SESSION_PREFIX = "openwebui-"

# Agent-as-tool mode also reports tool calls as "\n[Calling: name]\n" text chunks; tool events
# replace those here.
_CALLING = re.compile(r"^\s*\[Calling: (?P<name>.+?)\]\s*$")
RESULT_LIMIT = 4000  # characters of a tool result shown in the chat

_orchestrators: dict[tuple[str, str], MADAOrchestrator] = {}
_available: dict[str, list[str] | None] = {}
_lock = asyncio.Lock()


async def get_orchestrator(config_path: str, model: str = "") -> MADAOrchestrator:
    """
    Return the orchestrator for a config file, creating and connecting it the first time.
    `model` replaces the config's model.
    """
    async with _lock:
        if (config_path, model) in _orchestrators:
            return _orchestrators[(config_path, model)]
        config = load_config_from_json(config_path)
        if model:
            config.model.model = model
        skill_registry, skill_tools = initialize_skill_state(config)
        orchestrator = MADAOrchestrator(
            model_config=config.model,
            database_config=config.database,
            skill_registry=skill_registry,
            skill_tools=skill_tools,
            orchestration_config=config.orchestration or OrchestrationConfig(),
        )
        await orchestrator.__aenter__()
        try:
            status, _ = await orchestrator.initialize_orchestrator(
                config.agents, config.mcp_servers or {}, config.a2a_agents
            )
        except BaseException:
            await orchestrator.__aexit__(None, None, None)
            raise
        LOG.info(
            "MADA orchestrator (%s) ready for Open WebUI: %s",
            config.model.model,
            status,
        )
        _orchestrators[(config_path, model)] = orchestrator
        return orchestrator


def last_user_message(body: dict) -> str:
    """Text of the newest user message in an Open WebUI request body."""
    for message in reversed(body.get("messages", [])):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return str(content or "").strip()
    return ""


@functools.lru_cache
def config_model(config_path: str) -> Any:
    """The model config of a config file, or None if it can't be read."""
    try:
        return load_config_from_json(config_path).model
    except Exception:
        LOG.exception("Can't read the model from %s", config_path)
        return None


async def available_models(config_path: str) -> list[str] | None:
    """
    Chat models MADA can use with the config's provider and key, or None if they can't be
    listed (the request failed, or the provider isn't OpenAI-compatible). The provider lists
    models at `<base_url>/models`, including ones its Responses API, which MADA uses, doesn't
    serve (such as gpt-4), so each listed model is sent a short request first.
    """
    if config_path in _available:
        return _available[config_path]
    model = config_model(config_path)
    if not isinstance(model, OpenAIModelConfig):
        return None
    client = AsyncOpenAI(
        api_key=model.api_key,
        base_url=model.base_url,
        timeout=15,
        max_retries=0,
        http_client=DefaultAsyncHttpxClient(
            verify=resolve_httpx_verify_value(verify=model.verify)
        ),
    )
    try:
        async with client:
            listed = sorted([m.id async for m in client.models.list()])
            candidates = [name for name in listed if not _NOT_CHAT.search(name)]
            limit = asyncio.Semaphore(8)

            async def answers(name: str) -> bool:
                async with limit:
                    return await _answers(client, name)

            # a TaskGroup stops the other requests as soon as one finds the key unusable
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(answers(name)) for name in candidates]
    except* (AuthenticationError, PermissionDeniedError, RateLimitError) as errors:
        LOG.error(
            "The key can't be used at %s: %s", model.base_url, errors.exceptions[0]
        )
        _available[config_path] = None  # retrying won't help until the key changes
        tasks = None
    except* Exception:
        LOG.exception("Can't list the models at %s", model.base_url)
        tasks = None
    if tasks is None:
        return None
    names = [
        name for name, task in zip(candidates, tasks, strict=True) if task.result()
    ]
    _available[config_path] = names
    return names


async def _answers(client: AsyncOpenAI, model: str) -> bool:
    """Whether a model answers a Responses API request. Errors other than "no such model" count as yes."""
    try:
        await client.responses.create(
            model=model, input="Say OK.", max_output_tokens=16
        )
    except (NotFoundError, BadRequestError) as exc:
        if isinstance(exc, BadRequestError) and "model" not in str(exc).lower():
            return True
        LOG.info("Not offering %s: %s", model, exc)
        return False
    except RateLimitError as exc:
        if _out_of_credit(exc):
            raise
        LOG.warning("Couldn't try %s (rate limited), offering it anyway", model)
    except (AuthenticationError, PermissionDeniedError):
        raise
    except InternalServerError as exc:
        # a model that fails on "Say OK." will fail in the chat too
        LOG.warning(
            "Not offering %s: the provider failed on it (%s)", model, exc.status_code
        )
        return False
    except Exception as exc:  # noqa: BLE001 - timeouts don't rule a model out
        LOG.warning("Couldn't try %s, offering it anyway: %s", model, exc)
    return True


def _out_of_credit(exc: RateLimitError) -> bool:
    # OpenAI says 429 both for "slow down" and for "no credits left"
    return exc.code in (
        "insufficient_quota",
        "credit_balance_exhausted",
    ) or "insufficient_quota" in str(exc)


def match_models(names: str, available: list[str] | None) -> list[str]:
    """The available models matching comma-separated names, which may use wildcards."""
    models: list[str] = []
    for name in (n.strip() for n in names.split(",")):
        if name:
            models += [
                m for m in fnmatch.filter(available or [], name) if m not in models
            ]
    return models


def session_id_for(chat_id: str | None) -> str | None:
    """MADA session for an Open WebUI chat; None for temporary chats, which aren't saved."""
    if not chat_id or chat_id.startswith("local:"):
        return None
    return SESSION_PREFIX + chat_id


class Pipe:
    class Valves(BaseModel):
        CONFIG: str = Field(
            default="",
            description="MADA config file. Empty uses the one `mada openwebui` was started with.",
        )
        MODEL_NAME: str = Field(
            default="MADA", description="Name shown in the model picker"
        )
        MODELS: str = Field(
            default="",
            description="Comma-separated models to offer besides the config's own, from those "
            "the provider lists; wildcards allowed, `none` for none. Empty offers every chat model.",
        )

    def __init__(self):
        self.valves = self.Valves()

    def config_path(self) -> str:
        return self.valves.CONFIG.strip() or os.environ.get(CONFIG_ENV, "")

    async def models(self) -> list[str]:
        """
        Models offered besides the config's own: those the provider lists that match the
        MODELS names, which may use wildcards such as `gpt-5*`.
        """
        names = self.valves.MODELS.strip() or "*"
        if names.strip().lower() == "none":
            return []
        available = await available_models(self.config_path())
        return match_models(names, available)

    async def pipes(self) -> list[dict[str, str]]:
        name = self.valves.MODEL_NAME
        models = await self.models()
        if not models:
            return [{"id": DEFAULT_PIPE, "name": name}]
        model_config = config_model(self.config_path())
        default = model_config.model if model_config else ""
        return [
            {"id": DEFAULT_PIPE, "name": f"{name} ({default})" if default else name},
            *(
                {"id": model, "name": f"{name} ({model})"}
                for model in models
                if model not in (default, DEFAULT_PIPE)
            ),
        ]

    async def pipe(
        self,
        body: dict,
        __event_emitter__: Callable[[dict], Awaitable[None]] | None = None,
        __task__: str | None = None,
        __chat_id__: str | None = None,
    ) -> AsyncGenerator[str, None]:
        if __task__:
            # title, tags and follow-up generation: an empty reply makes Open WebUI fall
            # back to its defaults (the title becomes the first message) instead of running MADA
            yield ""
            return

        async def status(description: str, done: bool = False) -> None:
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {"description": description, "done": done},
                    }
                )

        message = last_user_message(body)
        config_path = self.config_path()
        # Open WebUI sends "<function id>.<pipe id>"
        model = str(body.get("model", "")).split(".", 1)[-1]
        if model == DEFAULT_PIPE:
            model = ""
        if not message:
            yield "There's no message to send to MADA."
            return
        if not config_path:
            yield (
                "**MADA isn't configured.** Start Open WebUI with `mada openwebui CONFIG_FILE`, "
                "or set the CONFIG valve of the MADA function."
            )
            return
        if model and model not in await self.models():
            yield f"**{model} isn't one of the models MADA offers.** Pick another in the model list."
            return

        await status(
            "Thinking" if (config_path, model) in _orchestrators else "Starting MADA"
        )
        try:
            orchestrator = await get_orchestrator(config_path, model)
        except Exception as exc:
            LOG.exception("MADA failed to start")
            yield f"**MADA could not start:** {format_startup_error_message(exc)}"
            await status("MADA could not start", done=True)
            return

        session_id = session_id_for(__chat_id__)
        queue: asyncio.Queue = asyncio.Queue()
        finished = object()

        async def produce() -> None:
            # runs in its own task, so the tool-event collector covers every agent it starts
            try:
                with collect_tool_events(queue.put):
                    async for chunk in orchestrator.process_message(
                        message,
                        isolated_session=True,
                        persistence_session_id=session_id,
                        stateless_session=session_id is None,
                    ):
                        await queue.put(chunk)
            except Exception as exc:
                LOG.exception("MADA failed while answering")
                await queue.put(InternalError(str(exc)))
            finally:
                await queue.put(finished)

        producer = asyncio.create_task(produce())
        try:
            while (item := await queue.get()) is not finished:
                render = (
                    self._render_tool if isinstance(item, ToolEvent) else self._render
                )
                async for text in render(item, status, __event_emitter__):
                    yield text
        finally:
            if not producer.done():
                producer.cancel()
            await status("Done", done=True)

    @staticmethod
    async def _render(chunk: Any, status, event_emitter) -> AsyncGenerator[str, None]:
        """Turn one orchestrator stream chunk into chat text and Open WebUI events."""
        error = error_message(chunk)
        if error is not None:
            yield f"\n\n**Error:** {error}"
            return
        replacement = response_replacement(chunk)
        if replacement is not None:
            # magentic mode can replace the whole answer streamed so far
            if event_emitter:
                await event_emitter(
                    {"type": "replace", "data": {"content": replacement}}
                )
            return
        if tool_call_name(chunk) is not None or (
            isinstance(chunk, str) and _CALLING.match(chunk)
        ):
            return  # shown by the tool events
        if chunk:
            yield str(chunk)

    @staticmethod
    async def _render_tool(
        event: ToolEvent, status, event_emitter
    ) -> AsyncGenerator[str, None]:
        """Show a tool call or its result, with any pictures and viewers."""
        where = f" ({event.agent})" if event.agent else ""
        if event.kind == "call":
            await status(f"Using {event.tool}{where}")
            yield details(
                f"Calling {event.tool}{where}", json.dumps(event.arguments, indent=2)
            )
            return
        title = f"{'Error from' if event.error else 'Result of'} {event.tool}{where}"
        yield details(title, pretty(event.result))
        for image in event.images:
            yield f"![{image['name']}](data:{image['mime']};base64,{image['base64']})\n\n"
        if event.html and event_emitter:
            await event_emitter({"type": "embeds", "data": {"embeds": event.html}})


def details(title: str, body: str) -> str:
    """A collapsible block. Open WebUI needs the tags on their own lines."""
    if len(body) > RESULT_LIMIT:
        body = body[:RESULT_LIMIT] + "\n..."
    return (
        f"\n<details>\n<summary>{title}</summary>\n\n```\n{body}\n```\n\n</details>\n\n"
    )


def pretty(text: str) -> str:
    """Indent JSON results; leave anything else as it is."""
    try:
        return json.dumps(json.loads(text), indent=2)
    except ValueError:
        return text
