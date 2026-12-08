# Copyright 2026, Lawrence Livermore National Security, LLC and MADA contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Tool-call events for interfaces that show tool activity.

Every agent MADA builds gets a `ToolEventMiddleware`. While an interface collects events
(`collect_tool_events`), each tool call is reported when it starts and again with its result,
including the MCP tools that specialist agents call. Pictures and HTML pages in a result go to
the interface and are replaced by a short note for the model. Without a collector the
middleware only passes the call through.
"""

from __future__ import annotations

import contextvars
import json
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from agent_framework import Content, FunctionInvocationContext, FunctionMiddleware


@dataclass
class ToolEvent:
    """A tool call starting ("call") or finishing ("result")."""

    kind: str
    call_id: str
    agent: str
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: str = ""  # what the model sees
    images: list[dict[str, str]] = field(default_factory=list)  # name, mime, base64
    html: list[str] = field(default_factory=list)
    error: bool = False


ToolEventSink = Callable[[ToolEvent], Awaitable[None]]

_sink: contextvars.ContextVar[ToolEventSink | None] = contextvars.ContextVar(
    "mada_tool_event_sink", default=None
)


@contextmanager
def collect_tool_events(sink: ToolEventSink) -> Iterator[None]:
    """Send tool events from agent runs started inside this block to `sink`."""
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


class ToolEventMiddleware(FunctionMiddleware):
    """Reports an agent's tool calls to the active collector, if any."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name

    async def process(
        self,
        context: FunctionInvocationContext,
        call_next: Callable[[], Awaitable[None]],
    ) -> None:
        sink = _sink.get()
        if sink is None:
            await call_next()
            return

        event = ToolEvent(
            kind="call",
            call_id=uuid.uuid4().hex[:8],
            agent=self.agent_name,
            tool=context.function.name,
            arguments=_plain_arguments(context.arguments),
        )
        await sink(event)
        try:
            await call_next()
        except Exception as exc:
            await sink(_result_event(event, str(exc), error=True))
            raise

        result, images, html = split_media(context.result)
        if images or html:
            context.result = result
        await sink(_result_event(event, result_text(result), images=images, html=html))


def with_tool_events(agent_kwargs: dict[str, Any], agent_name: str) -> dict[str, Any]:
    """Agent keyword arguments with a `ToolEventMiddleware` added after any configured middleware."""
    middleware = list(agent_kwargs.get("middleware") or [])
    middleware.append(ToolEventMiddleware(agent_name))
    return {**agent_kwargs, "middleware": middleware}


def split_media(result: Any) -> tuple[Any, list[dict[str, str]], list[str]]:
    """
    Take pictures and HTML pages out of a tool result.

    Handles MCP image content and JSON results with "images" (name, mime, base64) and "html"
    keys. Returns the result for the model, the images and the HTML pages.
    """
    images: list[dict[str, str]] = []
    html: list[str] = []
    if isinstance(result, str):
        return _split_json(result, images, html), images, html
    if not isinstance(result, list):
        return result, images, html

    kept = []
    for item in result:
        if not isinstance(item, Content):
            kept.append(item)
        elif item.type == "text" and item.text:
            kept.append(Content.from_text(_split_json(item.text, images, html)))
        elif item.type in ("data", "uri") and str(item.media_type or "").startswith(
            "image/"
        ):
            images.append(_image_from_uri(item.uri, item.media_type, len(images)))
            kept.append(Content.from_text("[image shown to the user]"))
        else:
            kept.append(item)
    return kept, images, html


def result_text(result: Any) -> str:
    """The text of a tool result."""
    if isinstance(result, list):
        return "\n".join(
            item.text if isinstance(item, Content) and item.text else str(item)
            for item in result
        )
    return "" if result is None else str(result)


def _split_json(text: str, images: list[dict[str, str]], html: list[str]) -> str:
    try:
        data = json.loads(text)
    except ValueError:
        return text
    if not isinstance(data, dict) or not ({"images", "html"} & set(data)):
        return text
    shown = []
    for image in data.pop("images", None) or []:
        if isinstance(image, dict) and image.get("base64"):
            images.append(
                {
                    "name": image.get("name", "image"),
                    "mime": image.get("mime", "image/png"),
                    "base64": image["base64"],
                }
            )
            shown.append(image.get("name", "image"))
    page = data.pop("html", None)
    if page:
        html.append(page)
        shown.append("interactive viewer")
    data["shown_to_user"] = shown
    return json.dumps(data)


def _image_from_uri(uri: str | None, mime: str | None, index: int) -> dict[str, str]:
    payload = (uri or "").split(",", 1)[-1]  # data:<mime>;base64,<payload>
    return {
        "name": f"image-{index + 1}",
        "mime": mime or "image/png",
        "base64": payload,
    }


def _plain_arguments(arguments: Any) -> dict[str, Any]:
    if hasattr(arguments, "model_dump"):
        return arguments.model_dump()
    return dict(arguments or {})


def _result_event(
    call: ToolEvent,
    result: str,
    *,
    images: list[dict[str, str]] | None = None,
    html: list[str] | None = None,
    error: bool = False,
) -> ToolEvent:
    return ToolEvent(
        kind="result",
        call_id=call.call_id,
        agent=call.agent,
        tool=call.tool,
        arguments=call.arguments,
        result=result,
        images=images or [],
        html=html or [],
        error=error,
    )
