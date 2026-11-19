# Copyright 2026, Lawrence Livermore National Security, LLC and MADA contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""FastAPI service for the experimental MADA AG-UI workbench."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Protocol

import click
import uvicorn
from ag_ui.core import (
    EventType,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    RunFinishedSuccessOutcome,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from mada.core.config import AppConfig, SQLiteConfig, load_database_config
from mada.core.database import ChatSessionManager
from mada.core.orchestration.stream_events import (
    error_message,
    response_replacement,
    tool_call_name,
)
from mada.core.orchestrator import MADAOrchestrator
from mada.core.skills.skill_approval import (
    PolicyBasedSkillScriptApprover,
    build_skill_script_approver,
)
from mada.core.skills.skill_setup import initialize_skill_state

LOG = logging.getLogger("mada-agui")
DEFAULT_PORT = 8765
DEFAULT_HOST = "127.0.0.1"
RUNTIME_IDLE_SECONDS = 600

PRESETS = (
    {
        "id": "helpful-critic",
        "file": "example_helpful_critic.json",
        "name": "Helpful + Critique",
        "description": "A small two-agent setup with no MCP servers.",
    },
    {
        "id": "mada-mcp",
        "file": "mada_config.json",
        "name": "MADA MCP team",
        "description": "The repository's Flux and Professor MCP example.",
    },
    {
        "id": "skills",
        "file": "example_skills.json",
        "name": "Skills team",
        "description": "A small team with manifest-based skills enabled.",
    },
)


def _agui_skill_script_approver(config: AppConfig):
    """Use config policy for skills without waiting for terminal input."""
    runtime_config = config.skills.skill_runtime
    default_mode = str(
        runtime_config.default_skill_script_approval_mode
    ).strip().lower()
    if default_mode == "prompt":
        return PolicyBasedSkillScriptApprover(
            default_mode="deny",
            skill_modes=dict(runtime_config.skill_script_approval_modes or {}),
        )
    return build_skill_script_approver(runtime_config)


class UserIdentityProvider(Protocol):
    """Resolve the request to a stable session owner identifier."""

    def identity_for(self, request: Request) -> str: ...


class LocalUserIdentityProvider:
    """Single-user identity used for a localhost experiment."""

    def identity_for(self, request: Request) -> str:
        return "local-user"


class HeaderUserIdentityProvider:
    """Identity provider for a trusted proxy that injects a user header."""

    def __init__(self, header_name: str):
        self.header_name = header_name.lower()

    def identity_for(self, request: Request) -> str:
        identity = request.headers.get(self.header_name, "").strip()
        if not identity:
            raise HTTPException(status_code=401, detail="Missing authenticated user")
        if len(identity) > 256:
            raise HTTPException(status_code=400, detail="User identity is too long")
        return identity


@dataclass
class SessionRuntime:
    """One isolated MADA orchestrator and lock for an AG-UI conversation."""

    orchestrator: MADAOrchestrator
    config: AppConfig
    connection_status: str
    tool_names: list[str]
    run_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_used: float = field(default_factory=time.monotonic)


class MADAAGUIService:
    """Own session metadata and lazily managed per-session MADA runtimes."""

    def __init__(
        self,
        config_dir: Path,
        session_store_config,
        identity_provider: UserIdentityProvider,
        bearer_token: str | None = None,
        idle_timeout: int = RUNTIME_IDLE_SECONDS,
    ):
        self.config_dir = config_dir.resolve()
        self.session_store = ChatSessionManager(session_store_config)
        self.identity_provider = identity_provider
        self.bearer_token = bearer_token
        self.idle_timeout = max(30, idle_timeout)
        self._runtimes: dict[tuple[str, str], SessionRuntime] = {}
        self._session_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._runtime_lock = asyncio.Lock()
        self._reaper: asyncio.Task | None = None

    def start(self) -> None:
        if self._reaper is None:
            self._reaper = asyncio.create_task(self._reap_idle_runtimes())

    async def shutdown(self) -> None:
        if self._reaper is not None:
            self._reaper.cancel()
            try:
                await self._reaper
            except asyncio.CancelledError:
                pass
            self._reaper = None

        async with self._runtime_lock:
            runtimes = list(self._runtimes.values())
            self._runtimes.clear()
        await asyncio.gather(
            *(runtime.orchestrator.__aexit__(None, None, None) for runtime in runtimes),
            return_exceptions=True,
        )

    def get_preset(self, preset_id: str) -> dict:
        preset = next((item for item in PRESETS if item["id"] == preset_id), None)
        if preset is None:
            raise HTTPException(status_code=404, detail="Unknown config preset")
        path = self.config_dir / preset["file"]
        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Preset file is unavailable: {preset['file']}",
            )
        try:
            with path.open(encoding="utf-8") as stream:
                config = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=500, detail="Could not read config preset") from exc
        return {
            "id": preset["id"],
            "name": preset["name"],
            "description": preset["description"],
            "config": config,
        }

    def config_base_dir(self, preset_id: str | None) -> Path:
        if preset_id is None:
            return self.config_dir
        preset = next((item for item in PRESETS if item["id"] == preset_id), None)
        if preset is None:
            raise HTTPException(status_code=400, detail="Unknown config preset")
        return (self.config_dir / preset["file"]).parent.resolve()

    def parse_config(self, raw_config: Any, base_dir: Path) -> AppConfig:
        if not isinstance(raw_config, dict):
            raise HTTPException(status_code=400, detail="Config must be a JSON object")
        try:
            return AppConfig.from_dict(raw_config, config_dir=base_dir)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def session_metadata(self, session_id: str, owner_id: str) -> dict:
        metadata = self.session_store.load_session_metadata(session_id)
        if metadata is None or metadata["owner_id"] != owner_id:
            raise HTTPException(status_code=404, detail="Session not found")
        return metadata

    def list_sessions(self, owner_id: str, include_legacy: bool) -> list[dict]:
        sessions = [
            self._public_metadata(item)
            for item in self.session_store.list_session_metadata(owner_id)
        ]
        if include_legacy:
            sessions.extend(
                {
                    "session_id": session_id,
                    "title": "Legacy chat",
                    "last_updated": timestamp.isoformat(),
                    "legacy": True,
                    "config_hash": None,
                }
                for session_id, timestamp in self.session_store.list_sessions_without_metadata()
            )
        return sessions

    def load_session(self, session_id: str, owner_id: str, include_legacy: bool) -> dict:
        metadata = self.session_store.load_session_metadata(session_id)
        if metadata is None:
            if include_legacy and any(
                legacy_id == session_id
                for legacy_id, _ in self.session_store.list_sessions_without_metadata()
            ):
                history = self.session_store.select_session(session_id)
                return {
                    "session_id": session_id,
                    "title": "Legacy chat",
                    "legacy": True,
                    "history": self._json_history(history),
                    "config": None,
                }
            raise HTTPException(status_code=404, detail="Session not found")
        if metadata["owner_id"] != owner_id:
            raise HTTPException(status_code=404, detail="Session not found")

        raw_config = json.loads(metadata["config_json"])
        config = self.parse_config(raw_config, Path(metadata["config_dir"]))
        transcript_store = ChatSessionManager(config.database)
        history = transcript_store.select_session(session_id)
        return {
            **self._public_metadata(metadata),
            "legacy": False,
            "history": self._json_history(history),
            "config": raw_config,
        }

    def create_session(
        self,
        raw_config: Any,
        preset_id: str | None,
        owner_id: str,
        title: str | None,
    ) -> dict:
        base_dir = self.config_base_dir(preset_id)
        app_config = self.parse_config(raw_config, base_dir)
        session_id = str(uuid.uuid4())
        raw_json = json.dumps(raw_config, ensure_ascii=False, indent=2)
        config_hash = hashlib.sha256(
            json.dumps(raw_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        clean_title = (title or "New chat").strip()[:120] or "New chat"

        # MADA's database block remains session-configurable. The registry holds
        # the immutable snapshot separately so sessions remain discoverable when
        # their transcript database changes between configs.
        ChatSessionManager(app_config.database).create_new_session(session_id)
        self.session_store.create_session_metadata(
            session_id=session_id,
            owner_id=owner_id,
            config_json=raw_json,
            config_hash=config_hash,
            config_dir=str(base_dir),
            preset_id=preset_id,
            title=clean_title,
        )
        return {
            "session_id": session_id,
            "title": clean_title,
            "config_hash": config_hash,
            "preset_id": preset_id,
            "last_updated": datetime.now().isoformat(),
        }

    async def runtime_for(self, metadata: dict) -> SessionRuntime:
        key = (metadata["owner_id"], metadata["session_id"])
        async with self._runtime_lock:
            session_lock = self._session_locks.setdefault(key, asyncio.Lock())
            if not session_lock.locked():
                # The lock is known to be free and this await completes without
                # yielding, so the reaper and delete route cannot race the claim.
                await session_lock.acquire()
                acquired = True
            else:
                acquired = False

        if not acquired:
            await session_lock.acquire()

        try:
            # A request can wait behind another turn while its session is deleted.
            # Recheck ownership after acquiring the per-session lock.
            current = self.session_metadata(
                metadata["session_id"], metadata["owner_id"]
            )
            if current["config_hash"] != metadata["config_hash"]:
                raise HTTPException(status_code=404, detail="Session not found")

            async with self._runtime_lock:
                await self._reap_idle_locked()
                runtime = self._runtimes.get(key)
                if runtime is not None:
                    runtime.last_used = time.monotonic()
                    return runtime

            raw_config = json.loads(current["config_json"])
            app_config = self.parse_config(raw_config, Path(current["config_dir"]))
            skill_registry, skill_tools = initialize_skill_state(
                app_config,
                script_approver=_agui_skill_script_approver(app_config),
            )
            orchestrator = MADAOrchestrator(
                model_config=app_config.model,
                database_config=app_config.database,
                skill_registry=skill_registry,
                skill_tools=skill_tools,
                orchestration_config=app_config.orchestration,
                bearer_token=self.bearer_token,
            )
            try:
                await orchestrator.__aenter__()
                status, tools = await orchestrator.initialize_orchestrator(
                    app_config.agents,
                    app_config.mcp_servers,
                    app_config.a2a_agents,
                )
            except BaseException:
                await orchestrator.__aexit__(None, None, None)
                raise

            runtime = SessionRuntime(
                orchestrator=orchestrator,
                config=app_config,
                connection_status=status,
                tool_names=tools,
                run_lock=session_lock,
            )
            async with self._runtime_lock:
                self._runtimes[key] = runtime
            return runtime
        except BaseException:
            session_lock.release()
            raise

    def release_runtime(self, runtime: SessionRuntime) -> None:
        runtime.last_used = time.monotonic()
        runtime.run_lock.release()

    async def delete_session(self, session_id: str, owner_id: str) -> None:
        key = (owner_id, session_id)
        async with self._runtime_lock:
            session_lock = self._session_locks.setdefault(key, asyncio.Lock())
            if session_lock.locked():
                raise HTTPException(
                    status_code=409,
                    detail="Session is processing a message; try deleting it again when the run finishes",
                )
            await session_lock.acquire()

        try:
            metadata = self.session_metadata(session_id, owner_id)
            raw_config = json.loads(metadata["config_json"])
            app_config = self.parse_config(raw_config, Path(metadata["config_dir"]))
            ChatSessionManager(app_config.database).delete_session(session_id)
            self.session_store.delete_session_metadata(session_id, owner_id)
            async with self._runtime_lock:
                runtime = self._runtimes.pop(key, None)
            if runtime is not None:
                await runtime.orchestrator.__aexit__(None, None, None)
        finally:
            session_lock.release()

    async def _reap_idle_runtimes(self) -> None:
        while True:
            await asyncio.sleep(30)
            async with self._runtime_lock:
                await self._reap_idle_locked()

    async def _reap_idle_locked(self) -> None:
        now = time.monotonic()
        expired = []
        for key, runtime in list(self._runtimes.items()):
            if runtime.run_lock.locked() or now - runtime.last_used < self.idle_timeout:
                continue
            if await runtime.orchestrator.background_tasks.count_pending_tasks():
                continue
            self._runtimes.pop(key, None)
            expired.append(runtime)
        for runtime in expired:
            try:
                await runtime.orchestrator.__aexit__(None, None, None)
            except Exception:
                LOG.exception("Failed to close an idle AG-UI runtime")

    @staticmethod
    def _public_metadata(metadata: dict) -> dict:
        last_updated = metadata["last_updated"]
        if isinstance(last_updated, datetime):
            last_updated = last_updated.isoformat()
        return {
            "session_id": metadata["session_id"],
            "title": metadata["title"],
            "config_hash": metadata["config_hash"],
            "preset_id": metadata.get("preset_id"),
            "last_updated": last_updated,
            "legacy": False,
        }

    @staticmethod
    def _json_history(history: list[dict]) -> list[dict]:
        messages = []
        for item in history:
            timestamp = item.get("timestamp")
            if isinstance(timestamp, datetime):
                timestamp = timestamp.isoformat()
            messages.append(
                {
                    "role": item.get("role", "assistant"),
                    "content": item.get("content", ""),
                    "timestamp": timestamp,
                }
            )
        return messages


def _extract_latest_user_text(run_input: RunAgentInput) -> str:
    user_messages = [message for message in run_input.messages if message.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="Run requires a user message")
    content = user_messages[-1].content
    if isinstance(content, str):
        return content

    parts = []
    for part in content:
        part_type = getattr(part, "type", None)
        if part_type != "text":
            raise HTTPException(
                status_code=415,
                detail="This MADA AG-UI experiment currently accepts text messages only",
            )
        parts.append(getattr(part, "text", ""))
    return "".join(parts)


def _message_event_stream(
    service: MADAAGUIService,
    metadata: dict,
    run_input: RunAgentInput,
    message: str,
) -> AsyncGenerator[str, None]:
    encoder = EventEncoder()
    thread_id = run_input.thread_id
    run_id = run_input.run_id
    message_id = str(uuid.uuid4())

    async def stream() -> AsyncGenerator[str, None]:
        yield encoder.encode(
            RunStartedEvent(
                type=EventType.RUN_STARTED,
                thread_id=thread_id,
                run_id=run_id,
                input=run_input,
            )
        )

        runtime: SessionRuntime | None = None
        try:
            runtime = await service.runtime_for(metadata)
            mode = runtime.config.orchestration.mode
            service.session_store.touch_session_metadata(
                thread_id,
                metadata["owner_id"],
                title=message.strip()[:120] or "New chat",
            )
            text_open = False
            buffered: list[str] = []
            terminal_error: str | None = None

            async for chunk in runtime.orchestrator.process_message(
                message,
                isolated_session=True,
                persistence_session_id=thread_id,
            ):
                internal_error = error_message(chunk)
                if internal_error:
                    terminal_error = internal_error
                    break

                replacement = response_replacement(chunk)
                if mode == "magentic":
                    if replacement is not None:
                        buffered[:] = [replacement]
                    elif not tool_call_name(chunk):
                        content = str(chunk)
                        if content:
                            buffered.append(content)
                    continue

                if replacement is not None or tool_call_name(chunk):
                    continue
                content = str(chunk)
                if content.startswith("Error processing message:") or content.startswith(
                    "Error: Orchestrator not initialized"
                ):
                    terminal_error = content
                    break
                if not content:
                    continue
                if not text_open:
                    yield encoder.encode(
                        TextMessageStartEvent(
                            type=EventType.TEXT_MESSAGE_START,
                            message_id=message_id,
                            role="assistant",
                        )
                    )
                    text_open = True
                yield encoder.encode(
                    TextMessageContentEvent(
                        type=EventType.TEXT_MESSAGE_CONTENT,
                        message_id=message_id,
                        delta=content,
                    )
                )

            if mode == "magentic" and buffered and terminal_error is None:
                text_open = True
                yield encoder.encode(
                    TextMessageStartEvent(
                        type=EventType.TEXT_MESSAGE_START,
                        message_id=message_id,
                        role="assistant",
                    )
                )
                yield encoder.encode(
                    TextMessageContentEvent(
                        type=EventType.TEXT_MESSAGE_CONTENT,
                        message_id=message_id,
                        delta="".join(buffered),
                    )
                )

            if text_open:
                yield encoder.encode(
                    TextMessageEndEvent(
                        type=EventType.TEXT_MESSAGE_END,
                        message_id=message_id,
                    )
                )

            if terminal_error is not None:
                yield encoder.encode(
                    RunErrorEvent(
                        type=EventType.RUN_ERROR,
                        message=terminal_error,
                        code="mada_run_error",
                    )
                )
                return

            yield encoder.encode(
                RunFinishedEvent(
                    type=EventType.RUN_FINISHED,
                    thread_id=thread_id,
                    run_id=run_id,
                    outcome=RunFinishedSuccessOutcome(),
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.exception("AG-UI run failed for session %s", thread_id)
            yield encoder.encode(
                RunErrorEvent(
                    type=EventType.RUN_ERROR,
                    message=str(exc) or exc.__class__.__name__,
                    code="mada_run_error",
                )
            )
        finally:
            if runtime is not None:
                service.release_runtime(runtime)

    return stream()


def create_agui_app(
    config_dir: str | Path | None = None,
    session_store_config=None,
    identity_header: str | None = None,
    bearer_token: str | None = None,
    idle_timeout: int = RUNTIME_IDLE_SECONDS,
) -> FastAPI:
    """Build the AG-UI FastAPI app without starting any MADA runtimes."""
    config_dir = Path(config_dir) if config_dir else Path.cwd() / "configs"
    if session_store_config is None:
        session_store_config = SQLiteConfig()
    identity_provider: UserIdentityProvider = (
        HeaderUserIdentityProvider(identity_header)
        if identity_header
        else LocalUserIdentityProvider()
    )
    service = MADAAGUIService(
        config_dir=config_dir,
        session_store_config=session_store_config,
        identity_provider=identity_provider,
        bearer_token=bearer_token,
        idle_timeout=idle_timeout,
    )
    app = FastAPI(title="MADA AG-UI", version="0.1.0")
    app.state.mada_agui_service = service

    @app.on_event("startup")
    async def start_service() -> None:
        service.start()

    @app.on_event("shutdown")
    async def stop_service() -> None:
        await service.shutdown()

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "interface": "ag-ui"}

    @app.get("/api/config-presets")
    async def list_presets(request: Request) -> list[dict]:
        service.identity_provider.identity_for(request)
        return [
            {
                "id": item["id"],
                "name": item["name"],
                "description": item["description"],
            }
            for item in PRESETS
            if (service.config_dir / item["file"]).is_file()
        ]

    @app.get("/api/config-presets/{preset_id}")
    async def get_preset(preset_id: str, request: Request) -> dict:
        service.identity_provider.identity_for(request)
        return service.get_preset(preset_id)

    @app.post("/api/config/validate")
    async def validate_config(body: dict[str, Any], request: Request) -> dict:
        service.identity_provider.identity_for(request)
        base_dir = service.config_base_dir(body.get("preset_id"))
        config = service.parse_config(body.get("config"), base_dir)
        return {
            "valid": True,
            "summary": {
                "provider": config.model.provider,
                "model": getattr(config.model, "model", getattr(config.model, "model_id", "")),
                "orchestration": config.orchestration.mode,
                "agents": [agent.agent_name for agent in config.agents],
                "mcp_servers": sorted((config.mcp_servers or {}).keys()),
            },
        }

    @app.get("/api/sessions")
    async def list_sessions(request: Request) -> list[dict]:
        owner_id = service.identity_provider.identity_for(request)
        return service.list_sessions(
            owner_id,
            include_legacy=isinstance(identity_provider, LocalUserIdentityProvider),
        )

    @app.post("/api/sessions")
    async def create_session(body: dict[str, Any], request: Request) -> dict:
        owner_id = service.identity_provider.identity_for(request)
        return service.create_session(
            raw_config=body.get("config"),
            preset_id=body.get("preset_id"),
            owner_id=owner_id,
            title=body.get("title"),
        )

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str, request: Request) -> dict:
        owner_id = service.identity_provider.identity_for(request)
        return service.load_session(
            session_id,
            owner_id,
            include_legacy=isinstance(identity_provider, LocalUserIdentityProvider),
        )

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str, request: Request) -> dict:
        owner_id = service.identity_provider.identity_for(request)
        await service.delete_session(session_id, owner_id)
        return {"deleted": True}

    @app.post("/agui")
    async def run_agui(request: Request) -> StreamingResponse:
        owner_id = service.identity_provider.identity_for(request)
        try:
            body = await request.json()
            run_input = RunAgentInput.model_validate(body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Invalid AG-UI run input") from exc
        metadata = service.session_metadata(run_input.thread_id, owner_id)
        message = _extract_latest_user_text(run_input)
        if not message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        return StreamingResponse(
            _message_event_stream(service, metadata, run_input, message),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def run_agui(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    config_dir: str | Path | None = None,
    session_store_config=None,
    identity_header: str | None = None,
    bearer_token: str | None = None,
    idle_timeout: int = RUNTIME_IDLE_SECONDS,
) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"} and not identity_header:
        raise ValueError(
            "Binding AG-UI beyond localhost requires --identity-header behind a trusted auth proxy"
        )
    app = create_agui_app(
        config_dir=config_dir,
        session_store_config=session_store_config,
        identity_header=identity_header,
        bearer_token=bearer_token,
        idle_timeout=idle_timeout,
    )
    uvicorn.run(app, host=host, port=port)


@click.command(
    name="mada-agui",
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.option("--host", type=str, default=DEFAULT_HOST, show_default=True)
@click.option("-p", "--port", type=int, default=DEFAULT_PORT, show_default=True)
@click.option(
    "--config-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("configs"),
    show_default=True,
    help="Directory containing the MADA config presets.",
)
@click.option(
    "--session-store-config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="JSON file containing a database config for the session registry.",
)
@click.option(
    "--identity-header",
    type=str,
    envvar="MADA_AGUI_IDENTITY_HEADER",
    help="Trusted reverse-proxy header containing the authenticated user ID.",
)
@click.option(
    "--bearer-token",
    type=str,
    envvar="MADA_BEARER_TOKEN",
    help="Optional bearer token forwarded to streamable HTTP MCP servers as X-Token.",
)
@click.option(
    "--runtime-idle-seconds",
    type=click.IntRange(min=30),
    default=RUNTIME_IDLE_SECONDS,
    show_default=True,
)
def main(
    host: str,
    port: int,
    config_dir: Path,
    session_store_config: Path | None,
    identity_header: str | None,
    bearer_token: str | None,
    runtime_idle_seconds: int,
) -> None:
    """Run MADA's experimental AG-UI service."""
    registry_config = SQLiteConfig()
    if session_store_config is not None:
        with session_store_config.open(encoding="utf-8") as stream:
            registry_config = load_database_config(json.load(stream))
    run_agui(
        host=host,
        port=port,
        config_dir=config_dir,
        session_store_config=registry_config,
        identity_header=identity_header,
        bearer_token=bearer_token,
        idle_timeout=runtime_idle_seconds,
    )


if __name__ == "__main__":
    main()
