# Copyright 2026, Lawrence Livermore National Security, LLC and MADA contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Tests for the Open WebUI interface: the pipe that runs MADA inside Open WebUI and the
launcher that installs it.
"""

import asyncio
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from click.testing import CliRunner

from mada.core import tool_events
from mada.core.orchestration.stream_events import (
    InternalError,
    InternalResponseReplacement,
    InternalToolCallSignal,
)
from mada.core.tool_events import ToolEvent
from mada.interfaces.openwebui import main as launcher
from mada.interfaces.openwebui import pipe as owui_pipe
from mada.interfaces.openwebui.pipe import (
    CONFIG_ENV,
    Pipe,
    last_user_message,
    session_id_for,
)


class FakeOrchestrator:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    async def process_message(self, message, **kwargs):
        self.calls.append((message, kwargs))
        for chunk in self.chunks:
            yield chunk


class ToolCallingOrchestrator:
    """Reports a tool call through the active collector, as ToolEventMiddleware would."""

    async def process_message(self, message, **kwargs):
        sink = tool_events._sink.get()
        yield "Building. "
        call = ToolEvent(
            "call", "c1", "StructureAgent", "build_slab", {"material": "Cu"}
        )
        await sink(call)
        await sink(
            ToolEvent(
                "result",
                "c1",
                "StructureAgent",
                "build_slab",
                result='{"formula": "Cu16"}',
                images=[{"name": "s.png", "mime": "image/png", "base64": "AAAA"}],
                html=["<p>viewer</p>"],
            )
        )
        yield "Done."


async def run_pipe(pipe, body, chat_id="chat-1", task=None):
    events = []

    async def emitter(event):
        events.append(event)

    text = []
    async for chunk in pipe.pipe(
        body, __event_emitter__=emitter, __task__=task, __chat_id__=chat_id
    ):
        text.append(chunk)
    return "".join(text), events


def statuses(events):
    return [e["data"]["description"] for e in events if e["type"] == "status"]


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv(CONFIG_ENV, "/configs/mada.json")


class TestHelpers:
    def test_last_user_message(self):
        body = {
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": [{"type": "text", "text": "second"}]},
            ]
        }
        assert last_user_message(body) == "second"
        assert last_user_message({"messages": []}) == ""

    def test_session_id_for(self):
        assert session_id_for("abc") == "openwebui-abc"
        assert session_id_for("local:abc") is None
        assert session_id_for(None) is None


class TestPipe:
    @pytest.mark.asyncio
    async def test_streams_text_and_drops_calling_notices(self, configured):
        fake = FakeOrchestrator(
            [
                "Hello ",
                "\n[Calling: build_slab]\n",
                InternalToolCallSignal("critic"),
                "world",
            ]
        )
        with patch.object(owui_pipe, "get_orchestrator", AsyncMock(return_value=fake)):
            text, events = await run_pipe(
                Pipe(), {"messages": [{"role": "user", "content": "Build a slab"}]}
            )

        assert text == "Hello world"
        assert statuses(events)[-1] == "Done"
        message, kwargs = fake.calls[0]
        assert message == "Build a slab"
        assert kwargs == {
            "isolated_session": True,
            "persistence_session_id": "openwebui-chat-1",
            "stateless_session": False,
        }

    @pytest.mark.asyncio
    async def test_shows_tool_calls_results_and_media(self, configured):
        orchestrator = ToolCallingOrchestrator()
        with patch.object(
            owui_pipe, "get_orchestrator", AsyncMock(return_value=orchestrator)
        ):
            text, events = await run_pipe(
                Pipe(), {"messages": [{"role": "user", "content": "Build Cu"}]}
            )

        assert text.startswith("Building. ")
        assert text.endswith("Done.")
        assert "<summary>Calling build_slab (StructureAgent)</summary>" in text
        assert '"material": "Cu"' in text
        assert "<summary>Result of build_slab (StructureAgent)</summary>" in text
        assert "![s.png](data:image/png;base64,AAAA)" in text
        assert {"type": "embeds", "data": {"embeds": ["<p>viewer</p>"]}} in events
        assert "Using build_slab (StructureAgent)" in statuses(events)

    @pytest.mark.asyncio
    async def test_temporary_chat_is_not_saved(self, configured):
        fake = FakeOrchestrator(["ok"])
        with patch.object(owui_pipe, "get_orchestrator", AsyncMock(return_value=fake)):
            await run_pipe(
                Pipe(),
                {"messages": [{"role": "user", "content": "hi"}]},
                chat_id="local:x",
            )
        assert fake.calls[0][1]["stateless_session"] is True
        assert fake.calls[0][1]["persistence_session_id"] is None

    @pytest.mark.asyncio
    async def test_replacement_and_error(self, configured):
        fake = FakeOrchestrator(
            [
                "draft",
                InternalResponseReplacement("final answer"),
                InternalError("boom"),
            ]
        )
        with patch.object(owui_pipe, "get_orchestrator", AsyncMock(return_value=fake)):
            text, events = await run_pipe(
                Pipe(), {"messages": [{"role": "user", "content": "q"}]}
            )

        assert {"type": "replace", "data": {"content": "final answer"}} in events
        assert text.endswith("**Error:** boom")

    @pytest.mark.asyncio
    async def test_tasks_do_not_run_mada(self, configured):
        orchestrator = AsyncMock()
        with patch.object(owui_pipe, "get_orchestrator", orchestrator):
            text, _ = await run_pipe(
                Pipe(),
                {"messages": [{"role": "user", "content": "q"}]},
                task="title_generation",
            )
        assert text == ""
        orchestrator.assert_not_called()

    @pytest.mark.asyncio
    async def test_without_config(self, monkeypatch):
        monkeypatch.delenv(CONFIG_ENV, raising=False)
        text, _ = await run_pipe(
            Pipe(), {"messages": [{"role": "user", "content": "q"}]}
        )
        assert "isn't configured" in text

    @pytest.mark.asyncio
    async def test_startup_failure(self, configured):
        failing = AsyncMock(side_effect=RuntimeError("no model"))
        with patch.object(owui_pipe, "get_orchestrator", failing):
            text, events = await run_pipe(
                Pipe(), {"messages": [{"role": "user", "content": "q"}]}
            )
        assert text.startswith("**MADA could not start:**")
        assert statuses(events)[-1] == "MADA could not start"


def pipe_with(models):
    pipe = Pipe()
    pipe.valves.MODELS = models
    return pipe


class TestModels:
    @pytest.mark.asyncio
    async def test_none(self, configured):
        assert await pipe_with("none").pipes() == [{"id": "mada", "name": "MADA"}]

    @pytest.mark.asyncio
    async def test_all_chat_models_by_default(self, configured):
        listed = ["gpt-4.1", "gpt-5"]
        with (
            patch.object(owui_pipe, "available_models", AsyncMock(return_value=listed)),
            patch.object(
                owui_pipe, "config_model", return_value=SimpleNamespace(model="gpt-5")
            ),
        ):
            pipes = await Pipe().pipes()
        assert pipes == [
            {"id": "mada", "name": "MADA (gpt-5)"},
            {"id": "gpt-4.1", "name": "MADA (gpt-4.1)"},
        ]

    @pytest.mark.asyncio
    async def test_valve_narrows(self, configured):
        model = SimpleNamespace(model="gpt-5")
        available = AsyncMock(return_value=["gpt-4.1", "gpt-5", "gpt-5-mini"])
        with (
            patch.object(owui_pipe, "config_model", return_value=model),
            patch.object(owui_pipe, "available_models", available),
        ):
            pipes = await pipe_with("gpt-4.1, gpt-5,gpt-5-mini").pipes()
        assert pipes == [
            {"id": "mada", "name": "MADA (gpt-5)"},
            {"id": "gpt-4.1", "name": "MADA (gpt-4.1)"},
            {"id": "gpt-5-mini", "name": "MADA (gpt-5-mini)"},
        ]

    @pytest.mark.asyncio
    async def test_only_models_the_provider_has(self, configured):
        pipe = pipe_with("gpt-4.1,gpt-4.2")
        with patch.object(owui_pipe, "available_models", AsyncMock(return_value=None)):
            assert await pipe.models() == []
        available = AsyncMock(return_value=["gpt-4.1"])
        with patch.object(owui_pipe, "available_models", available):
            assert await pipe.models() == ["gpt-4.1"]

    def test_match_models(self):
        available = ["gpt-4.1", "gpt-5", "gpt-5-mini"]
        assert owui_pipe.match_models("gpt-5*, gpt-4.2,,gpt-5", available) == [
            "gpt-5",
            "gpt-5-mini",
        ]
        assert owui_pipe.match_models("gpt-5", None) == []

    @pytest.mark.asyncio
    async def test_wildcards_match_provider_models(self, configured):
        available = AsyncMock(return_value=["gpt-4.1", "gpt-5", "gpt-5-mini", "o3"])
        with patch.object(owui_pipe, "available_models", available):
            models = await pipe_with("gpt-5*, gpt-4.1").models()
        assert models == ["gpt-5", "gpt-5-mini", "gpt-4.1"]
        available.assert_called_with("/configs/mada.json")

    @pytest.mark.asyncio
    async def test_available_models_from_provider(self, monkeypatch):
        from mada.core.config import OpenAIModelConfig

        model = OpenAIModelConfig(
            provider="openai", model="gpt-5", api_key="k", base_url="http://x/v1"
        )

        import httpx
        from openai import InternalServerError, NotFoundError

        tried = []

        class Models:
            async def __aiter__(self):
                for name in (
                    "o3",
                    "gpt-5",
                    "gpt-4",
                    "gpt-live-1",
                    "tts-1",
                    "gpt-4o-2024-08-06",
                ):
                    yield SimpleNamespace(id=name)

        async def create(model, **kwargs):
            tried.append(model)
            if model == "gpt-4":
                response = httpx.Response(
                    404, request=httpx.Request("POST", "http://x")
                )
                raise NotFoundError("model_not_found", response=response, body=None)
            if model == "gpt-live-1":
                response = httpx.Response(
                    500, request=httpx.Request("POST", "http://x")
                )
                raise InternalServerError("server_error", response=response, body=None)

        class Client:
            def __init__(self, **kwargs):
                self.models = SimpleNamespace(list=Models)
                self.responses = SimpleNamespace(create=create)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        monkeypatch.setattr(owui_pipe, "_available", {})
        monkeypatch.setattr(owui_pipe, "config_model", lambda path: model)
        monkeypatch.setattr(owui_pipe, "AsyncOpenAI", Client)
        assert await owui_pipe.available_models("c.json") == ["gpt-5", "o3"]
        assert sorted(tried) == ["gpt-4", "gpt-5", "gpt-live-1", "o3"]

    @pytest.mark.asyncio
    async def test_out_of_credit_stops_the_check(self, monkeypatch):
        import httpx
        from openai import RateLimitError

        from mada.core.config import OpenAIModelConfig

        model = OpenAIModelConfig(
            provider="openai", model="gpt-5", api_key="k", base_url="http://x/v1"
        )
        tried = []

        class Models:
            async def __aiter__(self):
                for i in range(20):
                    yield SimpleNamespace(id=f"gpt-5.{i}")

        async def create(model, **kwargs):
            tried.append(model)
            await asyncio.sleep(0)  # a real request waits on the network
            response = httpx.Response(429, request=httpx.Request("POST", "http://x"))
            raise RateLimitError(
                "no credits", response=response, body={"code": "insufficient_quota"}
            )

        class Client:
            def __init__(self, **kwargs):
                self.models = SimpleNamespace(list=Models)
                self.responses = SimpleNamespace(create=create)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        monkeypatch.setattr(owui_pipe, "_available", {})
        monkeypatch.setattr(owui_pipe, "config_model", lambda path: model)
        monkeypatch.setattr(owui_pipe, "AsyncOpenAI", Client)
        assert await owui_pipe.available_models("c.json") is None
        assert len(tried) < 12  # stopped early, not all 20
        before = len(tried)
        assert await owui_pipe.available_models("c.json") is None
        assert len(tried) == before  # and not retried

    @pytest.mark.asyncio
    async def test_runs_chosen_model(self, configured):
        get = AsyncMock(return_value=FakeOrchestrator(["ok"]))
        available = AsyncMock(return_value=["gpt-4.1"])
        with (
            patch.object(owui_pipe, "get_orchestrator", get),
            patch.object(owui_pipe, "available_models", available),
        ):
            await run_pipe(
                Pipe(),
                {
                    "model": "mada.gpt-4.1",
                    "messages": [{"role": "user", "content": "q"}],
                },
            )
            await run_pipe(
                Pipe(),
                {"model": "mada.mada", "messages": [{"role": "user", "content": "q"}]},
            )
        assert [c.args for c in get.call_args_list] == [
            ("/configs/mada.json", "gpt-4.1"),
            ("/configs/mada.json", ""),
        ]

    @pytest.mark.asyncio
    async def test_unknown_model(self, configured):
        get = AsyncMock()
        available = AsyncMock(return_value=["gpt-5"])
        with (
            patch.object(owui_pipe, "get_orchestrator", get),
            patch.object(owui_pipe, "available_models", available),
        ):
            text, _ = await run_pipe(
                Pipe(),
                {"model": "mada.o3", "messages": [{"role": "user", "content": "q"}]},
            )
        assert "o3 isn't one of the models" in text
        get.assert_not_called()

    @pytest.mark.asyncio
    async def test_orchestrator_uses_model(self, monkeypatch):
        config = SimpleNamespace(
            model=SimpleNamespace(model="gpt-5"),
            database=None,
            orchestration=None,
            agents=[],
            mcp_servers={},
            a2a_agents=[],
        )
        made = []

        class Orchestrator:
            def __init__(self, model_config, **kwargs):
                made.append(model_config.model)

            async def __aenter__(self):
                return self

            async def initialize_orchestrator(self, *args):
                return "ok", []

        monkeypatch.setattr(owui_pipe, "_orchestrators", {})
        monkeypatch.setattr(owui_pipe, "load_config_from_json", lambda path: config)
        monkeypatch.setattr(owui_pipe, "initialize_skill_state", lambda c: (None, []))
        monkeypatch.setattr(owui_pipe, "MADAOrchestrator", Orchestrator)

        first = await owui_pipe.get_orchestrator("c.json", "gpt-4.1")
        assert await owui_pipe.get_orchestrator("c.json", "gpt-4.1") is first
        assert made == ["gpt-4.1"]


class TestCheckModels:
    def test_reports_models(self, capsys):
        available = AsyncMock(return_value=["gpt-4.1", "gpt-5-mini"])
        with patch.object(launcher, "available_models", available):
            launcher.check_models("c.json")
        assert "model picker: gpt-4.1, gpt-5-mini\n" in capsys.readouterr().out

    def test_reports_unlistable_provider(self, capsys):
        with patch.object(launcher, "available_models", AsyncMock(return_value=None)):
            launcher.check_models("c.json")
        assert "only the config's model is offered" in capsys.readouterr().out


class FakeFunctions:
    def __init__(self, existing=None):
        self.existing = existing
        self.inserted = []
        self.updates = []

    async def get_function_by_id(self, id):
        return self.existing

    async def insert_new_function(self, user_id, type, form):
        self.inserted.append((user_id, type, form))

    async def update_function_by_id(self, id, updated):
        self.updates.append((id, updated))


def fake_open_webui_functions(functions):
    module = ModuleType("open_webui.models.functions")
    module.Functions = functions
    module.FunctionForm = lambda **kw: SimpleNamespace(**kw)
    module.FunctionMeta = lambda **kw: SimpleNamespace(model_dump=lambda: kw, **kw)
    return patch.dict(sys.modules, {"open_webui.models.functions": module})


class TestInstallPipe:
    @pytest.mark.asyncio
    async def test_installs_and_activates(self):
        functions = FakeFunctions()
        with fake_open_webui_functions(functions):
            await launcher.install_pipe()
        ((_user_id, type, form),) = functions.inserted
        assert (form.id, type, form.content) == ("mada", "pipe", launcher.PIPE_SOURCE)
        assert functions.updates == [("mada", {"is_active": True})]

    @pytest.mark.asyncio
    async def test_updates_changed_code(self):
        existing = SimpleNamespace(content="old", is_active=True)
        functions = FakeFunctions(existing)
        with fake_open_webui_functions(functions):
            await launcher.install_pipe()
        assert functions.inserted == []
        assert functions.updates[0][1]["content"] == launcher.PIPE_SOURCE
        assert len(functions.updates) == 1

    @pytest.mark.asyncio
    async def test_leaves_current_pipe_alone(self):
        existing = SimpleNamespace(content=launcher.PIPE_SOURCE, is_active=True)
        functions = FakeFunctions(existing)
        with fake_open_webui_functions(functions):
            await launcher.install_pipe()
        assert functions.inserted == [] and functions.updates == []

    def test_pipe_source_defines_pipe(self):
        namespace = {}
        exec(launcher.PIPE_SOURCE, namespace)  # noqa: S102 - this is how Open WebUI loads it
        assert namespace["Pipe"] is Pipe


class TestLauncher:
    def test_prepare_environment(self, tmp_path, monkeypatch):
        for key in [
            *launcher.OPENWEBUI_DEFAULTS,
            "WEBUI_SECRET_KEY",
            "DATA_DIR",
            CONFIG_ENV,
        ]:
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("WEBUI_NAME", "Example")  # values already set win
        data_dir = tmp_path / "data"

        launcher.prepare_environment(tmp_path / "config.json", data_dir)

        assert os.environ["DATA_DIR"] == str(data_dir)
        assert os.environ[CONFIG_ENV] == str(tmp_path / "config.json")
        assert os.environ["ENABLE_OLLAMA_API"] == "False"
        assert os.environ["WEBUI_NAME"] == "Example"
        key_file = data_dir / ".webui_secret_key"
        assert os.environ["WEBUI_SECRET_KEY"] == key_file.read_text()
        if os.name == "posix":  # Windows has no Unix file modes
            assert oct(key_file.stat().st_mode & 0o777) == "0o600"

    def test_bad_config_is_reported(self, tmp_path):
        result = CliRunner().invoke(launcher.main, [str(tmp_path / "missing.json")])
        assert result.exit_code != 0
        assert "Can't load" in result.output

    def test_mada_openwebui_mode(self):
        from mada.main import main

        with patch.object(launcher, "openwebui_entrypoint") as entry:
            result = CliRunner().invoke(
                main,
                ["openwebui", "--port", "8600", "config.json"],
            )
        assert result.exit_code == 0, result.output
        entry.assert_called_once_with(
            "config.json", "127.0.0.1", 8600, launcher.DEFAULT_DATA_DIR
        )
