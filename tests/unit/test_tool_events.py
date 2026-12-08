# Copyright 2026, Lawrence Livermore National Security, LLC and MADA contributors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Tests for the tool-event middleware that reports tool calls to interfaces.
"""

import json
from types import SimpleNamespace

import pytest
from agent_framework import Content

from mada.core.tool_events import (
    ToolEventMiddleware,
    collect_tool_events,
    result_text,
    split_media,
    with_tool_events,
)

STRUCTURE_RESULT = json.dumps(
    {
        "formula": "Cu16",
        "images": [{"name": "s.png", "mime": "image/png", "base64": "AAAA"}],
        "html": "<p>viewer</p>",
    }
)


def invocation(result, arguments=None):
    context = SimpleNamespace(
        function=SimpleNamespace(name="build_slab"),
        arguments=arguments or {"material": "Cu"},
        result=None,
    )

    async def call_next():
        if isinstance(result, Exception):
            raise result
        context.result = result

    return context, call_next


class TestMiddleware:
    @pytest.mark.asyncio
    async def test_passes_through_without_a_collector(self):
        context, call_next = invocation([Content.from_text(STRUCTURE_RESULT)])
        await ToolEventMiddleware("StructureAgent").process(context, call_next)
        assert context.result[0].text == STRUCTURE_RESULT  # untouched

    @pytest.mark.asyncio
    async def test_reports_call_and_result_and_strips_media(self):
        events = []

        async def sink(event):
            events.append(event)

        context, call_next = invocation([Content.from_text(STRUCTURE_RESULT)])
        with collect_tool_events(sink):
            await ToolEventMiddleware("StructureAgent").process(context, call_next)

        call, result = events
        assert (call.kind, call.agent, call.tool, call.arguments) == (
            "call",
            "StructureAgent",
            "build_slab",
            {"material": "Cu"},
        )
        assert result.kind == "result" and result.call_id == call.call_id
        assert result.images == [
            {"name": "s.png", "mime": "image/png", "base64": "AAAA"}
        ]
        assert result.html == ["<p>viewer</p>"]
        model_view = json.loads(context.result[0].text)
        assert model_view == {
            "formula": "Cu16",
            "shown_to_user": ["s.png", "interactive viewer"],
        }
        assert json.loads(result.result) == model_view

    @pytest.mark.asyncio
    async def test_reports_errors(self):
        events = []

        async def sink(event):
            events.append(event)

        context, call_next = invocation(RuntimeError("server down"))
        with collect_tool_events(sink), pytest.raises(RuntimeError):
            await ToolEventMiddleware("StructureAgent").process(context, call_next)
        assert events[-1].error and events[-1].result == "server down"


class TestHelpers:
    def test_split_media_handles_mcp_images_and_plain_text(self):
        image = Content.from_data(data=b"\x89PNG", media_type="image/png")
        kept, images, html = split_media([Content.from_text("plain"), image])
        assert result_text(kept) == "plain\n[image shown to the user]"
        assert images[0]["mime"] == "image/png" and images[0]["base64"]
        assert html == []

    def test_split_media_leaves_other_results_alone(self):
        assert split_media("not json") == ("not json", [], [])
        assert split_media(None) == (None, [], [])

    def test_with_tool_events_keeps_configured_middleware(self):
        existing = object()
        kwargs = with_tool_events({"middleware": [existing], "temperature": 0}, "A")
        assert kwargs["middleware"][0] is existing
        assert isinstance(kwargs["middleware"][1], ToolEventMiddleware)
        assert kwargs["temperature"] == 0
