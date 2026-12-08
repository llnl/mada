# Changelog

## Unreleased

### Added
- DOI link to README
- Magentic Orchestration Functionality
- Safeguards for the orchestration switching and database consistency for async functionality
- Test coverage for Magentic orchestration
- OpenTelemetry-based observability
- Ability to check version via `mada -v` or `mada --version`
- Support for Hubcast & GitLab Tests
- `openwebui` optional extra that installs Open WebUI (0.12.5) alongside MADA, with the Agent Framework pinned to the tested version
- Open WebUI interface: `mada openwebui CONFIG_FILE` starts Open WebUI with MADA installed as a model, one MADA chat session per Open WebUI chat
- Tool-call events (`mada.core.tool_events`): every agent reports its tool calls, arguments and results, including pictures and HTML pages, to interfaces that collect them. Open WebUI shows them as collapsible blocks with pictures and viewers in the chat; other interfaces are unchanged.
- Open WebUI model choice: the model picker offers every chat model the provider lists (`<base_url>/models`), each running the same agents with that model. The MODELS valve narrows the list.

### Changed
- OpenAI-compatible model configs and streamable MCP server configs now support a `verify` setting for TLS verification control.
- MADA now depends on `httpx2` for its direct HTTP client usage, and A2A examples target `fastmcp>=4.0.0` for MCP 2 compatibility.
- All tests now run on LLNL machines except tests running on Windows OS
- Gradio is now an optional extra (`mada[gradio]`), because it can't be installed together with Open WebUI (they need different Pillow versions).

### Fixed
- OpenAI-compatible HTTP clients and streamable MCP HTTP clients now honor configured `verify` values when resolving TLS verification.
- Specialist agents now honor agent-level extra settings, including default_options, matching the existing PlanningAgent behavior.
- Wrong task planning from multi-turn conversations
- Tool call detection in nested Agent Framework event structures (including typed records)
- Incomplete streaming when final result differs from accumulated chunks
- Agent-as-tool replies streamed twice with OpenAI's Responses API, which ends each message by sending the whole text again
- MCP server initialization now shims the legacy `InitializeResult.protocolVersion` attribute expected by current Agent Framework releases when running against MCP 2.x.

## 0.3.0 - 2026-09-09

### Added
- DOI link to README
- Magentic Orchestration Functionality
- Safeguards for the orchestration switching and database consistency for async functionality
- Test coverage for Magentic orchestration
- OpenTelemetry-based observability
- Ability to check version via `mada -v` or `mada --version`
- Adds manifest-based skills, enabling agents to load reusable instructions and run skill-owned scripts on demand.

### Changed
- OpenAI-compatible model configs and streamable MCP server configs now support a `verify` setting for TLS verification control.
- MADA now depends on `httpx2` for its direct HTTP client usage, and A2A examples target `fastmcp>=4.0.0` for MCP 2 compatibility.

### Fixed
- OpenAI-compatible HTTP clients and streamable MCP HTTP clients now honor configured `verify` values when resolving TLS verification.
- Specialist agents now honor agent-level extra settings, including default_options, matching the existing PlanningAgent behavior.
- Wrong task planning from multi-turn conversations
- Tool call detection in nested Agent Framework event structures (including typed records)
- Incomplete streaming when final result differs from accumulated chunks
- MCP server initialization now shims the legacy `InitializeResult.protocolVersion` attribute expected by current Agent Framework releases when running against MCP 2.x.

## 0.2.0 - 2026-07-07

### Added
- `bump_version.py` script for changing version
- `CHANGELOG` to track changes across releases
- workflows for running CI
- `pre-commit` and `ruff` for linting
- support for Windows OS
- workflows for publishing develop and stable versions of documentation
- Orchestration configuration layer and behavior selection through a mode-specific strategy, preserves existing CLI, Gradio, and OpenAI API interfaces.
- `orchestration.py` , `orchestrator.py` large updates to support the new pattern selection layer
- Adds A2A capabilities, enabling the agent to connect with other agents and be accessed by them through A2A.

### Changed
- re-architected the test suite into unit/integration/e2e tests
- converted interfaces to use async tools

### Fixed
- broken tests in the test suite
