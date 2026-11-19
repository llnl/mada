# Experimental AG-UI Workbench

The AG-UI workbench is an experimental browser interface for creating MADA sessions from common configuration presets. It lets you adjust common model and agent settings, edit the complete MADA JSON config, validate and export it, then start a chat attached to an immutable config snapshot.

Each chat uses its own MADA orchestrator. The orchestrator starts when you send the first message, so changing the config for a later chat does not require restarting the AG-UI service. Conversation history is stored using the `database` section of that chat's config. The session registry defaults to `~/.mada/chat_history.db` so the workbench can still find chats whose transcript databases differ.

## Quick start

From the MADA repository root, install the Python package into a virtual environment. MADA currently uses pre-release Microsoft Agent Framework dependencies, so include `--pre`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --pre -e .
```

The default **Helpful + Critique** preset uses LivAI. Set the key in the shell that will run the backend:

```bash
export API_KEY="your-api-key"
# Optional: defaults to the LivAI endpoint for this preset.
export API_BASE_URL="https://livai-api.llnl.gov/v1"
```

Start the backend in **Terminal 1** from the repository root:

```bash
source .venv/bin/activate
mada-agui --config-dir configs
```

It listens on `http://127.0.0.1:8765`. You can also run it as `mada agui --config-dir configs`.

Start the browser client in **Terminal 2**. It requires Node.js 20.19+ or 22.12+:

```bash
cd ui/agui
npm install
npm run dev
```

Open the localhost URL printed by Vite, normally `http://127.0.0.1:5173`. Choose **Helpful + Critique**, optionally click **Validate**, then **Start chat** and send a prompt. Vite forwards API and AG-UI stream requests to the backend on port 8765.

Stop either process with Ctrl+C. For later runs, you only need to start the backend and frontend again; the package installation is a one-time step. Make sure `API_KEY` is set in Terminal 1 before starting the backend.

The other templates are **MADA MCP team** (`mada_config.json`) and **Skills team** (`example_skills.json`). If a template references environment variables or local files, those still need to be available to the backend process. Keep credentials in environment or file references; the browser receives and stores the raw config snapshot.

MADA connects to the MCP and A2A services named in the selected config, but it does not start those services for you.

## How the UI talks to MADA

```text
Browser: React UI + @ag-ui/client
       │  loads UI; sends JSON and AG-UI requests
       ▼
Vite dev server (Node :5173)
       │  proxies /api and /agui
       ▼
MADA FastAPI (:8765) ─────── Session/config registry
       │                    and transcript database
       ▼
Per-session MADA runtime
       │
       ▼
Microsoft Agent Framework ── configured model, MCP, and A2A services

Response: Agent Framework → MADA FastAPI → Vite → browser
          (AG-UI events over Server-Sent Events)
```

The `/api` routes use regular HTTP requests and JSON responses for presets, validation, and session management. Chat uses `POST /agui`: the browser sends an AG-UI `RunAgentInput` as JSON, and MADA streams AG-UI lifecycle and text events back as Server-Sent Events (`text/event-stream`). Vite forwards both routes to the Python service; it does not run the agents itself.

## Browse the backend API

While the backend is running, open [http://127.0.0.1:8765/docs](http://127.0.0.1:8765/docs) for FastAPI's Swagger UI, [http://127.0.0.1:8765/redoc](http://127.0.0.1:8765/redoc) for ReDoc, or [http://127.0.0.1:8765/openapi.json](http://127.0.0.1:8765/openapi.json) for the OpenAPI document. The docs list `/health`, config preset and validation endpoints, session endpoints, and `/agui`.

Swagger's **Try it out** is suitable for the ordinary JSON endpoints. For `/agui`, use the React client or an AG-UI client: it expects an AG-UI run request and returns an event stream, not a single JSON response. If the backend is configured with `--identity-header`, API calls must go through a trusted proxy that injects that header.

To use a separate database for the session registry, pass a JSON database config:

```bash
mada-agui --config-dir configs --session-store-config session-registry.json
```

The JSON file uses the same database config shape as MADA's `database` config section. Each chat can still select a different transcript database in its own config.

## Agent Framework and protocol scope

MADA continues to build and run its teams through Microsoft Agent Framework. The AG-UI endpoint maps MADA's orchestration output to standard AG-UI run lifecycle and text message events, and the React client uses the AG-UI TypeScript client. Text chat works with both `agent-as-tool` and `magentic` orchestration. Magentic responses are sent after MADA selects its final answer.

This first slice accepts text prompts and returns assistant text. Agent and tool progress events, multimodal input, and interactive tool approval are not exposed yet. When a skill config uses the interactive `prompt` approval mode, AG-UI applies configured per-skill rules and denies scripts without an explicit approval instead of waiting for terminal input. Existing Gradio behavior is unchanged.

## Identity and concurrent users

The default backend binds to localhost and uses a single local identity. Runtime state is keyed by both owner and session, and every session stores its owner, config snapshot, and transcript reference. A single backend process can serve separate users and sessions concurrently. Runtime locks are held in process memory, so running multiple backend workers or replicas will need shared coordination before it can safely handle the same session across processes. Authentication and a production frontend deployment remain the responsibility of a trusted reverse proxy.

For a proxy that authenticates users and injects a stable identity header, configure that header and bind the backend to an interface reachable only through the proxy:

```bash
mada-agui --host 0.0.0.0 --identity-header X-Authenticated-User
```

The proxy must remove any client-supplied value for that header and set it from its authenticated identity. Do not expose the backend directly to untrusted clients. The MVP does not include built-in login or a bundled production frontend server.

The backend closes idle orchestrators after 10 minutes by default. Change this with `--runtime-idle-seconds`.
