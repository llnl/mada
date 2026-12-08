# Open WebUI Mode

[Open WebUI](https://github.com/open-webui/open-webui) is a self-hosted chat interface with user
accounts, private chats and an admin panel. In Open WebUI mode, MADA runs inside the Open WebUI
server and appears as a model named **MADA**.

## Installing

Open WebUI is an optional extra. It can't share an environment with the Gradio extra.

```bash
pip install --pre -e ".[openwebui]"
```

## Starting Open WebUI Mode

```bash
mada openwebui configuration.json
```

Then open [http://localhost:8080](http://localhost:8080). The first account created becomes the
Open WebUI admin; the admin adds other users under **Admin Panel > Users**. Choose **MADA** in the
model picker and chat.

| Option | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | Interface to listen on. Use `0.0.0.0` to reach it from other machines, for example through an ssh tunnel. |
| `-p`, `--port` | `8080` | Port for Open WebUI. |
| `--data-dir` | `~/.mada/openwebui` | Where Open WebUI keeps accounts, chats and settings. |

`mada-openwebui configuration.json` is the same command.

## Choosing the Model

Users pick the model in the model picker. On startup MADA asks the provider which models the
config's key can use (`<base_url>/models`), sends each a short request through the Responses API
it uses (the list includes models that API doesn't serve, such as gpt-4), and offers those that
answer: **MADA (gpt-5)** for the config's model, then
**MADA (gpt-4.1)**, **MADA (gpt-5-mini)** and so on. Each runs the same agents and MCP servers
with that model, from the same provider, URL and key. The model can be changed in the middle of
a chat. On startup `mada openwebui` prints the models it offers.

Models that can't chat, such as embedding, speech and image models, and dated snapshots such as
`gpt-4o-2024-08-06` aren't tried. The requests take a few seconds and cost a few tokens per model. An admin can offer fewer in the **MODELS** valve of
the MADA function (Admin Panel > Functions): comma-separated names or wildcards such as `gpt-5*`,
or `none` for only the config's model. Names the provider doesn't list are left out.

Each model starts its own MADA the first time it is used, so its first reply takes longer. Only
OpenAI-compatible providers (including LivAI) can list their models; with others, and when the
list can't be fetched, only the config's model is offered.

## What It Does

- Starts Open WebUI in the same process, with MADA as its only model: the Ollama and OpenAI
  connections are turned off, and every user can see the MADA model.
- Installs a function named **MADA** in Open WebUI, or updates it, each time it starts. The
  function only imports `mada.interfaces.openwebui.pipe`, so the code that runs is the installed
  MADA package; edit the MADA configuration, not the function.
- Starts MADA's orchestrator on the first message and shares it between all chats. Each Open WebUI
  chat is a MADA chat session (`openwebui-<chat id>`) in the configured database. Temporary chats
  are not saved.
- Shows each tool call as it happens: a status line, a collapsible block with the arguments and
  another with the result. This includes specialist agents called by the planner and the MCP
  tools those agents call.
- Shows pictures from tool results in the chat, and HTML pages (such as 3D structure viewers)
  below the reply. They are taken out of the result before the model sees it, which keeps large
  base64 data out of the model's context.

Open WebUI settings can be changed with its usual environment variables, for example
`WEBUI_NAME`. Values set in the environment take precedence over the ones `mada openwebui` sets.

Tool results can include pictures in two ways: MCP image content, or a JSON result with an
`images` list (`name`, `mime`, `base64`) and an optional `html` page.

## Limitations

- In magentic mode the final answer can replace what was streamed, including the tool blocks.
- Skill scripts that need approval ask on the terminal running `mada openwebui`, as in Gradio mode.
