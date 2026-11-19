import { HttpAgent } from "@ag-ui/client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

type Config = Record<string, any>;
type Preset = { id: string; name: string; description: string };
type ChatMessage = { role: string; content: string; timestamp?: string };
type Session = {
  session_id: string;
  title: string;
  config_hash?: string | null;
  preset_id?: string | null;
  last_updated?: string;
  legacy?: boolean;
};
type SessionDetails = Session & {
  history: ChatMessage[];
  config: Config | null;
};

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  const response = await fetch(path, {
    ...init,
    headers,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

function prettyTime(value?: string) {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.valueOf())
    ? ""
    : date.toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" });
}

function titleFromSession(session: Session) {
  return session.title || "Untitled chat";
}

export default function App() {
  const [presets, setPresets] = useState<Preset[]>([]);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [selectedPreset, setSelectedPreset] = useState<string | null>(null);
  const [configText, setConfigText] = useState("");
  const [session, setSession] = useState<SessionDetails | null>(null);
  const [screen, setScreen] = useState<"configure" | "chat">("configure");
  const [validation, setValidation] = useState<string | null>(null);
  const [validationSummary, setValidationSummary] = useState<any>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [draft, setDraft] = useState("");
  const [runError, setRunError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editingJson, setEditingJson] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  const parsedConfig = useMemo(() => {
    if (!configText) return null;
    try {
      return JSON.parse(configText) as Config;
    } catch {
      return null;
    }
  }, [configText]);

  const parseError = useMemo(() => {
    if (!configText) return "Choose a starting config to begin.";
    try {
      JSON.parse(configText);
      return null;
    } catch (reason) {
      return reason instanceof Error ? reason.message : "Invalid JSON";
    }
  }, [configText]);

  const reloadSessions = useCallback(async () => {
    setSessions(await api<Session[]>("/api/sessions"));
  }, []);

  const loadPreset = useCallback(async (presetId: string) => {
    try {
      const preset = await api<{ config: Config }>(`/api/config-presets/${presetId}`);
      setConfigText(JSON.stringify(preset.config, null, 2));
      setSelectedPreset(presetId);
      setSession(null);
      setScreen("configure");
      setValidation(null);
      setValidationSummary(null);
      setError(null);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const available = await api<Preset[]>("/api/config-presets");
        const existing = await api<Session[]>("/api/sessions");
        if (!mounted) return;
        setPresets(available);
        setSessions(existing);
        const defaultPreset = available.find((item) => item.id === "helpful-critic") ?? available[0];
        if (defaultPreset) {
          setSelectedPreset(defaultPreset.id);
          await loadPreset(defaultPreset.id);
        }
      } catch (reason) {
        if (mounted) setError(reason instanceof Error ? reason.message : String(reason));
      } finally {
        if (mounted) setLoading(false);
      }
    })();
    return () => {
      mounted = false;
    };
  }, [loadPreset]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [session?.history]);

  const updateConfig = (update: (config: Config) => void) => {
    if (!parsedConfig) return;
    const next = structuredClone(parsedConfig);
    update(next);
    setConfigText(JSON.stringify(next, null, 2));
    setValidation(null);
    setValidationSummary(null);
  };

  const validateConfig = async () => {
    if (!parsedConfig) return;
    setBusy(true);
    setValidation(null);
    setValidationSummary(null);
    try {
      const result = await api<{ valid: boolean; summary: any }>("/api/config/validate", {
        method: "POST",
        body: JSON.stringify({ config: parsedConfig, preset_id: selectedPreset }),
      });
      setValidation("Config looks good");
      setValidationSummary(result.summary);
    } catch (reason) {
      setValidation(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  };

  const exportConfig = (config: Config | null = parsedConfig) => {
    if (!config) return;
    const blob = new Blob([`${JSON.stringify(config, null, 2)}\n`], {
      type: "application/json",
    });
    const href = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = href;
    link.download = "mada-config.json";
    link.click();
    URL.revokeObjectURL(href);
  };

  const startSession = async () => {
    if (!parsedConfig) return;
    setBusy(true);
    setError(null);
    try {
      await api("/api/config/validate", {
        method: "POST",
        body: JSON.stringify({ config: parsedConfig, preset_id: selectedPreset }),
      });
      const created = await api<Session>("/api/sessions", {
        method: "POST",
        body: JSON.stringify({ config: parsedConfig, preset_id: selectedPreset }),
      });
      await reloadSessions();
      const details = await api<SessionDetails>(`/api/sessions/${created.session_id}`);
      setSession(details);
      setScreen("chat");
      setNotice("Config saved with this chat. MADA connects when you send the first message.");
      setValidation(null);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  };

  const openSession = async (item: Session) => {
    setError(null);
    setRunError(null);
    try {
      const details = await api<SessionDetails>(`/api/sessions/${item.session_id}`);
      setSession(details);
      setScreen("chat");
      setNotice(null);
      setSelectedPreset(details.preset_id ?? null);
      if (details.config) {
        setConfigText(JSON.stringify(details.config, null, 2));
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
  };

  const removeSession = async (item: Session) => {
    if (item.legacy) {
      setError("Legacy chats are read-only in this experiment.");
      return;
    }
    try {
      await api(`/api/sessions/${item.session_id}`, { method: "DELETE" });
      if (session?.session_id === item.session_id) {
        setSession(null);
        setScreen("configure");
      }
      await reloadSessions();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
  };

  const sendMessage = async (event: React.FormEvent) => {
    event.preventDefault();
    const text = draft.trim();
    if (!text || !session || session.legacy || busy) return;
    const userMessage: ChatMessage = { role: "user", content: text };
    const userHistory = [...session.history, userMessage];
    setSession({ ...session, history: userHistory });
    setDraft("");
    setBusy(true);
    setRunError(null);

    const agent = new HttpAgent({
      url: "/agui",
      threadId: session.session_id,
      initialMessages: userHistory.map((item, index) => ({
        id: `message-${index}-${session.session_id}`,
        role: item.role as "user" | "assistant",
        content: item.content,
      })),
    });
    let assistantStarted = false;
    let reportedRunError: string | null = null;
    const subscription = agent.subscribe({
      onTextMessageStartEvent: () => {
        assistantStarted = true;
        setSession((current) =>
          current
            ? { ...current, history: [...current.history, { role: "assistant", content: "" }] }
            : current,
        );
      },
      onTextMessageContentEvent: ({ event: messageEvent }) => {
        setSession((current) => {
          if (!current || !assistantStarted) return current;
          const history = [...current.history];
          const index = history.length - 1;
          if (index >= 0 && history[index].role === "assistant") {
            history[index] = { ...history[index], content: history[index].content + messageEvent.delta };
          }
          return { ...current, history };
        });
      },
      onRunErrorEvent: ({ event: runEvent }) => {
        reportedRunError = runEvent.message;
        setRunError(runEvent.message);
        setSession((current) => {
          if (!current) return current;
          if (assistantStarted) {
            const history = [...current.history];
            history[history.length - 1] = {
              ...history[history.length - 1],
              content: history[history.length - 1].content || `Run failed: ${runEvent.message}`,
            };
            return { ...current, history };
          }
          return {
            ...current,
            history: [...current.history, { role: "assistant", content: `Run failed: ${runEvent.message}` }],
          };
        });
      },
    });

    try {
      await agent.runAgent({ runId: crypto.randomUUID() });
      if (!reportedRunError) {
        const refreshed = await api<SessionDetails>(`/api/sessions/${session.session_id}`);
        setSession(refreshed);
      }
      await reloadSessions();
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : String(reason);
      setRunError(message);
      if (!assistantStarted) {
        setSession((current) =>
          current
            ? { ...current, history: [...current.history, { role: "assistant", content: `Run failed: ${message}` }] }
            : current,
        );
      }
    } finally {
      subscription.unsubscribe();
      setBusy(false);
    }
  };

  const agents = Array.isArray(parsedConfig?.agents) ? parsedConfig.agents : [];
  const serverNames = Object.keys(parsedConfig?.mcp_servers ?? {});

  if (loading) {
    return <div className="loading-screen">Loading MADA workbench…</div>;
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark">M</div>
          <div>
            <strong>MADA</strong>
            <span>AG-UI workbench</span>
          </div>
        </div>
        <button
          className="new-chat-button"
          disabled={busy}
          onClick={() => {
            setSession(null);
            setScreen("configure");
            setNotice(null);
            if (presets[0]) void loadPreset(selectedPreset || presets[0].id);
          }}
        >
          <span>＋</span> New agent session
        </button>
        <div className="sidebar-label">RECENT SESSIONS</div>
        <div className="session-list">
          {sessions.map((item) => (
            <div
              key={item.session_id}
              className={`session-item ${session?.session_id === item.session_id ? "selected" : ""}`}
            >
              <button className="session-open" disabled={busy} onClick={() => void openSession(item)}>
                <span className="session-title">{titleFromSession(item)}</span>
                <span className="session-time">{item.legacy ? "Legacy · read only" : prettyTime(item.last_updated)}</span>
              </button>
              {!item.legacy && (
                <button
                  className="delete-session"
                  title="Delete chat"
                  disabled={busy && session?.session_id === item.session_id}
                  onClick={() => void removeSession(item)}
                >
                  ×
                </button>
              )}
            </div>
          ))}
          {sessions.length === 0 && <p className="empty-sidebar">Chats you start will show here.</p>}
        </div>
        <div className="sidebar-footer">
          <span className="connection-dot" /> MADA runtime starts per session
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div>
            <div className="eyebrow">EXPERIMENTAL INTERFACE</div>
            <h1>{screen === "configure" ? "Configure a new session" : session?.title || "Agent session"}</h1>
          </div>
          {screen === "chat" && session && !session.legacy && (
            <button className="secondary-button" disabled={busy} onClick={() => setScreen("configure")}>
              View saved config
            </button>
          )}
        </header>

        {error && <div className="alert error-alert">{error}<button onClick={() => setError(null)}>×</button></div>}
        {runError && <div className="alert error-alert">{runError}</div>}
        {notice && <div className="alert notice-alert">{notice}<button onClick={() => setNotice(null)}>×</button></div>}

        {screen === "configure" ? (
          <div className="workbench-grid">
            <section className="config-column">
              {session ? (
                <div className="config-readonly-card">
                  <div className="section-heading">
                    <div><span className="step-number">01</span><div><h2>Session config</h2><p>This chat keeps the config snapshot it started with.</p></div></div>
                    <button className="secondary-button" onClick={() => exportConfig(session.config)}>Export JSON</button>
                  </div>
                  <pre className="readonly-json">{JSON.stringify(session.config, null, 2)}</pre>
                  <button className="primary-button" onClick={() => { setSession(null); setNotice(null); }}>
                    Start a new chat to change settings
                  </button>
                </div>
              ) : (
                <>
                  <div className="section-heading">
                    <div><span className="step-number">01</span><div><h2>Start from a template</h2><p>Choose a MADA example, then adjust it for this chat.</p></div></div>
                  </div>
                  <div className="template-grid">
                    {presets.map((preset) => (
                      <button
                        key={preset.id}
                        className={`template-card ${selectedPreset === preset.id ? "active" : ""}`}
                        onClick={() => void loadPreset(preset.id)}
                      >
                        <span className="template-icon">{preset.id === "mada-mcp" ? "⌘" : preset.id === "skills" ? "✦" : "◉"}</span>
                        <strong>{preset.name}</strong>
                        <span>{preset.description}</span>
                      </button>
                    ))}
                  </div>

                  <div className="section-heading settings-heading">
                    <div><span className="step-number">02</span><div><h2>Common settings</h2><p>These controls update the JSON document below.</p></div></div>
                  </div>
                  {parsedConfig && (
                    <div className="guided-form">
                      <div className="form-row two-col">
                        <label>Model provider<input value={parsedConfig.model?.provider ?? ""} onChange={(event) => updateConfig((config) => { config.model ??= {}; config.model.provider = event.target.value; })} placeholder="openai, livai, bedrock…" /></label>
                        <label>Model name<input value={parsedConfig.model?.model ?? ""} onChange={(event) => updateConfig((config) => { config.model ??= {}; config.model.model = event.target.value; })} placeholder="Model identifier" /></label>
                      </div>
                      <div className="form-row two-col">
                        <label>API key reference<input value={parsedConfig.model?.api_key ?? ""} onChange={(event) => updateConfig((config) => { config.model ??= {}; config.model.api_key = event.target.value; })} placeholder="${API_KEY} or key file path" /></label>
                        <label>API base URL<input value={parsedConfig.model?.base_url ?? ""} onChange={(event) => updateConfig((config) => { config.model ??= {}; config.model.base_url = event.target.value; })} placeholder="https://…" /></label>
                      </div>
                      <div className="form-row">
                        <label>Orchestration mode
                          <select value={parsedConfig.orchestration?.mode ?? "agent-as-tool"} onChange={(event) => updateConfig((config) => { config.orchestration ??= {}; config.orchestration.mode = event.target.value; })}>
                            <option value="agent-as-tool">Agent as tool</option>
                            <option value="magentic">Magentic</option>
                          </select>
                        </label>
                      </div>

                      <div className="subsection-title"><div><h3>Agents</h3><span>{agents.length} configured</span></div><button className="text-button" onClick={() => updateConfig((config) => { config.agents ??= []; config.agents.push({ agent_name: `Agent${config.agents.length + 1}`, description: "Describe this agent", mcp_servers: [], instructions: "" }); })}>＋ Add agent</button></div>
                      <div className="agent-list">
                        {agents.map((agent: any, index: number) => (
                          <div className="agent-card" key={`${agent.agent_name ?? "agent"}-${index}`}>
                            <div className="agent-card-top">
                              <label>Agent name<input value={agent.agent_name ?? ""} onChange={(event) => updateConfig((config) => { config.agents[index].agent_name = event.target.value; })} /></label>
                              <button className="remove-button" title="Remove agent" onClick={() => updateConfig((config) => { config.agents.splice(index, 1); })}>Remove</button>
                            </div>
                            <label>Description<input value={agent.description ?? ""} onChange={(event) => updateConfig((config) => { config.agents[index].description = event.target.value; })} /></label>
                            <label>Instructions<textarea rows={3} value={agent.instructions ?? agent.system_message ?? ""} onChange={(event) => updateConfig((config) => { config.agents[index].instructions = event.target.value; delete config.agents[index].system_message; })} /></label>
                            <label>MCP servers
                              <select multiple value={agent.mcp_servers ?? []} onChange={(event) => updateConfig((config) => { config.agents[index].mcp_servers = Array.from(event.target.selectedOptions, (option) => option.value); })}>
                                {serverNames.map((name) => <option key={name} value={name}>{name}</option>)}
                              </select>
                              {serverNames.length === 0 && <span className="field-note">Add server definitions in Advanced JSON.</span>}
                            </label>
                          </div>
                        ))}
                      </div>
                      <div className="advanced-summary">
                        <span className="mini-icon">⌘</span>
                        <div><strong>{serverNames.length} MCP server{serverNames.length === 1 ? "" : "s"}</strong><span>Transport, URL, credentials, skills, database, A2A, and other settings are available in the full JSON editor.</span></div>
                      </div>
                    </div>
                  )}

                  <div className="json-editor-card">
                    <div className="json-editor-header">
                      <div><h3>Full config JSON</h3><span>Every MADA setting remains editable here.</span></div>
                      <button className="text-button" onClick={() => setEditingJson((current) => !current)}>{editingJson ? "Hide editor" : "Edit JSON"}</button>
                    </div>
                    {editingJson && <textarea className="json-editor" spellCheck={false} value={configText} onChange={(event) => { setConfigText(event.target.value); setValidation(null); setValidationSummary(null); }} />}
                    {!editingJson && <pre className="json-preview">{configText}</pre>}
                    {parseError && <div className="inline-error">{parseError}</div>}
                  </div>

                  <div className="config-actions">
                    <div className="validation-status">
                      {validation && <span className={validation === "Config looks good" ? "valid" : "invalid"}>{validation}</span>}
                      {validationSummary && <small>{validationSummary.agents.length} agents · {validationSummary.mcp_servers.length} MCP servers · {validationSummary.orchestration}</small>}
                    </div>
                    <div className="button-row">
                      <button className="secondary-button" disabled={!parsedConfig || busy} onClick={() => void validateConfig()}>{busy ? "Checking…" : "Validate"}</button>
                      <button className="secondary-button" disabled={!parsedConfig} onClick={exportConfig}>Export JSON</button>
                      <button className="primary-button" disabled={!parsedConfig || busy} onClick={() => void startSession()}>{busy ? "Starting…" : "Start chat →"}</button>
                    </div>
                  </div>
                </>
              )}
            </section>

            <aside className="preview-column">
              <div className="preview-card">
                <div className="preview-eyebrow">SESSION PREVIEW</div>
                <h2>{session?.title ?? presets.find((item) => item.id === selectedPreset)?.name ?? "New MADA chat"}</h2>
                <p>{session ? "This conversation is attached to its saved config snapshot." : "Your settings are used to build a separate MADA runtime when the chat starts."}</p>
                <div className="preview-divider" />
                <div className="preview-stat"><span>Provider</span><strong>{parsedConfig?.model?.provider || "—"}</strong></div>
                <div className="preview-stat"><span>Model</span><strong>{parsedConfig?.model?.model || "—"}</strong></div>
                <div className="preview-stat"><span>Orchestration</span><strong>{parsedConfig?.orchestration?.mode || "agent-as-tool"}</strong></div>
                <div className="preview-stat"><span>Agents</span><strong>{agents.length}</strong></div>
                <div className="preview-stat"><span>MCP servers</span><strong>{serverNames.length}</strong></div>
                <div className="preview-note"><span>i</span><p>Credentials stay as environment or file references in exported configs. MADA resolves them when the runtime starts.</p></div>
                {parsedConfig?.skills?.skill_runtime?.default_skill_script_approval_mode === "prompt" && (
                  <div className="preview-note"><span>!</span><p>Interactive skill approval is unavailable here. Scripts need an explicit approval rule; others are denied.</p></div>
                )}
              </div>
              <div className="protocol-card">
                <div className="protocol-badge">AG-UI</div>
                <div><strong>Live agent events</strong><span>Chat streams through the AG-UI protocol using Microsoft Agent Framework inside MADA.</span></div>
              </div>
            </aside>
          </div>
        ) : (
          <div className="chat-layout">
            <div className="chat-config-strip">
              <span className="status-pill"><i /> {session?.legacy ? "Legacy history" : "Config snapshot active"}</span>
              {session?.config && <span>{session.config.model?.provider} · {session.config.model?.model} · {session.config.agents?.length ?? 0} agents</span>}
              {session?.legacy && <span>This chat cannot resume because it has no saved config snapshot.</span>}
              {session?.config && <button className="text-button" onClick={() => { setScreen("configure"); setConfigText(JSON.stringify(session.config, null, 2)); }}>View config</button>}
            </div>
            <div className="chat-messages" ref={scrollRef}>
              {!session?.history.length && (
                <div className="chat-empty-state">
                  <div className="chat-orbit">✳</div>
                  <h2>What would you like to work on?</h2>
                  <p>MADA will coordinate the agents in this session.</p>
                  <div className="suggestion-row">
                    <button onClick={() => setDraft("What agents are available in this team?")}>Explore this team <span>↗</span></button>
                    <button onClick={() => setDraft("Help me plan a small engineering workflow.")}>Plan a workflow <span>↗</span></button>
                  </div>
                </div>
              )}
              {session?.history.map((message, index) => (
                <div className={`message-row ${message.role === "user" ? "from-user" : "from-agent"}`} key={`${index}-${message.role}`}>
                  <div className="message-avatar">{message.role === "user" ? "Y" : "M"}</div>
                  <div className="message-body">
                    <div className="message-author">{message.role === "user" ? "You" : "MADA"}</div>
                    <div className="message-content">{message.content || (busy && index === session.history.length - 1 ? <span className="typing-indicator"><i /><i /><i /></span> : "")}</div>
                  </div>
                </div>
              ))}
            </div>
            <form className="composer" onSubmit={sendMessage}>
              <textarea
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(event as any); } }}
                placeholder={session?.legacy ? "Legacy sessions are read-only" : "Message your MADA team…"}
                disabled={busy || session?.legacy}
                rows={1}
              />
              <div className="composer-footer"><span>Enter to send · Shift+Enter for a new line</span><button className="send-button" type="submit" disabled={busy || !draft.trim() || session?.legacy}>{busy ? <span className="spinner" /> : "↑"}</button></div>
            </form>
          </div>
        )}
      </main>
    </div>
  );
}
