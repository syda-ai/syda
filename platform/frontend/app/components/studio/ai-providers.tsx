import { useEffect, useState } from "react";
import { ChevronDown } from "lucide-react";

import { StatusBadge, StatusMessage } from "~/components/studio/status";
import { Button } from "~/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "~/components/ui/card";
import { Spinner } from "~/components/ui/spinner";
import { statusHint } from "~/lib/http-errors";

export type Provider = {
  id: string;
  name: string;
  model: string;
  configured: boolean;
  source: "user" | null;
  baseUrl: string | null;
  urlRequired: boolean;
  headerNames: string[];
  apiVersion: string | null;
  timeout: number | null;
  maxRetries: number | null;
  temperature: number | null;
  topP: number | null;
};
type Detection = { needsProvider: false; provider: string; providerName: string; baseUrl: string | null; models: string[]; listed: boolean; recommendedModel: string | null };
export type WorkspaceSettings = {
  preferredProvider: string;
  activeProvider: string;
  activeModel: string;
  providers: Provider[];
};
type HeaderRow = { name: string; value: string };
type Connection = { baseUrl: string; apiVersion: string; headers: HeaderRow[]; timeout: string; maxRetries: string; temperature: string; topP: string };

const inputClass = "h-10 min-w-0 rounded-lg border-[1.5px] border-input bg-card px-3 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/30";
const emptyConnection = (): Connection => ({ baseUrl: "", apiVersion: "", headers: [], timeout: "", maxRetries: "", temperature: "", topP: "" });
const OTHER_MODEL = "__other__";

function connectionFrom(provider: Provider): Connection {
  const text = (value: number | string | null) => (value === null || value === undefined ? "" : String(value));
  return {
    baseUrl: provider.baseUrl ?? "",
    apiVersion: provider.id === "azureopenai" ? text(provider.apiVersion) : "",
    headers: [],
    timeout: text(provider.timeout),
    maxRetries: text(provider.maxRetries),
    temperature: text(provider.temperature),
    topP: text(provider.topP),
  };
}

function numberOrNull(value: string): number | null {
  if (!value.trim()) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

/** Request fields for a connection. Headers are sent only when given (an edit keeps saved ones otherwise). */
function connectionPayload(connection: Connection, providerId: string, sendHeaders: boolean) {
  const headers = Object.fromEntries(connection.headers.filter((row) => row.name.trim()).map((row) => [row.name.trim(), row.value]));
  return {
    base_url: connection.baseUrl.trim() || null,
    api_version: providerId === "azureopenai" ? connection.apiVersion.trim() || null : null,
    timeout: numberOrNull(connection.timeout),
    max_retries: numberOrNull(connection.maxRetries),
    temperature: numberOrNull(connection.temperature),
    top_p: numberOrNull(connection.topP),
    ...(sendHeaders ? { headers } : {}),
  };
}

// The address each provider uses when no custom URL is set; shown as the field's placeholder.
const DEFAULT_URLS: Record<string, string> = {
  openai: "https://api.openai.com/v1",
  anthropic: "https://api.anthropic.com",
  gemini: "https://generativelanguage.googleapis.com",
  grok: "https://api.x.ai/v1",
};

function urlLabel(providerId: string) {
  if (providerId === "azureopenai") return { label: "Endpoint URL", placeholder: "https://your-resource.openai.azure.com", help: "" };
  if (providerId === "openai_compatible") return { label: "Base URL", placeholder: "https://your-provider.example/v1", help: "" };
  return {
    label: "Custom base URL (optional)",
    placeholder: DEFAULT_URLS[providerId] ?? "https://",
    help: "Leave empty to connect directly. Fill in to route requests through a proxy or gateway.",
  };
}

// "Endpoint URL" -> "endpoint URL", for use inside a sentence.
function urlName(providerId: string) {
  const { label } = urlLabel(providerId);
  return label.charAt(0).toLowerCase() + label.slice(1);
}

function advancedSummary(providerId: string) {
  if (providerId === "azureopenai") return "endpoint, API version, headers";
  if (providerId === "openai_compatible") return "base URL, headers, timeouts";
  return "custom URL, headers, timeouts";
}

function ConnectionFields({ providerId, value, onChange, savedHeaderNames, headersOpen, onReplaceHeaders }: {
  providerId: string;
  value: Connection;
  onChange: (next: Connection) => void;
  savedHeaderNames?: string[];
  headersOpen: boolean;
  onReplaceHeaders?: () => void;
}) {
  const set = (patch: Partial<Connection>) => onChange({ ...value, ...patch });
  const url = urlLabel(providerId);
  const setHeader = (index: number, patch: Partial<HeaderRow>) => set({ headers: value.headers.map((row, i) => (i === index ? { ...row, ...patch } : row)) });
  return <div className="space-y-3">
    <label className="block space-y-1"><span className="text-xs font-medium">{url.label}</span>
      <input aria-label={url.label} className={`${inputClass} w-full`} onChange={(event) => set({ baseUrl: event.target.value })} placeholder={url.placeholder} type="url" value={value.baseUrl} />
      {url.help && <span className="block text-xs text-muted-foreground">{url.help}</span>}</label>
    {providerId === "azureopenai" && <label className="block space-y-1"><span className="text-xs font-medium">API version</span>
      <input aria-label="Azure API version" className={`${inputClass} w-full`} onChange={(event) => set({ apiVersion: event.target.value })} placeholder="2024-10-21" value={value.apiVersion} /></label>}
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2"><span className="text-xs font-medium">Custom headers (optional)</span>
        {headersOpen && value.headers.length < 10 && <Button onClick={() => set({ headers: [...value.headers, { name: "", value: "" }] })} size="sm" type="button" variant="secondary">Add header</Button>}</div>
      {!headersOpen && <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground"><span>{savedHeaderNames?.length ? `Saved: ${savedHeaderNames.join(", ")}` : "None saved"}</span><Button onClick={onReplaceHeaders} size="sm" type="button" variant="secondary">{savedHeaderNames?.length ? "Replace headers" : "Add headers"}</Button></div>}
      {headersOpen && value.headers.map((row, index) => <div className="flex flex-wrap gap-2" key={index}>
        <input aria-label={`Header ${index + 1} name`} autoComplete="off" className={`${inputClass} w-40 flex-1`} onChange={(event) => setHeader(index, { name: event.target.value })} placeholder="x-api-key" value={row.name} />
        <input aria-label={`Header ${index + 1} value`} autoComplete="off" className={`${inputClass} w-40 flex-[2]`} onChange={(event) => setHeader(index, { value: event.target.value })} placeholder="Value" type="password" value={row.value} />
        <Button aria-label={`Remove header ${index + 1}`} onClick={() => set({ headers: value.headers.filter((_, i) => i !== index) })} size="sm" type="button" variant="secondary">Remove</Button>
      </div>)}
      {headersOpen && <p className="text-xs text-muted-foreground">Sent with every request, for example to sign in to a proxy. Values are encrypted and never shown again.{savedHeaderNames?.length ? " Saving replaces all saved headers." : ""}</p>}
    </div>
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      {([["timeout", "Timeout (s)", "default"], ["maxRetries", "Retries", "default"], ["temperature", "Temperature", "default"], ["topP", "Top P", "default"]] as const).map(([field, label, placeholder]) =>
        <label className="block space-y-1" key={field}><span className="text-xs font-medium">{label}</span>
          <input aria-label={label} className={`${inputClass} w-full`} inputMode="decimal" onChange={(event) => set({ [field]: event.target.value } as Partial<Connection>)} placeholder={placeholder} value={value[field]} /></label>)}
    </div>
  </div>;
}

function ModelPicker({ label, models, listed, value, onChange }: { label: string; models: string[]; listed: boolean; value: string; onChange: (model: string) => void }) {
  const [custom, setCustom] = useState(!listed || (value !== "" && !models.includes(value)));
  return <div className="flex min-w-0 flex-1 flex-col gap-2">
    {listed && <select aria-label={label} className={`${inputClass} px-2`} onChange={(event) => { const next = event.target.value; setCustom(next === OTHER_MODEL); onChange(next === OTHER_MODEL ? "" : next); }} value={custom ? OTHER_MODEL : value}>
      {models.map((model) => <option key={model} value={model}>{model}</option>)}
      <option value={OTHER_MODEL}>Other model name…</option>
    </select>}
    {custom && <input aria-label={`${label} name`} autoComplete="off" className={inputClass} onChange={(event) => onChange(event.target.value)} placeholder="Model, fine-tuned model or deployment name" value={value} />}
    {custom && <p className="text-xs text-muted-foreground">{listed ? "" : "This service doesn't list its models. "}Syda sends one short test request to check this name.</p>}
  </div>;
}


async function send(url: string, method: string, body?: unknown) {
  const response = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : undefined, body: body ? JSON.stringify(body) : undefined });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : `Request failed. ${statusHint(response.status)}`);
  return payload;
}

function hasAdvancedValues(provider: Provider) {
  return provider.urlRequired || !!provider.baseUrl || provider.headerNames.length > 0
    || [provider.apiVersion, provider.timeout, provider.maxRetries, provider.temperature, provider.topP].some((value) => value !== null && value !== undefined);
}

type Form = { mode: "new" | "edit"; target: string };

/** AI model providers: connect one with a key, or edit a connected one, in the same form. */
export function AiProviders() {
  const [settings, setSettings] = useState<WorkspaceSettings>();
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  // Errors show next to the control that caused them: "page", "form", or "row:<provider>".
  const [error, setError] = useState<{ message: string; at: string }>();
  const [form, setForm] = useState<Form>();
  const [keyInput, setKeyInput] = useState("");
  const [manualProvider, setManualProvider] = useState("");
  const [connection, setConnection] = useState<Connection>(emptyConnection);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [replaceHeaders, setReplaceHeaders] = useState(true);
  const [needsProvider, setNeedsProvider] = useState(false);
  const [detected, setDetected] = useState<Detection>();
  const [models, setModels] = useState<{ models: string[]; listed: boolean; loading: boolean; note?: string }>({ models: [], listed: true, loading: false });
  const [selectedModel, setSelectedModel] = useState("");
  const [detecting, setDetecting] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/settings", { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error(`Could not load AI providers. ${statusHint(response.status)}`);
        return response.json();
      })
      .then(setSettings)
      .catch((fetchError) => { if (!controller.signal.aborted) setError({ message: fetchError instanceof Error ? fetchError.message : "AI providers are unavailable.", at: "page" }); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, []);

  async function run(action: () => Promise<void>, fallback: string, at: string, busy: (value: boolean) => void = setSaving) {
    busy(true);
    setError(undefined);
    try { await action(); } catch (actionError) {
      setError({ message: actionError instanceof Error ? actionError.message : fallback, at });
    } finally { busy(false); }
  }

  const errorAt = (at: string) => error?.at === at ? <div className="w-full scroll-mb-6" data-error-note><StatusMessage tone="destructive">{error.message}</StatusMessage></div> : null;

  // A new error may land below the fold; bring it into view.
  useEffect(() => {
    if (error) document.querySelector("[data-error-note]")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [error]);

  const editing = form?.mode === "edit" ? settings?.providers.find((item) => item.id === form.target) : undefined;
  const providerId = editing?.id ?? manualProvider;
  const urlRequired = providerId === "azureopenai" || providerId === "openai_compatible";
  const hasHeaders = connection.headers.some((row) => row.name.trim() && row.value.trim());
  const keyReady = keyInput.trim().length >= 3 || (hasHeaders && !!manualProvider);
  const urlReady = !urlRequired || !!connection.baseUrl.trim();
  const canCheck = keyReady && urlReady;
  // Say what's missing whenever Verify can't be pressed yet.
  const checkHint = canCheck ? undefined
    : !keyReady && keyInput.trim() ? "Enter at least 3 characters of the API key."
    : !keyReady ? (urlRequired ? `Paste your API key and the ${urlName(providerId)} to verify.` : "Paste your API key to verify.")
    : `Add the ${urlName(providerId)} under Advanced options to verify.`;
  const editKeyProblem = keyInput.trim() && keyInput.trim().length < 3 ? "Enter at least 3 characters of the API key, or leave it empty to keep the saved one." : undefined;
  const canSaveEdit = !!selectedModel.trim() && urlReady && !editKeyProblem;

  function closeForm() {
    setForm(undefined); setKeyInput(""); setManualProvider(""); setConnection(emptyConnection()); setShowAdvanced(false);
    setReplaceHeaders(true); setNeedsProvider(false); setDetected(undefined); setSelectedModel("");
    setModels({ models: [], listed: true, loading: false }); setError(undefined);
  }

  function openNew(target: string, needsUrl = false) {
    closeForm();
    if (target !== "any") { setManualProvider(target); setShowAdvanced(needsUrl); }
    setForm({ mode: "new", target });
  }

  function openEdit(provider: Provider) {
    closeForm();
    setForm({ mode: "edit", target: provider.id });
    setConnection(connectionFrom(provider));
    setShowAdvanced(hasAdvancedValues(provider));
    setReplaceHeaders(false);
    setSelectedModel(provider.model);
    setModels({ models: [], listed: true, loading: true });
    send(`/api/settings/models/${provider.id}`, "GET")
      .then((body) => setModels({ models: body.models, listed: body.listed, loading: false }))
      .catch((listError) => setModels({ models: [], listed: false, loading: false, note: `Couldn't load the model list (${listError instanceof Error ? listError.message : "unavailable"}). Type the model name instead.` }));
  }

  // The form opens where it was asked for; bring it into view and put the cursor in the key field.
  useEffect(() => {
    if (!form) return;
    const panel = document.querySelector<HTMLElement>("[data-add-panel]");
    panel?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    panel?.querySelector<HTMLInputElement>("input[aria-label='API key']")?.focus({ preventScroll: true });
  }, [form]);

  const detectKey = () => run(async () => {
    const body = await send("/api/settings/detect", "POST", { key: keyInput.trim(), provider: manualProvider || undefined, ...connectionPayload(connection, manualProvider, true) });
    if (body.needsProvider) {
      setNeedsProvider(true); setDetected(undefined);
    } else {
      setDetected(body); setSelectedModel(body.recommendedModel ?? ""); setNeedsProvider(false);
    }
  }, "Could not check this key.", "form", setDetecting);

  const saveNew = () => run(async () => {
    if (!detected) return;
    setSettings(await send("/api/settings/credentials", "POST", { key: keyInput.trim(), provider: detected.provider, model: selectedModel.trim(), ...connectionPayload(connection, detected.provider, true) }));
    closeForm();
  }, "Could not save this key.", "form");

  const saveEdit = () => run(async () => {
    if (!editing) return;
    setSettings(await send(`/api/settings/connection/${editing.id}`, "PUT", {
      ...connectionPayload(connection, editing.id, replaceHeaders),
      ...(keyInput.trim() ? { key: keyInput.trim() } : {}),
      ...(selectedModel.trim() !== editing.model ? { model: selectedModel.trim() } : {}),
    }));
    closeForm();
  }, "Could not save the changes.", "form");

  const removeKey = (provider: string) => run(async () => {
    setSettings(await send(`/api/settings/credentials/${provider}`, "DELETE"));
    closeForm();
  }, "Could not remove this provider.", `row:${provider}`);

  function renderForm(inRow: boolean) {
    const name = (settings?.providers ?? []).find((item) => item.id === form?.target)?.name ?? "provider";
    const isEdit = form?.mode === "edit";
    return <div data-add-panel className="w-full space-y-3 rounded-lg border bg-background p-3 scroll-my-4">
      <div className="flex items-center justify-between gap-3"><p className="text-sm font-semibold">{isEdit ? `Edit ${name}` : inRow ? `Connect ${name}` : "Connect a model provider"}</p><Button onClick={closeForm} size="sm" variant="secondary">Cancel</Button></div>
      {!inRow && <label className="block space-y-1"><span className="text-xs font-medium">Provider</span>
        <select aria-label="Provider for this key" className={`${inputClass} w-full px-2`} onChange={(event) => { setManualProvider(event.target.value); setDetected(undefined); setNeedsProvider(false); setError(undefined); if (event.target.value === "azureopenai" || event.target.value === "openai_compatible") setShowAdvanced(true); }} value={manualProvider}>
          <option value="">Detect from key</option>{(settings?.providers ?? []).map((provider) => <option key={provider.id} value={provider.id}>{provider.name}</option>)}
        </select></label>}
      <label className="block space-y-1"><span className="text-xs font-medium">API key</span>
        <input aria-label="API key" autoComplete="off" className={`${inputClass} w-full`} onChange={(event) => { setKeyInput(event.target.value); setDetected(undefined); setNeedsProvider(false); setError(undefined); }} placeholder={isEdit ? "Saved · leave empty to keep it" : hasHeaders ? "Optional when headers sign you in" : "Paste API key"} type="password" value={keyInput} /></label>
      {needsProvider && <p className="text-xs text-muted-foreground">Choose the provider for this key so Syda can verify it with the right service.</p>}
      <Button aria-expanded={showAdvanced} className="h-auto min-h-9 w-full justify-between whitespace-normal py-1.5 text-left" onClick={() => setShowAdvanced(!showAdvanced)} type="button" variant="secondary"><span>Advanced options <span className="font-normal text-muted-foreground">· {advancedSummary(providerId || detected?.provider || "")}</span></span><ChevronDown aria-hidden className={`transition-transform ${showAdvanced ? "rotate-180" : ""}`} /></Button>
      {showAdvanced && <div className="rounded-lg border bg-card p-3"><ConnectionFields
        headersOpen={replaceHeaders}
        onChange={(next) => { setConnection(next); setDetected(undefined); }}
        onReplaceHeaders={() => { setReplaceHeaders(true); setConnection({ ...connection, headers: [{ name: "", value: "" }] }); }}
        providerId={providerId || detected?.provider || "openai"}
        savedHeaderNames={editing?.headerNames}
        value={connection} /></div>}
      {isEdit ? <>
        <div className="space-y-1"><span className="text-xs font-medium">Model</span>
          {models.loading ? <p className="flex items-center gap-2 text-xs text-muted-foreground"><Spinner /> Loading models…</p>
            : <ModelPicker key={`edit-${form?.target}-${models.listed}-${models.models.length}`} label="Model" listed={models.listed} models={models.models} onChange={setSelectedModel} value={selectedModel} />}
          {models.note && <p className="text-xs text-muted-foreground">{models.note}</p>}
        </div>
        <Button disabled={saving || !canSaveEdit} onClick={() => void saveEdit()}>{saving ? "Checking…" : "Save changes"}</Button>
        {(editKeyProblem || !urlReady) && <p className="text-xs text-muted-foreground">{editKeyProblem ?? `Add the ${urlName(providerId)} under Advanced options to save.`}</p>}
        {errorAt("form")}
        <p className="text-xs text-muted-foreground">Saving checks the connection first. Your API key is encrypted and never shown again.</p>
      </> : <>
        <Button aria-describedby={checkHint ? "verify-hint" : undefined} disabled={!canCheck || detecting || saving} onClick={() => void detectKey()} variant={detected ? "outline" : "default"}>{detecting ? "Checking…" : manualProvider ? "Verify connection" : "Detect provider"}</Button>
        {!detected && checkHint && !detecting && <p className="text-xs text-muted-foreground" id="verify-hint">{checkHint}</p>}
        {!detected && errorAt("form")}
        {detected && <div className="space-y-3 rounded-lg border-[1.5px] border-success-fill bg-card p-3">
          <div className="space-y-1.5"><StatusMessage tone="success">{detected.providerName} connected</StatusMessage><p className="text-xs text-muted-foreground">{detected.listed ? `Key verified · ${detected.models.length} available text models` : "Reached the service · it doesn't list models, so enter the model or deployment name"}</p></div>
          <div className="flex flex-wrap items-start gap-2">
            <ModelPicker key={`new-${detected.provider}-${detected.listed}`} label="Model for new key" listed={detected.listed} models={detected.models} onChange={setSelectedModel} value={selectedModel} />
            <Button disabled={saving || !selectedModel.trim()} onClick={() => void saveNew()}>{saving ? "Saving…" : "Save and use this model"}</Button>
          </div>
          {errorAt("form")}
        </div>}
        <p className="text-xs text-muted-foreground">Your API key is encrypted and never shown again.{inRow ? "" : " Leave the provider on “Detect from key” and Syda recognises OpenAI, Anthropic, Gemini and xAI keys."}</p>
      </>}
    </div>;
  }

  const activeProvider = settings?.providers.find((provider) => provider.id === settings.activeProvider);
  const activeDescription = settings?.activeProvider === "offline" ? "Offline (no AI model)" : activeProvider ? `${activeProvider.name} · ${settings?.activeModel ?? ""}` : "No provider connected";

  return <Card>
    <CardHeader><CardTitle>AI models</CardTitle><CardDescription>Providers Syda uses to design scenarios and generate data. Choose which one a chat uses from the model menu in the chat box.</CardDescription></CardHeader>
    <CardContent className="space-y-4">
      {errorAt("page")}
      {loading ? <div className="flex items-center gap-2 py-6 text-sm text-muted-foreground"><Spinner /> Loading providers…</div> : settings && <>
        <p className="flex flex-wrap items-center gap-x-2 gap-y-1 rounded-lg bg-secondary px-3 py-2.5 text-sm"><span className="text-muted-foreground">Chats use</span><span className="font-mono font-medium">{activeDescription}</span></p>
        <ul className="divide-y rounded-lg border" aria-label="AI model providers">
          {settings.providers.map((provider) => {
            const extras = [provider.baseUrl, provider.headerNames.length ? `${provider.headerNames.length} header${provider.headerNames.length === 1 ? "" : "s"}` : ""].filter(Boolean).join(" · ");
            const open = form?.target === provider.id;
            return <li className="flex flex-wrap items-center gap-3 px-3 py-3" key={provider.id}>
              <div className="min-w-0 flex-1 basis-48">
                <div className="flex flex-wrap items-center gap-2"><span className="text-sm font-semibold">{provider.name}</span>{provider.configured ? <StatusBadge tone="success">Connected</StatusBadge> : <StatusBadge sign="needed" tone="neutral">Not connected</StatusBadge>}</div>
                {provider.configured && <p className="mt-1 truncate font-mono text-xs text-muted-foreground">{provider.model}{extras ? ` · ${extras}` : ""}</p>}
              </div>
              {!open && <div className="flex flex-wrap items-center gap-1.5">
                {provider.configured ? <>
                  <Button disabled={saving} onClick={() => openEdit(provider)} size="sm" variant="outline">Edit</Button>
                  {provider.source === "user" && <Button disabled={saving} onClick={() => void removeKey(provider.id)} size="sm" variant="destructive">Remove</Button>}
                </> : <Button disabled={saving} onClick={() => openNew(provider.id, provider.urlRequired)} size="sm" variant="outline">Connect</Button>}
              </div>}
              {open && renderForm(true)}
              {error?.at === `row:${provider.id}` && errorAt(`row:${provider.id}`)}
            </li>;
          })}
        </ul>
        {form?.target === "any" ? renderForm(false) : <div className="flex flex-wrap items-center justify-between gap-2"><p className="text-xs text-muted-foreground">Running jobs keep the provider they started with.</p><Button onClick={() => openNew("any")} size="sm" variant="outline">Add by API key</Button></div>}
      </>}
      {!loading && !settings && <Button variant="outline" onClick={() => window.location.reload()}>Retry</Button>}
    </CardContent>
  </Card>;
}
