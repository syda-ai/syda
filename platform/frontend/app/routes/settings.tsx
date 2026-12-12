import { useEffect, useState } from "react";
import { ChevronDown } from "lucide-react";

import type { Route } from "./+types/settings";
import { AppShell } from "~/components/studio/app-shell";
import { StatusBadge, StatusMessage } from "~/components/studio/status";
import { Button } from "~/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "~/components/ui/card";
import { Spinner } from "~/components/ui/spinner";

type Provider = {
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
type WorkspaceSettings = {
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

export function meta({}: Route.MetaArgs) { return [{ title: "Settings — Syda" }]; }

export default function Settings() {
  const [settings, setSettings] = useState<WorkspaceSettings>();
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  // Errors show next to the control that caused them: "page", "add", or "row:<provider>".
  const [error, setError] = useState<{ message: string; at: string }>();
  const [keyInput, setKeyInput] = useState("");
  const [manualProvider, setManualProvider] = useState("");
  const [connection, setConnection] = useState<Connection>(emptyConnection);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [needsProvider, setNeedsProvider] = useState(false);
  const [detected, setDetected] = useState<Detection>();
  const [selectedModel, setSelectedModel] = useState("");
  const [detecting, setDetecting] = useState(false);
  const [editingModel, setEditingModel] = useState<string>();
  const [availableModels, setAvailableModels] = useState<{ models: string[]; listed: boolean }>({ models: [], listed: true });
  const [editingConnection, setEditingConnection] = useState<string>();
  const [editConnection, setEditConnection] = useState<Connection>(emptyConnection);
  const [replaceHeaders, setReplaceHeaders] = useState(false);
  const [newKey, setNewKey] = useState("");
  // Where the add-key form is open: a provider id (inline under that row), "any" (bottom), or closed.
  const [addingFor, setAddingFor] = useState<string>();

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/settings", { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error(`Could not load settings (${response.status}).`);
        return response.json();
      })
      .then(setSettings)
      .catch((fetchError) => { if (!controller.signal.aborted) setError({ message: fetchError instanceof Error ? fetchError.message : "Settings are unavailable.", at: "page" }); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, []);

  async function send(url: string, method: string, body?: unknown) {
    const response = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : undefined, body: body ? JSON.stringify(body) : undefined });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : `Request failed (${response.status}).`);
    return payload;
  }

  async function run(action: () => Promise<void>, fallback: string, at: string, busy: (value: boolean) => void = setSaving) {
    busy(true);
    setError(undefined);
    try { await action(); } catch (actionError) {
      setError({ message: actionError instanceof Error ? actionError.message : fallback, at });
    } finally { busy(false); }
  }

  const errorAt = (at: string) => error?.at === at ? <div className="w-full scroll-mb-6" data-error-note><StatusMessage tone="destructive">{error.message}</StatusMessage></div> : null;

  // A new error may land below the fold (the add panel sits at the bottom); bring it into view.
  useEffect(() => {
    if (error) document.querySelector("[data-error-note]")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [error]);

  function resetAddForm() {
    setKeyInput(""); setManualProvider(""); setConnection(emptyConnection()); setShowAdvanced(false);
    setNeedsProvider(false); setDetected(undefined); setSelectedModel("");
    setError(undefined);
  }

  const chooseProvider = (provider: string) => run(async () => setSettings(await send("/api/settings", "PUT", { provider })), "Could not save settings.", `row:${provider}`);

  const urlRequired = manualProvider === "azureopenai" || manualProvider === "openai_compatible";
  const hasHeaders = connection.headers.some((row) => row.name.trim() && row.value.trim());
  const keyReady = keyInput.trim().length >= 3 || (hasHeaders && !!manualProvider);
  const urlReady = !urlRequired || !!connection.baseUrl.trim();
  const canCheck = keyReady && urlReady;
  // Say what's missing whenever Verify can't be pressed yet.
  const checkHint = canCheck ? undefined
    : !keyReady && keyInput.trim() ? "Enter at least 3 characters of the API key."
    : !keyReady ? (urlRequired ? `Paste your API key and the ${urlName(manualProvider)} to verify.` : "Paste your API key to verify.")
    : `Add the ${urlName(manualProvider)} under Advanced options to verify.`;

  const detectKey = () => run(async () => {
    const body = await send("/api/settings/detect", "POST", { key: keyInput.trim(), provider: manualProvider || undefined, ...connectionPayload(connection, manualProvider, true) });
    if (body.needsProvider) {
      setNeedsProvider(true); setDetected(undefined);
    } else {
      setDetected(body); setSelectedModel(body.recommendedModel ?? ""); setNeedsProvider(false);
    }
  }, "Could not check this key.", "add", setDetecting);

  const saveKey = () => run(async () => {
    if (!detected) return;
    setSettings(await send("/api/settings/credentials", "POST", { key: keyInput.trim(), provider: detected.provider, model: selectedModel.trim(), ...connectionPayload(connection, detected.provider, true) }));
    resetAddForm(); setAddingFor(undefined);
  }, "Could not save this key.", "add");

  const showModels = (provider: string) => run(async () => {
    const body = await send(`/api/settings/models/${provider}`, "GET");
    setAvailableModels({ models: body.models, listed: body.listed });
    setEditingConnection(undefined);
    setEditingModel(provider);
    const currentModel = settings?.providers.find((item) => item.id === provider)?.model ?? "";
    setSelectedModel(currentModel || body.recommendedModel || "");
  }, "Could not load models.", `row:${provider}`, setDetecting);

  const saveModel = () => run(async () => {
    if (!editingModel) return;
    setSettings(await send(`/api/settings/models/${editingModel}`, "PUT", { model: selectedModel.trim() }));
    setEditingModel(undefined); setAvailableModels({ models: [], listed: true });
  }, "Could not save model.", `row:${editingModel}`);

  function openConnection(provider: Provider) {
    setEditingModel(undefined);
    setEditingConnection(provider.id);
    setEditConnection(connectionFrom(provider));
    setReplaceHeaders(false);
    setNewKey("");
  }

  const saveConnection = () => run(async () => {
    if (!editingConnection) return;
    setSettings(await send(`/api/settings/connection/${editingConnection}`, "PUT", {
      ...connectionPayload(editConnection, editingConnection, replaceHeaders),
      ...(newKey.trim() ? { key: newKey.trim() } : {}),
    }));
    setEditingConnection(undefined);
  }, "Could not save the connection.", `row:${editingConnection}`);

  const removeKey = (provider: string) => run(async () => {
    setSettings(await send(`/api/settings/credentials/${provider}`, "DELETE"));
    setEditingModel(undefined); setEditingConnection(undefined);
  }, "Could not remove this key.", `row:${provider}`);

  const activeProvider = settings?.providers.find((provider) => provider.id === settings.activeProvider);
  const activeDescription = settings?.activeProvider === "offline"
    ? "Offline · local schema synthesizer"
    : `${activeProvider?.name ?? "No provider"} · ${settings?.activeModel ?? ""}`;
  const choices = settings ? [
    { id: "automatic", name: "Automatic", detail: "Use the first connected provider", available: true, provider: undefined as Provider | undefined },
    ...settings.providers.map((provider) => ({ id: provider.id, name: provider.name, detail: provider.model || (provider.urlRequired ? "Add a key and URL" : "Choose a model after connecting"), available: provider.configured, provider })),
    { id: "offline", name: "Offline", detail: "Local schema synthesizer · no model API calls", available: true, provider: undefined as Provider | undefined },
  ] : [];

  function openAddForm(target: string, needsUrl = false) {
    resetAddForm();
    setEditingModel(undefined); setEditingConnection(undefined);
    if (target !== "any") { setManualProvider(target); setShowAdvanced(needsUrl); }
    setAddingFor(target);
  }

  // The form opens where it was asked for; bring it into view and put the cursor in the key field.
  useEffect(() => {
    if (!addingFor) return;
    const panel = document.querySelector<HTMLElement>("[data-add-panel]");
    panel?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    panel?.querySelector<HTMLInputElement>("input[aria-label='API key']")?.focus({ preventScroll: true });
  }, [addingFor]);

  function renderAddPanel(inRow: boolean) {
    return <div data-add-panel className={`space-y-3 rounded-lg border bg-muted/20 p-3 scroll-my-4 ${inRow ? "w-full sm:ml-7 sm:w-[calc(100%-1.75rem)]" : ""}`}>
              <div className="flex items-center justify-between gap-3"><p className="text-sm font-medium">{inRow ? `Connect ${(settings?.providers ?? []).find((item) => item.id === addingFor)?.name ?? "provider"}` : "Connect a model provider"}</p><Button onClick={() => { setAddingFor(undefined); resetAddForm(); }} size="sm" variant="secondary">Cancel</Button></div>
              <div className="flex flex-wrap gap-2">
                {!inRow && <select aria-label="Provider for this key" className={`${inputClass} w-full px-2 sm:w-auto sm:min-w-40`} onChange={(event) => { setManualProvider(event.target.value); setDetected(undefined); setNeedsProvider(false); setError(undefined); if (event.target.value === "azureopenai" || event.target.value === "openai_compatible") setShowAdvanced(true); }} value={manualProvider}>
                  <option value="">Detect from key</option>{(settings?.providers ?? []).map((provider) => <option key={provider.id} value={provider.id}>{provider.name}</option>)}
                </select>}
                <input aria-label="API key" autoComplete="off" className={`${inputClass} w-full sm:w-auto sm:flex-1`} onChange={(event) => { setKeyInput(event.target.value); setDetected(undefined); setNeedsProvider(false); setError(undefined); }} placeholder={hasHeaders ? "API key (optional with headers)" : "Paste API key"} type="password" value={keyInput} />
              </div>
              {needsProvider && <p className="text-xs text-muted-foreground">Choose the provider for this key so Syda can verify it with the right service.</p>}
              <Button aria-expanded={showAdvanced} className="h-auto min-h-9 w-full justify-between whitespace-normal py-1.5 text-left" onClick={() => setShowAdvanced(!showAdvanced)} type="button" variant="secondary"><span>Advanced options <span className="font-normal text-muted-foreground">· {advancedSummary(manualProvider || detected?.provider || "")}</span></span><ChevronDown aria-hidden className={`transition-transform ${showAdvanced ? "rotate-180" : ""}`} /></Button>
              {showAdvanced && <div className="rounded-md border bg-background p-3"><ConnectionFields headersOpen onChange={(next) => { setConnection(next); setDetected(undefined); }} providerId={manualProvider || detected?.provider || "openai"} value={connection} /></div>}
              <Button aria-describedby={checkHint ? "verify-hint" : undefined} disabled={!canCheck || detecting || saving} onClick={() => void detectKey()} variant={detected ? "outline" : "default"}>{detecting ? "Checking…" : manualProvider ? "Verify connection" : "Detect provider"}</Button>
              {!detected && checkHint && !detecting && <p className="text-xs text-muted-foreground" id="verify-hint">{checkHint}</p>}
              {!detected && errorAt("add")}
              {detected && <div className="space-y-3 rounded-lg border-[1.5px] border-success-fill bg-card p-3">
                <div className="space-y-1.5"><StatusMessage tone="success">{detected.providerName} connected</StatusMessage><p className="text-xs text-muted-foreground">{detected.listed ? `Key verified · ${detected.models.length} available text models` : "Reached the service · it doesn't list models, so enter the model or deployment name"}</p></div>
                <div className="flex flex-wrap items-start gap-2">
                  <ModelPicker key={`new-${detected.provider}-${detected.listed}`} label="Model for new key" listed={detected.listed} models={detected.models} onChange={setSelectedModel} value={selectedModel} />
                  <Button disabled={saving || !selectedModel.trim()} onClick={() => void saveKey()}>{saving ? "Saving…" : "Save key and use model"}</Button>
                </div>
                {errorAt("add")}
              </div>}
              <p className="text-xs text-muted-foreground">Your API key is encrypted and never shown again.{inRow ? "" : " Leave the provider on “Detect from key” and Syda recognises OpenAI, Anthropic, Gemini and xAI keys."}</p>
            </div>;
  }

  return <AppShell title="Settings">
    <main className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8"><div className="mx-auto max-w-3xl space-y-6">
      {errorAt("page")}
      {loading ? <div className="flex items-center gap-2 py-12 text-sm text-muted-foreground"><Spinner /> Loading settings…</div> : settings && <>
        <Card>
          <CardHeader><CardTitle>Model provider</CardTitle><CardDescription>Used to design scenarios and generate data.</CardDescription></CardHeader>
          <CardContent className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-muted/50 px-3 py-2.5 text-sm"><span className="text-muted-foreground">Used for new requests</span><span className="font-medium">{activeDescription}</span></div>
            <div className="divide-y rounded-lg border" role="radiogroup" aria-label="Preferred provider">
              {choices.map((choice) => {
                const provider = choice.provider;
                const selected = settings.preferredProvider === choice.id;
                const extras = provider ? [provider.baseUrl, provider.headerNames.length ? `${provider.headerNames.length} header${provider.headerNames.length === 1 ? "" : "s"}` : ""].filter(Boolean).join(" · ") : "";
                return <div className={`flex flex-wrap items-center gap-3 px-3 py-3 ${selected ? "bg-selected" : ""}`} key={choice.id}>
                  <button type="button" role="radio" aria-checked={selected} disabled={!choice.available || saving} onClick={() => void chooseProvider(choice.id)} className="flex min-w-0 flex-1 items-center gap-3 text-left disabled:cursor-not-allowed disabled:opacity-60">
                    <span className={`flex size-[18px] shrink-0 items-center justify-center rounded-full border-[1.5px] ${selected ? "border-primary bg-primary" : choice.available ? "border-input" : "border-dashed border-input"}`}>{selected && <span className="size-[7px] rounded-full bg-primary-foreground" />}</span>
                    <span className="min-w-0 flex-1"><span className="flex flex-wrap items-center gap-2 text-sm font-medium">{choice.name}</span><span className={`mt-0.5 block truncate text-xs text-muted-foreground ${provider?.model ? "font-mono" : ""}`}>{choice.detail}{extras ? ` · ${extras}` : ""}</span></span>
                  </button>
                  {provider && <div className="flex w-full flex-wrap items-center gap-1.5 pl-7 sm:w-auto sm:shrink-0 sm:pl-0">
                    {provider.configured ? <StatusBadge tone="success">Connected</StatusBadge> : <StatusBadge sign="needed" tone="neutral">Key needed</StatusBadge>}
                    {provider.configured ? <>
                      <Button disabled={detecting || saving} onClick={() => void showModels(provider.id)} size="sm" variant="outline">Model</Button>
                      <Button disabled={saving} onClick={() => openConnection(provider)} size="sm" variant="outline">Connection</Button>
                      {provider.source === "user" && <Button disabled={saving} onClick={() => void removeKey(provider.id)} size="sm" variant="destructive">Remove</Button>}
                    </> : <Button disabled={saving} onClick={() => openAddForm(provider.id, provider.urlRequired)} size="sm" variant="outline">Add key</Button>}
                  </div>}
                  {provider && editingModel === provider.id && <div className="flex w-full flex-wrap items-start gap-2 pl-7">
                    <ModelPicker key={`model-${provider.id}`} label={`${provider.name} model`} listed={availableModels.listed} models={availableModels.models} onChange={setSelectedModel} value={selectedModel} />
                    <Button disabled={saving || !selectedModel.trim()} onClick={() => void saveModel()} size="sm">Save model</Button><Button onClick={() => { setEditingModel(undefined); setError(undefined); }} size="sm" variant="secondary">Cancel</Button>
                  </div>}
                  {provider && editingConnection === provider.id && <div className="w-full space-y-3 rounded-md border bg-muted/20 p-3 sm:ml-7 sm:w-[calc(100%-1.75rem)]">
                    <ConnectionFields headersOpen={replaceHeaders} onChange={setEditConnection} onReplaceHeaders={() => { setReplaceHeaders(true); setEditConnection({ ...editConnection, headers: [{ name: "", value: "" }] }); }} providerId={provider.id} savedHeaderNames={provider.headerNames} value={editConnection} />
                    <label className="block space-y-1"><span className="text-xs font-medium">New API key (optional)</span>
                      <input aria-label="New API key" autoComplete="off" className={`${inputClass} w-full`} onChange={(event) => setNewKey(event.target.value)} placeholder="Leave empty to keep the saved key" type="password" value={newKey} /></label>
                    <div className="flex flex-wrap gap-2"><Button disabled={saving} onClick={() => void saveConnection()} size="sm">{saving ? "Checking…" : "Save connection"}</Button><Button onClick={() => { setEditingConnection(undefined); setError(undefined); }} size="sm" variant="secondary">Cancel</Button></div>
                    <p className="text-xs text-muted-foreground">Saving checks the connection with the current model first.</p>
                  </div>}
                  {provider && addingFor === provider.id && renderAddPanel(true)}
                  {error?.at === `row:${choice.id}` && <div className="w-full sm:pl-7">{errorAt(`row:${choice.id}`)}</div>}
                </div>;
              })}
            </div>
            {saving && <p className="flex items-center gap-2 text-xs text-muted-foreground"><Spinner /> Saving…</p>}
            {addingFor === "any" ? renderAddPanel(false) : !addingFor && <div className="flex flex-wrap items-center justify-between gap-2"><p className="text-xs text-muted-foreground">Running jobs keep their provider. Generation falls back to local synthesis if a model call fails.</p><Button onClick={() => openAddForm("any")} size="sm" variant="outline">Add an API key</Button></div>}
          </CardContent>
        </Card>
      </>}
      {!loading && !settings && <Button variant="outline" onClick={() => window.location.reload()}>Retry</Button>}
    </div></main>
  </AppShell>;
}
