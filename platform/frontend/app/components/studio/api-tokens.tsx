import { useEffect, useState } from "react";

import { StatusMessage } from "~/components/studio/status";
import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "~/components/ui/card";
import { statusHint } from "~/lib/http-errors";

type Scope = "read" | "edit" | "run" | "export";
export type ApiToken = { id: string; name: string; prefix: string; scopes: Scope[]; createdAt: string; expiresAt: string | null; lastUsedAt: string | null };

const SCOPES: { id: Scope; label: string; hint: string }[] = [
  { id: "read", label: "Read", hint: "scenarios, runs, results and data" },
  { id: "edit", label: "Edit", hint: "create, change and delete scenarios" },
  { id: "run", label: "Run", hint: "start and cancel runs; draft scenarios with AI; test writes to a database (rolled back)" },
  { id: "export", label: "Export", hint: "write runs into your databases" },
];
const EXPIRY = [{ days: 30, label: "30 days" }, { days: 90, label: "90 days" }, { days: 365, label: "1 year" }, { days: 0, label: "Never" }];
const inputClass = "h-10 min-w-0 rounded-lg border-[1.5px] border-input bg-card px-3 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/30";

const day = (iso: string | null) => (iso ? new Date(iso).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : null);

async function detail(response: Response, doing: string) {
  const body = await response.json().catch(() => null);
  const reason = typeof body?.detail === "string" ? body.detail : statusHint(response.status);
  return `Could not ${doing}. ${reason}`;
}

/** Personal access tokens for the Studio API (/api/v1): create (shown once), list, revoke. */
export function ApiTokens() {
  const [tokens, setTokens] = useState<ApiToken[] | null>(null);
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [scopes, setScopes] = useState<Scope[]>(["read", "run"]);
  const [days, setDays] = useState(90);
  const [made, setMade] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const response = await fetch("/api/settings/tokens");
    if (!response.ok) { setError(await detail(response, "load your API tokens")); setTokens([]); return; }
    setTokens(await response.json());
  };
  useEffect(() => { void load(); }, []);

  const toggle = (scope: Scope) => setScopes(current => scope === "read" ? current : current.includes(scope) ? current.filter(s => s !== scope) : [...current, scope]);

  const create = async () => {
    setBusy(true); setError(null);
    try {
      const response = await fetch("/api/settings/tokens", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.trim(), scopes, expiresInDays: days || null }),
      });
      if (!response.ok) { setError(await detail(response, "create the token")); return; }
      const body = await response.json();
      setMade(body.token); setCopied(false); setCreating(false); setName(""); setScopes(["read", "run"]); setDays(90);
      await load();
    } finally { setBusy(false); }
  };

  const revoke = async (token: ApiToken) => {
    setError(null);
    const response = await fetch(`/api/settings/tokens/${token.id}`, { method: "DELETE" });
    if (!response.ok && response.status !== 404) { setError(await detail(response, "revoke the token")); return; }
    await load();
  };

  const copy = async () => {
    if (!made) return;
    try { await navigator.clipboard.writeText(made); setCopied(true); } catch { setCopied(false); }
  };

  return <Card>
    <CardHeader>
      <CardTitle>API tokens</CardTitle>
      <CardDescription>Let scripts, CI jobs and AI tools (such as the Syda MCP server) use your scenarios through the Studio API. A token acts as you, with only the access you give it. Send it as <code className="text-xs">Authorization: Bearer …</code> to <code className="text-xs">/api/v1</code>.</CardDescription>
      {!creating && <CardAction><Button size="sm" variant="outline" onClick={() => { setCreating(true); setMade(null); }}>Create token</Button></CardAction>}
    </CardHeader>
    <CardContent className="flex flex-col gap-3">
      {error && <StatusMessage tone="destructive">{error}</StatusMessage>}
      {made && <div className="flex flex-col gap-2 rounded-xl border border-primary/40 bg-primary/5 p-3 text-sm">
        <p className="font-medium">Copy your new token now. It won't be shown again.</p>
        <div className="flex flex-col gap-2 sm:flex-row">
          <input readOnly value={made} aria-label="New API token" className={`${inputClass} flex-1 font-mono text-xs`} onFocus={event => event.currentTarget.select()} />
          <div className="flex gap-2"><Button size="sm" onClick={() => void copy()}>{copied ? "Copied" : "Copy"}</Button><Button size="sm" variant="outline" onClick={() => setMade(null)}>Done</Button></div>
        </div>
      </div>}
      {creating && <form className="flex flex-col gap-3 rounded-xl border p-3 text-sm" onSubmit={event => { event.preventDefault(); void create(); }}>
        <label className="flex flex-col gap-1 text-xs">Name
          <input className={inputClass} value={name} maxLength={80} required placeholder="Nightly CI, Cursor on my laptop…" onChange={event => setName(event.target.value)} />
        </label>
        <fieldset className="flex flex-col gap-1.5 text-xs"><legend className="mb-1">Access</legend>
          {SCOPES.map(scope => <label key={scope.id} className="flex items-start gap-2">
            <input type="checkbox" className="mt-0.5" checked={scopes.includes(scope.id)} disabled={scope.id === "read"} onChange={() => toggle(scope.id)} />
            <span><span className="font-medium">{scope.label}</span> <span className="text-muted-foreground">— {scope.hint}{scope.id === "read" ? " (always on)" : ""}</span></span>
          </label>)}
        </fieldset>
        <label className="flex flex-col gap-1 text-xs">Expires after
          <select className={inputClass} value={days} onChange={event => setDays(Number(event.target.value))}>
            {EXPIRY.map(option => <option key={option.days} value={option.days}>{option.label}</option>)}
          </select>
        </label>
        <div className="flex gap-2"><Button size="sm" type="submit" disabled={busy || !name.trim()}>{busy ? "Creating…" : "Create token"}</Button><Button size="sm" type="button" variant="outline" onClick={() => setCreating(false)}>Cancel</Button></div>
      </form>}
      {tokens && tokens.length > 0 && <ul className="divide-y rounded-xl border text-sm">{tokens.map(token => <li key={token.id} className="flex flex-col gap-2 px-3 py-2 sm:flex-row sm:items-center sm:gap-3">
        <div className="min-w-0 sm:flex-1">
          <div className="flex flex-wrap items-center gap-2"><span className="truncate font-medium">{token.name}</span>{token.scopes.map(scope => <Badge key={scope} variant="outline" className="shrink-0">{scope}</Badge>)}</div>
          <p className="truncate text-xs text-muted-foreground"><span className="font-mono">{token.prefix}…</span> · {token.lastUsedAt ? `last used ${day(token.lastUsedAt)}` : "never used"} · {token.expiresAt ? `expires ${day(token.expiresAt)}` : "never expires"}</p>
        </div>
        <Button size="sm" variant="destructive" className="shrink-0 self-start sm:self-auto" onClick={() => void revoke(token)}>Revoke</Button>
      </li>)}</ul>}
      {tokens && tokens.length === 0 && !creating && !made && <p className="text-xs text-muted-foreground">No tokens yet.</p>}
    </CardContent>
  </Card>;
}
