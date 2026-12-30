import { useEffect, useRef, useState } from "react";
import { Button } from "~/components/ui/button";
import { Input } from "~/components/ui/input";
import { Textarea } from "~/components/ui/textarea";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "~/components/ui/dialog";
import type { SchemaTable } from "~/lib/studio-types";
import { StatusMessage } from "~/components/studio/status";

export type Profile = { id: string; name: string; dialect: "PostgreSQL" | "MySQL" | "Oracle" | "SQL Server"; host: string; port: string; database: string; username: string; hasPassword?: boolean; exampleValues?: boolean };
export type SchemaSource = { name: string; schemas: Record<string, SchemaTable>; /** The saved connection the tables came from (absent for pasted DDL). */ profileId?: string };
export const newProfile = (): Profile => ({ id: crypto.randomUUID(), name: "", dialect: "PostgreSQL", host: "", port: "5432", database: "", username: "" });
const defaultPort = { PostgreSQL: "5432", MySQL: "3306", Oracle: "1521", "SQL Server": "1433" } as const;
const dialects = Object.keys(defaultPort) as Profile["dialect"][];

const errorDetail = (result: { detail?: unknown }, status: number, fallback: string) =>
  typeof result.detail === "string" ? result.detail : status === 401 ? "Sign in again to use your database connections." : fallback;

// Saved profiles only: an entry appears after GET /api/connections/profiles or a successful save().
export function useLiveProfiles() {
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    void fetch("/api/connections/profiles").then(r => r.ok ? r.json() : []).then((saved: (Omit<Profile, "port"> & { port: number })[]) => {
      // Keep any profile saved before the list arrived.
      setProfiles(prev => [...saved.map(p => ({ ...p, port: String(p.port) })), ...prev.filter(p => !saved.some(s => s.id === p.id))]);
    }).catch(() => undefined).finally(() => setLoaded(true));
  }, []);
  /** Tests the connection (with `password`, or the saved one) and saves it. Resolves to the number of tables found. */
  const save = async (profile: Profile, password: string): Promise<number | null> => {
    const response = await fetch(`/api/connections/profiles/${profile.id}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...profile, port: Number(profile.port), password: password || undefined }), signal: AbortSignal.timeout(60000) });
    const result = await response.json().catch(() => ({ detail: "The database service is unavailable. Check that the backend is running, then retry." }));
    if (!response.ok) throw new Error(errorDetail(result, response.status, "Check the connection fields and try again."));
    const saved = { ...profile, hasPassword: Boolean(result.hasPassword) };
    setProfiles(prev => prev.some(p => p.id === profile.id) ? prev.map(p => p.id === profile.id ? saved : p) : [...prev, saved]);
    return typeof result.tableCount === "number" ? result.tableCount : null;
  };
  const remove = (id: string) => { setProfiles(prev => prev.filter(p => p.id !== id)); void fetch(`/api/connections/profiles/${id}`, { method: "DELETE" }).catch(() => undefined); };
  return { profiles, loaded, save, remove };
}

/** Read a saved connection's table structure with its saved password. */
export async function loadProfileSchema(id: string): Promise<SchemaSource> {
  try {
    const response = await fetch(`/api/connections/profiles/${id}/schema`, { method: "POST", signal: AbortSignal.timeout(60000) });
    const result = await response.json().catch(() => ({ detail: "The database service is unavailable. Check that the backend is running, then retry." }));
    if (!response.ok) throw new Error(errorDetail(result, response.status, "Could not read this database's tables. Please retry."));
    return { name: result.name, schemas: result.schemas, profileId: id };
  } catch (cause) {
    throw cause instanceof Error && cause.name === "TimeoutError" ? new Error("Reading the tables timed out. Check server access to this database and retry.") : cause;
  }
}

const fields = [["name", "Connection name"], ["host", "Host"], ["port", "Port"], ["database", "Database / service name"], ["username", "Username"]] as const;

/** Add or edit one profile: test the connection, then save it with its password. Mount with a `key` per opening so state starts fresh. */
export function ConnectionDialog({ initial, isSaved, open, onOpenChange, onSaved, save }: {
  initial: Profile; isSaved: boolean; open: boolean; onOpenChange: (open: boolean) => void;
  onSaved: (profile: Profile, tableCount: number | null) => void; save: (profile: Profile, password: string) => Promise<number | null>;
}) {
  const [profile, setProfile] = useState(initial);
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const version = useRef(0);
  const update = (patch: Partial<Profile>) => { version.current++; setError(""); setProfile(p => ({ ...p, ...patch })); };
  const close = (next: boolean) => { if (!next) version.current++; onOpenChange(next); };
  const port = Number(profile.port);
  const keepsPassword = Boolean(initial.hasPassword);
  const ready = profile.host.trim() && profile.database.trim() && profile.username.trim() && /^\d+$/.test(profile.port) && port >= 1 && port <= 65535 && (password || keepsPassword);

  const testAndSave = async () => {
    const requestVersion = ++version.current;
    const named = { ...profile, name: (profile.name.trim() || `${profile.database} on ${profile.host}`).slice(0, 120) };
    setBusy(true); setError("");
    try {
      const tableCount = await save(named, password);
      if (requestVersion !== version.current) return;
      onSaved(named, tableCount);
      close(false);
    } catch (cause) {
      if (requestVersion === version.current) setError(cause instanceof Error && cause.name === "TimeoutError" ? "The connection timed out. Check server access to this database and retry." : cause instanceof Error ? cause.message : "Connection failed. Please retry.");
    } finally { if (requestVersion === version.current) setBusy(false); }
  };

  return <Dialog open={open} onOpenChange={close}>
    <DialogContent className="w-[calc(100%-2rem)] max-w-xl max-h-[85svh] overflow-y-auto">
      <DialogHeader>
        <DialogTitle>{isSaved ? initial.name : "Add connection"}</DialogTitle>
        <DialogDescription>Syda tests the connection, then saves it. The password is stored encrypted and is never shown again.</DialogDescription>
      </DialogHeader>
      <form className="grid gap-3 sm:grid-cols-2" onSubmit={e => { e.preventDefault(); if (ready && !busy) void testAndSave(); }}>
        <label className="flex flex-col gap-1 text-xs">Database type
          <select className="h-9 rounded-xl border bg-background px-3" disabled={busy} value={profile.dialect} onChange={e => { const dialect = e.target.value as Profile["dialect"]; update({ dialect, port: defaultPort[dialect] }); }}>
            {dialects.map(d => <option key={d}>{d}</option>)}
          </select>
        </label>
        {fields.map(([key, label]) => <label key={key} className="flex flex-col gap-1 text-xs">{label}
          <Input disabled={busy} value={profile[key]} placeholder={key === "name" ? "Optional" : undefined} onChange={e => update({ [key]: e.target.value })} />
          {key === "host" && <span className="text-muted-foreground">Must be reachable from the Syda server</span>}
        </label>)}
        <label className="flex flex-col gap-1 text-xs">Password
          <Input type="password" autoComplete="off" autoFocus={isSaved && !keepsPassword} disabled={busy} value={password} placeholder={keepsPassword ? "Saved · leave blank to keep" : undefined} onChange={e => { setPassword(e.target.value); setError(""); }} />
        </label>
        <label className="flex items-start gap-2 rounded-xl border p-3 text-xs sm:col-span-2">
          <input checked={Boolean(profile.exampleValues)} className="mt-0.5 size-4 shrink-0 accent-[var(--link)]" disabled={busy} onChange={e => update({ exampleValues: e.target.checked })} type="checkbox" />
          <span className="flex flex-col gap-0.5"><span className="text-sm font-medium">Use example values from this database</span><span className="text-muted-foreground">When its tables are used in a chat, Syda also reads the values of short-list columns, such as status or plan codes, so generated data uses your real codes. It reads at most 30 values per column and skips columns that look personal (names, emails, addresses, IDs, notes). Off by default.</span></span>
        </label>
        {error && <StatusMessage tone="destructive" className="sm:col-span-2">{error}</StatusMessage>}
        <DialogFooter className="sm:col-span-2">
          <Button type="button" variant="outline" onClick={() => close(false)}>Cancel</Button>
          <Button type="submit" disabled={busy || !ready}>{busy ? "Testing…" : error ? "Retry" : "Test & save"}</Button>
        </DialogFooter>
      </form>
    </DialogContent>
  </Dialog>;
}

/** Read table structure from a pasted CREATE TABLE script: for databases the Syda server cannot reach (private network, localhost). */
export function DdlDialog({ open, onOpenChange, onLoaded }: { open: boolean; onOpenChange: (open: boolean) => void; onLoaded: (source: SchemaSource) => void }) {
  const [dialect, setDialect] = useState<Profile["dialect"]>("PostgreSQL");
  const [name, setName] = useState("");
  const [ddl, setDdl] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const read = async () => {
    setBusy(true); setError("");
    try {
      const response = await fetch("/api/connections/ddl", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dialect, ddl }), signal: AbortSignal.timeout(60000) });
      const result = await response.json().catch(() => ({ detail: "The schema service is unavailable. Check that the backend is running, then retry." }));
      if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : response.status === 401 ? "Sign in again to read a schema." : "Check the script and try again. Scripts are limited to 2 MB.");
      onLoaded({ name: name.trim() || `Pasted ${dialect} schema`, schemas: result.schemas });
      onOpenChange(false);
    } catch (cause) {
      setError(cause instanceof Error && cause.name === "TimeoutError" ? "Reading the script timed out. Paste fewer tables and retry." : cause instanceof Error ? cause.message : "Could not read the script. Please retry.");
    } finally { setBusy(false); }
  };

  return <Dialog open={open} onOpenChange={onOpenChange}>
    <DialogContent className="w-[calc(100%-2rem)] max-w-2xl max-h-[85svh] overflow-y-auto">
      <DialogHeader>
        <DialogTitle>Paste DDL</DialogTitle>
        <DialogDescription>No network access to your database needed. Paste CREATE TABLE statements, for example from pg_dump --schema-only, mysqldump --no-data, SQL Developer, or SSMS "Script Table as". Syda parses the script; it never runs it.</DialogDescription>
      </DialogHeader>
      <form className="grid gap-3 sm:grid-cols-2" onSubmit={e => { e.preventDefault(); if (ddl.trim() && !busy) void read(); }}>
        <label className="flex flex-col gap-1 text-xs">Database type
          <select className="h-9 rounded-xl border bg-background px-3" disabled={busy} value={dialect} onChange={e => { setDialect(e.target.value as Profile["dialect"]); setError(""); }}>
            {dialects.map(d => <option key={d}>{d}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs">Schema name
          <Input disabled={busy} value={name} placeholder="Optional" onChange={e => setName(e.target.value)} />
        </label>
        <label className="flex flex-col gap-1 text-xs sm:col-span-2">DDL script
          <Textarea autoFocus spellCheck={false} disabled={busy} value={ddl} onChange={e => { setDdl(e.target.value); setError(""); }}
            placeholder={"CREATE TABLE customers (\n  id INT PRIMARY KEY,\n  email VARCHAR(255) NOT NULL UNIQUE\n);"}
            className="field-sizing-fixed h-72 resize-y overflow-auto font-mono text-xs md:text-xs" />
        </label>
        {error && <StatusMessage tone="destructive" className="sm:col-span-2">{error}</StatusMessage>}
        <DialogFooter className="sm:col-span-2">
          <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>Cancel</Button>
          <Button type="submit" disabled={busy || !ddl.trim()}>{busy ? "Reading script…" : "Read schema"}</Button>
        </DialogFooter>
      </form>
    </DialogContent>
  </Dialog>;
}
