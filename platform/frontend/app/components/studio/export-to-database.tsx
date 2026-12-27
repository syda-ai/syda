import { useState } from "react";
import { Link } from "react-router";
import { Button } from "~/components/ui/button";
import { Input } from "~/components/ui/input";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "~/components/ui/dialog";
import { useLiveProfiles } from "./live-connections";
import { StatusMessage } from "~/components/studio/status";
import { statusHint } from "~/lib/http-errors";
import { exportSummary, type ExportResult } from "~/lib/export-summary";


/** Write a run's tables into a saved connection, or test the write first (rolled back, nothing changes). */
export function ExportToDatabase({ jobId, defaultProfileId, tables, leftOut }: {
  jobId: string;
  /** Preselected connection, such as the chat's database. */ defaultProfileId?: string;
  /** Write only these tables (those the chat's database has). */ tables?: string[];
  /** Run tables left out, to say so. */ leftOut?: string[];
}) {
  const { profiles } = useLiveProfiles();
  const [open, setOpen] = useState(false);
  const [profileId, setProfileId] = useState(defaultProfileId ?? "");
  const [password, setPassword] = useState("");
  const [ifExists, setIfExists] = useState<"append" | "replace" | "fail">("append");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ExportResult>();
  const profile = profiles.find(p => p.id === profileId) ?? profiles[0];

  const close = (next: boolean) => { setOpen(next); if (!next) { setPassword(""); setError(""); setResult(undefined); } };
  const exportData = async (dryRun = false) => {
    if (!profile) return;
    setBusy(true); setError(""); setResult(undefined);
    try {
      const response = await fetch("/api/connections/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...profile, port: Number(profile.port), password, profileId: profile.id, jobId, ifExists, dryRun, ...(tables?.length ? { tableFilter: tables } : {}) }), signal: AbortSignal.timeout(300000) });
      const body = await response.json().catch(() => ({ detail: "The export service is unavailable. Check that the backend is running, then retry." }));
      if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Export failed. ${statusHint(response.status)}`);
      setResult(body);
    } catch (cause) {
      setError(cause instanceof Error && cause.name === "TimeoutError" ? "The export timed out. Some tables may have been written; check the database before retrying." : cause instanceof Error ? cause.message : "Export failed. Please retry.");
    } finally { setBusy(false); }
  };

  return <>
    <Button size="sm" variant="outline" onClick={() => setOpen(true)}>Export to database</Button>
    <Dialog open={open} onOpenChange={close}><DialogContent className="w-[calc(100%-2rem)] max-w-lg">
      <DialogHeader><DialogTitle>Export to database</DialogTitle><DialogDescription>Write every generated table into a saved connection, parents before children.</DialogDescription></DialogHeader>
      {!profiles.length ? <p className="text-sm text-muted-foreground">No saved connections yet. <Link className="font-semibold text-link underline decoration-[1.5px] underline-offset-3" to="/connections">Add one on the Connections page</Link>, then come back.</p> : <div className="grid gap-3">
        <label className="flex flex-col gap-1 text-xs">Connection<select className="h-9 rounded-xl border bg-background px-3" disabled={busy} value={profile?.id} onChange={e => setProfileId(e.target.value)}>{profiles.map(p => <option key={p.id} value={p.id}>{p.name} — {p.dialect} · {p.host}/{p.database}</option>)}</select></label>
        <label className="flex flex-col gap-1 text-xs">Password for {profile?.username}<Input type="password" autoComplete="off" disabled={busy} value={password} placeholder={profile?.hasPassword ? "Saved · leave blank to use it" : undefined} onChange={e => setPassword(e.target.value)} /></label>
        {tables?.length && leftOut?.length ? <p className="text-xs text-muted-foreground">Writes {tables.join(", ")}. Leaves out {leftOut.join(", ")}: not in this chat's database.</p> : null}
        <label className="flex flex-col gap-1 text-xs">If a table already exists<select className="h-9 rounded-xl border bg-background px-3" disabled={busy} value={ifExists} onChange={e => setIfExists(e.target.value as typeof ifExists)}><option value="append">Append rows</option><option value="replace">Replace rows (deletes the rows already there)</option><option value="fail">Stop without writing</option></select></label>
        {error && <StatusMessage tone="destructive">{error}</StatusMessage>}
        {result && <p role="status" className="text-sm">{exportSummary(result)}</p>}
        <div className="grid grid-cols-2 gap-2">
          <Button variant="outline" disabled={busy || !(password || profile?.hasPassword)} onClick={() => void exportData(true)}>{busy ? "Testing…" : "Test without writing"}</Button>
          <Button disabled={busy || !(password || profile?.hasPassword)} onClick={() => void exportData()}>{busy ? "Exporting…" : "Export"}</Button>
        </div>
      </div>}
    </DialogContent></Dialog>
  </>;
}

