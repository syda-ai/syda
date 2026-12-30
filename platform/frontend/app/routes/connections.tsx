import { useState } from "react";
import { useNavigate } from "react-router";

import type { Route } from "./+types/connections";
import { AiProviders } from "~/components/studio/ai-providers";
import { ApiTokens } from "~/components/studio/api-tokens";
import { ExtensionSlot } from "~/lib/extensions";
import { AppShell } from "~/components/studio/app-shell";
import { ConnectionDialog, DdlDialog, loadProfileSchema, newProfile, useLiveProfiles, type Profile, type SchemaSource } from "~/components/studio/live-connections";
import { StatusMessage } from "~/components/studio/status";
import { SchemaExplorer } from "~/components/studio/schema-explorer";
import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "~/components/ui/card";
import { Empty, EmptyHeader, EmptyTitle } from "~/components/ui/empty";

export function meta({}: Route.MetaArgs) {
  return [{ title: "Connections — Syda" }];
}

export default function Connections() {
  const navigate = useNavigate();
  const { profiles, save, remove } = useLiveProfiles();
  const [source, setSource] = useState<SchemaSource | null>(null);
  // `editing` outlives `open` so the dialog keeps its content while it animates closed.
  const [editing, setEditing] = useState<{ profile: Profile; saved: boolean; key: number } | null>(null);
  const [open, setOpen] = useState(false);
  const [pasting, setPasting] = useState(false);
  const [notice, setNotice] = useState<{ tone: "success" | "destructive"; text: string } | null>(null);
  const [reading, setReading] = useState<string | null>(null);
  const viewTables = async (profile: Profile) => {
    setReading(profile.id); setNotice(null);
    try { setSource(await loadProfileSchema(profile.id)); }
    catch (cause) { setNotice({ tone: "destructive", text: cause instanceof Error ? cause.message : "Could not read the tables. Please retry." }); }
    finally { setReading(null); }
  };
  const saved = (profile: Profile, tableCount: number | null) => setNotice({ tone: "success", text: `Connected to ${profile.name}${tableCount === null ? "" : ` · ${tableCount} ${tableCount === 1 ? "table" : "tables"}`}. Choose it from Database in the chat box.` });
  const edit = (profile: Profile) => { setEditing({ profile: { ...profile }, saved: profiles.some(p => p.id === profile.id), key: Date.now() }); setOpen(true); };
  const tables = source ? Object.keys(source.schemas).length : 0;

  return <AppShell title="Connections">
    <main className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8">
      <div className="mx-auto flex max-w-3xl flex-col gap-5">
        <AiProviders />
        <Card>
          <CardHeader>
            <CardTitle>Databases</CardTitle>
            <CardDescription>PostgreSQL, MySQL, Oracle, or SQL Server. Syda reads table structure, comments and approximate table sizes, not your records, unless you switch on example values for a connection. Passwords are stored encrypted. Database not reachable from Syda? Paste its DDL instead.</CardDescription>
            {profiles.length > 0 && <CardAction className="flex gap-2"><Button size="sm" variant="outline" onClick={() => setPasting(true)}>Paste DDL</Button><Button size="sm" variant="outline" onClick={() => edit(newProfile())}>Add database</Button></CardAction>}
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            {notice && <StatusMessage tone={notice.tone}>{notice.text}</StatusMessage>}
            {profiles.length === 0
              ? <Empty><EmptyHeader><EmptyTitle>No databases yet</EmptyTitle></EmptyHeader><div className="flex flex-wrap justify-center gap-2"><Button variant="outline" onClick={() => edit(newProfile())}>Add database</Button><Button variant="secondary" onClick={() => setPasting(true)}>Paste DDL</Button></div></Empty>
              : <ul className="divide-y rounded-xl border text-sm">{profiles.map(p => <li key={p.id} className="flex flex-col gap-2 px-3 py-2 sm:flex-row sm:items-center sm:gap-3">
                  <div className="min-w-0 sm:flex-1">
                    <div className="flex items-center gap-2"><span className="truncate font-medium">{p.name}</span><Badge variant="outline" className="shrink-0">{p.dialect}</Badge></div>
                    <p className="truncate text-xs text-muted-foreground">{p.username}@{p.host}:{p.port}/{p.database}{p.hasPassword ? "" : " · password needed"}{p.exampleValues ? " · example values on" : ""}</p>
                  </div>
                  <div className="flex shrink-0 flex-wrap gap-1">
                    <Button size="sm" variant="outline" onClick={() => edit(p)}>Edit</Button>
                    <Button size="sm" variant="outline" disabled={!p.hasPassword || reading !== null} onClick={() => void viewTables(p)}>{reading === p.id ? "Reading…" : "View tables"}</Button>
                    <Button size="sm" variant="destructive" onClick={() => remove(p.id)}>Remove</Button>
                  </div>
                </li>)}</ul>}
          </CardContent>
        </Card>
        {source && <Card>
          <CardHeader>
            <CardTitle>{source.name}</CardTitle>
            <CardDescription>{tables ? `${tables} tables. The structure is shared with your AI provider.` : "No tables found in this database."}</CardDescription>
          </CardHeader>
          <CardContent><SchemaExplorer key={source.name} schemas={source.schemas} /></CardContent>
          <CardFooter className="gap-2">
            <Button disabled={!tables} onClick={() => navigate("/app", { state: { schemaSource: source } })}>Use schema in new chat</Button>
            <Button variant="secondary" onClick={() => setSource(null)}>Clear</Button>
          </CardFooter>
        </Card>}
        <ApiTokens />
        <ExtensionSlot name="connections.end" />
      </div>
    </main>
    <DdlDialog open={pasting} onOpenChange={setPasting} onLoaded={setSource} />
    {editing && <ConnectionDialog key={editing.key} initial={editing.profile} isSaved={editing.saved} open={open} onOpenChange={setOpen} onSaved={saved} save={save} />}
  </AppShell>;
}
