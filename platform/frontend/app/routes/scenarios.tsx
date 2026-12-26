import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router";

import type { Route } from "./+types/scenarios";
import { AppShell } from "~/components/studio/app-shell";
import { Alert, AlertDescription } from "~/components/ui/alert";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "~/components/ui/dialog";
import { Button, buttonVariants } from "~/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "~/components/ui/card";
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "~/components/ui/empty";
import { Spinner } from "~/components/ui/spinner";
import { instanceNoun } from "~/lib/scenario-words";
import type { SavedScenario } from "~/lib/studio-types";
import { JobStatusBadge, StatusBadge, StatusMessage } from "~/components/studio/status";
import { chatStarted, onChatRenamed } from "~/lib/chats";
import { groupScenarios } from "~/lib/scenario-groups";
import { statusHint } from "~/lib/http-errors";

export function meta({}: Route.MetaArgs) {
  return [{ title: "Scenarios — Syda" }];
}

function DeleteScenarioButton({ scenario, onDeleted }: { scenario: SavedScenario; onDeleted: (id: string) => void }) {
  const [open, setOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string>();

  const deleteScenario = async () => {
    setDeleting(true);
    setError(undefined);
    try {
      const response = await fetch(`/api/scenarios/${scenario.id}`, { method: "DELETE" });
      if (!response.ok && response.status !== 404) {
        const body = await response.json().catch(() => undefined) as { detail?: string } | undefined;
        throw new Error(typeof body?.detail === "string" ? body.detail : `Could not delete scenario. ${statusHint(response.status)}`);
      }
      setOpen(false);
      onDeleted(scenario.id);
      window.dispatchEvent(new Event("syda:scenarios-changed"));
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : "Could not delete scenario. Please try again.");
    } finally {
      setDeleting(false);
    }
  };

  return <Dialog open={open} onOpenChange={(nextOpen) => { if (!deleting) { setOpen(nextOpen); setError(undefined); } }}>
    <DialogTrigger render={<Button variant="destructive" size="sm" aria-label={`Delete ${scenario.title}`} />}>Delete</DialogTrigger>
    <DialogContent showCloseButton={!deleting}>
      <DialogHeader>
        <DialogTitle>Delete scenario?</DialogTitle>
        <DialogDescription>Delete “{scenario.title}”? Its chat and runs are kept; find the runs under All runs.</DialogDescription>
      </DialogHeader>
      {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
      <DialogFooter>
        <Button variant="outline" disabled={deleting} onClick={() => setOpen(false)}>Cancel</Button>
        <Button variant="destructive" disabled={deleting} onClick={deleteScenario}>
          {deleting && <Spinner data-icon="inline-start" />}
          {deleting ? "Deleting…" : "Delete scenario"}
        </Button>
      </DialogFooter>
    </DialogContent>
  </Dialog>;
}

const FINISHED = ["complete", "failed", "cancelled"];

/** How often it was run and how the latest run went. */
function RunSummary({ scenario }: { scenario: SavedScenario }) {
  if (!scenario.lastRun) return <StatusBadge tone="neutral">Not run yet</StatusBadge>;
  const count = scenario.runCount ?? 1;
  return <>
    <JobStatusBadge job={scenario.lastRun} />
    <Link className="text-xs text-link underline underline-offset-3" to={`/scenarios/${scenario.id}?tab=runs`}>{count.toLocaleString()} {count === 1 ? "run" : "runs"}</Link>
    {scenario.lastRun.createdAt && <span className="text-xs text-muted-foreground">last on {new Date(scenario.lastRun.createdAt).toLocaleDateString()}</span>}
  </>;
}

export default function Scenarios() {
  const [scenarios, setScenarios] = useState<SavedScenario[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string>();

  const refresh = useCallback(async () => {
    try {
      const response = await fetch("/api/scenarios?limit=100");
      if (!response.ok) throw new Error(`Could not load scenarios. ${statusHint(response.status)}`);
      setScenarios(await response.json());
      setError(undefined);
    } catch (fetchError) {
      setError(fetchError instanceof Error ? fetchError.message : "Scenarios are unavailable.");
    } finally { setLoading(false); }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => onChatRenamed(() => void refresh()), [refresh]);
  // Follow runs that are still going; nothing to poll for otherwise.
  const running = scenarios.some((scenario) => scenario.lastRun && !FINISHED.includes(scenario.lastRun.status));
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => window.clearInterval(timer);
  }, [refresh, running]);

  return <AppShell title="Scenarios" headerActions={<Link className={buttonVariants({ size: "sm", variant: "outline" })} to="/history">All runs</Link>}>
    <main className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8">
      <div className="mx-auto max-w-6xl space-y-5">
        {error && <StatusMessage tone="destructive">{error}</StatusMessage>}
        {loading ? <div className="flex items-center gap-2 py-12 text-sm text-muted-foreground"><Spinner /> Loading scenarios…</div> : scenarios.length === 0 ? (
          <Card><CardContent><Empty><EmptyHeader><EmptyTitle>No saved scenarios yet</EmptyTitle><EmptyDescription>Describe one in a chat and it is saved here by itself.</EmptyDescription></EmptyHeader><Link className={buttonVariants({})} to="/app">New scenario</Link></Empty></CardContent></Card>
        ) : groupScenarios(scenarios).map((group) => <Card className="gap-0 py-0" key={group.chat?.id ?? group.scenarios[0].id}>
          {group.chat && <CardHeader className="border-b bg-muted/40 px-4 py-3! sm:px-6">
            <CardTitle className="text-xs font-semibold">Designed together in <Link className="text-link underline decoration-[1.5px] underline-offset-3" to={`/app/${group.chat.id}`}>{group.chat.title}</Link><span className="font-normal text-muted-foreground">{group.chat.startedAt && ` · ${chatStarted(group.chat.startedAt)}`} · {group.scenarios.length} scenarios</span></CardTitle>
          </CardHeader>}
          <CardContent className="px-0"><ul className="divide-y">
            {group.scenarios.map((scenario) => <li className="flex items-start gap-4 px-4 py-4 sm:px-6" key={scenario.id}>
              <div className="min-w-0 flex-1 space-y-2">
                <div>
                  <Link className="font-semibold text-link underline decoration-[1.5px] underline-offset-3" to={`/scenarios/${scenario.id}`}>{scenario.title}</Link>
                  <p className="mt-1 line-clamp-2 text-xs text-muted-foreground">{scenario.description}</p>
                </div>
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                  <RunSummary scenario={scenario} />
                  <span className="text-xs text-muted-foreground tabular-nums">{scenario.recordCount.toLocaleString()} {instanceNoun(scenario.configuration).many}</span>
                </div>
              </div>
              <DeleteScenarioButton scenario={scenario} onDeleted={(id) => setScenarios((current) => current.filter((item) => item.id !== id))} />
            </li>)}
          </ul></CardContent>
        </Card>)}
      </div>
    </main>
  </AppShell>;
}
