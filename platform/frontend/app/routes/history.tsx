import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router";

import type { Route } from "./+types/history";
import { AppShell } from "~/components/studio/app-shell";
import { JobStatusBadge, RunMark } from "~/components/studio/status";
import { buttonVariants } from "~/components/ui/button";
import { Card, CardContent } from "~/components/ui/card";
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "~/components/ui/empty";
import { Input } from "~/components/ui/input";
import { Spinner } from "~/components/ui/spinner";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "~/components/ui/table";
import { chatStarted, onChatRenamed } from "~/lib/chats";
import type { GenerationJob } from "~/lib/studio-types";
import { StatusMessage } from "~/components/studio/status";
import { statusHint } from "~/lib/http-errors";

export function meta({}: Route.MetaArgs) { return [{ title: "All runs — Syda" }]; }


export default function GenerationHistory() {
  const [jobs, setJobs] = useState<GenerationJob[]>([]);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string>();

  const refresh = useCallback(async () => {
    try {
      const response = await fetch("/api/jobs?limit=100");
      if (!response.ok) throw new Error(`Could not load runs. ${statusHint(response.status)}`);
      setJobs(await response.json());
      setError(undefined);
    } catch (fetchError) {
      setError(fetchError instanceof Error ? fetchError.message : "Runs are unavailable.");
    } finally { setLoading(false); }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  useEffect(() => onChatRenamed(() => void refresh()), [refresh]);

  const filtered = jobs.filter((job) => `${job.scenario?.title ?? ""} ${job.chat?.title ?? ""} ${job.jobId}`.toLowerCase().includes(query.toLowerCase()) && (statusFilter === "all" || job.status === statusFilter));

  return <AppShell title="All runs">
    <main className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8"><div className="mx-auto max-w-6xl space-y-5">
      <Link className="block w-fit text-sm font-semibold text-link underline decoration-[1.5px] underline-offset-3" to="/scenarios">← Scenarios</Link>
      {error && <StatusMessage tone="destructive">{error}</StatusMessage>}
      {loading && jobs.length === 0 ? <div className="flex items-center gap-2 py-12 text-sm text-muted-foreground"><Spinner /> Loading runs…</div> : jobs.length === 0 ? (
        <Card><CardContent><Empty><EmptyHeader><EmptyTitle>No generation runs yet</EmptyTitle><EmptyDescription>Generate a dataset from a scenario to see its run here.</EmptyDescription></EmptyHeader><Link className={buttonVariants({})} to="/app">New scenario</Link></Empty></CardContent></Card>
      ) : <Card>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-2"><Input aria-label="Search runs" className="max-w-sm" onChange={(event) => setQuery(event.target.value)} placeholder="Search scenario, chat or run ID" value={query} /><select aria-label="Filter by status" className="h-10 border-[1.5px] bg-card px-3 text-sm" onChange={(event) => setStatusFilter(event.target.value)} value={statusFilter}><option value="all">All statuses</option><option value="queued">Queued</option><option value="generating">Generating</option><option value="validating">Validating</option><option value="evaluating">Evaluating</option><option value="complete">Complete</option><option value="failed">Failed</option></select></div>
          <Table><TableHeader><TableRow><TableHead>Scenario</TableHead><TableHead>Status</TableHead><TableHead className="hidden sm:table-cell">Progress</TableHead><TableHead className="hidden md:table-cell">Created</TableHead></TableRow></TableHeader>
            <TableBody>{filtered.map((job) => <TableRow key={job.jobId}>
              <TableCell className="min-w-0 whitespace-normal"><div className="flex items-start gap-3"><RunMark className="mt-0.5" job={job} /><div className="min-w-0"><Link className="font-semibold text-link underline decoration-[1.5px] underline-offset-3" to={`/runs/${job.jobId}`}>{job.scenario?.title ?? `Run ${job.jobId}`}</Link>{job.chat && <p className="mt-1 text-xs text-muted-foreground">From chat: <Link className="text-link underline underline-offset-3" to={`/app/${job.chat.id}`}>{job.chat.title}</Link>{job.chat.startedAt && ` · ${chatStarted(job.chat.startedAt)}`}</p>}{job.scenario?.title && <span className="mt-1 hidden font-mono text-[11px] text-muted-foreground sm:block">{job.jobId}</span>}</div></div></TableCell>
              <TableCell><JobStatusBadge job={job} /></TableCell>
              <TableCell className="hidden font-mono tabular-nums sm:table-cell">{job.progress}%</TableCell>
              <TableCell className="hidden text-muted-foreground md:table-cell">{job.createdAt ? new Date(job.createdAt).toLocaleString() : "—"}</TableCell>
            </TableRow>)}</TableBody>
          </Table>
          {filtered.length === 0 && <p className="py-6 text-center text-xs text-muted-foreground">No runs match those filters.</p>}
        </CardContent>
      </Card>}
    </div></main>
  </AppShell>;
}
