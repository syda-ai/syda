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
import type { GenerationJob } from "~/lib/studio-types";
import { StatusMessage } from "~/components/studio/status";

export function meta({}: Route.MetaArgs) { return [{ title: "Generation history — Syda" }]; }


export default function GenerationHistory() {
  const [jobs, setJobs] = useState<GenerationJob[]>([]);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string>();

  const refresh = useCallback(async () => {
    try {
      const response = await fetch("/api/jobs?limit=100");
      if (!response.ok) throw new Error(`Could not load history (${response.status}).`);
      setJobs(await response.json());
      setError(undefined);
    } catch (fetchError) {
      setError(fetchError instanceof Error ? fetchError.message : "Generation history is unavailable.");
    } finally { setLoading(false); }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const filtered = jobs.filter((job) => `${job.scenario?.title ?? ""} ${job.chat?.title ?? ""} ${job.jobId}`.toLowerCase().includes(query.toLowerCase()) && (statusFilter === "all" || job.status === statusFilter));
  // Runs grouped by the chat they came from (newest chat first); runs started outside a chat come last.
  const groups: { chat?: GenerationJob["chat"]; jobs: GenerationJob[] }[] = [];
  for (const job of filtered) {
    const group = groups.find((item) => (item.chat?.id ?? null) === (job.chat?.id ?? null));
    if (group) group.jobs.push(job);
    else groups.push({ chat: job.chat ?? undefined, jobs: [job] });
  }
  groups.sort((a, b) => Number(!a.chat) - Number(!b.chat));

  return <AppShell title="Generation history">
    <main className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8"><div className="mx-auto max-w-6xl space-y-5">
      {error && <StatusMessage tone="destructive">{error}</StatusMessage>}
      {loading && jobs.length === 0 ? <div className="flex items-center gap-2 py-12 text-sm text-muted-foreground"><Spinner /> Loading runs…</div> : jobs.length === 0 ? (
        <Card><CardContent><Empty><EmptyHeader><EmptyTitle>No generation runs yet</EmptyTitle><EmptyDescription>Generate a dataset from a scenario to see its run here.</EmptyDescription></EmptyHeader><Link className={buttonVariants({})} to="/app">New scenario</Link></Empty></CardContent></Card>
      ) : <Card>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-2"><Input aria-label="Search runs" className="max-w-sm" onChange={(event) => setQuery(event.target.value)} placeholder="Search scenario, chat or run ID" value={query} /><select aria-label="Filter by status" className="h-10 border-[1.5px] bg-card px-3 text-sm" onChange={(event) => setStatusFilter(event.target.value)} value={statusFilter}><option value="all">All statuses</option><option value="queued">Queued</option><option value="generating">Generating</option><option value="validating">Validating</option><option value="evaluating">Evaluating</option><option value="complete">Complete</option><option value="failed">Failed</option></select></div>
          <Table><TableHeader><TableRow><TableHead>Scenario</TableHead><TableHead>Status</TableHead><TableHead className="hidden sm:table-cell">Progress</TableHead><TableHead className="hidden md:table-cell">Created</TableHead></TableRow></TableHeader>
            <TableBody>{groups.flatMap((group) => [
              <TableRow className="bg-muted/40 hover:bg-muted/40" key={`chat-${group.chat?.id ?? "none"}`}>
                <TableCell className="whitespace-normal py-2 text-xs font-semibold" colSpan={4}>
                  {group.chat
                    ? <>Chat: <Link className="text-link underline decoration-[1.5px] underline-offset-3" to={`/app/${group.chat.id}`}>{group.chat.title}</Link><span className="font-normal text-muted-foreground"> · {group.jobs.length} {group.jobs.length === 1 ? "run" : "runs"}</span></>
                    : <span className="text-muted-foreground">Not started from a chat · {group.jobs.length} {group.jobs.length === 1 ? "run" : "runs"}</span>}
                </TableCell>
              </TableRow>,
              ...group.jobs.map((job) => <TableRow key={job.jobId}>
              <TableCell className="min-w-0 whitespace-normal"><div className="flex items-start gap-3"><RunMark className="mt-0.5" job={job} /><div className="min-w-0"><Link className="font-semibold text-link underline decoration-[1.5px] underline-offset-3" to={`/runs/${job.jobId}`}>{job.scenario?.title ?? `Run ${job.jobId}`}</Link>{job.scenario?.title && <span className="mt-1 hidden font-mono text-[11px] text-muted-foreground sm:block">{job.jobId}</span>}</div></div></TableCell>
              <TableCell><JobStatusBadge job={job} /></TableCell>
              <TableCell className="hidden font-mono tabular-nums sm:table-cell">{job.progress}%</TableCell>
              <TableCell className="hidden text-muted-foreground md:table-cell">{job.createdAt ? new Date(job.createdAt).toLocaleString() : "—"}</TableCell>
            </TableRow>),
            ])}</TableBody>
          </Table>
          {filtered.length === 0 && <p className="py-6 text-center text-xs text-muted-foreground">No runs match those filters.</p>}
        </CardContent>
      </Card>}
    </div></main>
  </AppShell>;
}
