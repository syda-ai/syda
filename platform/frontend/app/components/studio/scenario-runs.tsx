import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router";

import { JobStatusBadge, RunMark, StatusMessage } from "~/components/studio/status";
import { buttonVariants } from "~/components/ui/button";
import { Card, CardContent } from "~/components/ui/card";
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "~/components/ui/empty";
import { Spinner } from "~/components/ui/spinner";
import { instanceNoun } from "~/lib/scenario-words";
import type { GenerationJob } from "~/lib/studio-types";
import { statusHint } from "~/lib/http-errors";

const LIMIT = 100;

/** Every run of one saved scenario, newest first. Each keeps the version of the scenario it was made with. */
export function ScenarioRuns({ scenarioId }: { scenarioId: string }) {
  const [jobs, setJobs] = useState<GenerationJob[]>();
  const [error, setError] = useState<string>();

  const refresh = useCallback(async () => {
    try {
      const response = await fetch(`/api/jobs?limit=${LIMIT}&scenarioId=${encodeURIComponent(scenarioId)}`);
      if (!response.ok) throw new Error(`Could not load this scenario's runs. ${statusHint(response.status)}`);
      setJobs(await response.json());
      setError(undefined);
    } catch (fetchError) {
      setError(fetchError instanceof Error ? fetchError.message : "This scenario's runs are unavailable.");
    }
  }, [scenarioId]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  if (error && !jobs) return <StatusMessage tone="destructive">{error}</StatusMessage>;
  if (!jobs) return <div className="flex items-center gap-2 py-12 text-sm text-muted-foreground"><Spinner /> Loading runs…</div>;
  if (!jobs.length) return <Card><CardContent><Empty><EmptyHeader><EmptyTitle>Not run yet</EmptyTitle><EmptyDescription>Generate a dataset and it appears here, with its data and test results.</EmptyDescription></EmptyHeader></Empty></CardContent></Card>;
  return <div className="space-y-3">
    {error && <StatusMessage tone="destructive">{error}</StatusMessage>}
    <p className="text-xs text-muted-foreground">Each run keeps the version of the scenario it was made with.{jobs.length === LIMIT ? ` Showing the newest ${LIMIT}.` : ""}</p>
    <ul aria-label="Runs" className="divide-y rounded-2xl border bg-card">
      {jobs.map((job) => <li className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3" key={job.jobId}>
        <RunMark job={job} />
        <div className="min-w-0 flex-1 basis-48">
          <Link className="font-semibold text-link underline decoration-[1.5px] underline-offset-3" to={`/runs/${job.jobId}`}>{job.createdAt ? new Date(job.createdAt).toLocaleString() : `Run ${job.jobId}`}</Link>
          {job.scenario && <p className="mt-0.5 text-xs text-muted-foreground tabular-nums">{job.scenario.recordCount.toLocaleString()} {instanceNoun(job.scenario).many}{job.stats?.recordsGenerated ? ` · ${job.stats.recordsGenerated.toLocaleString()} rows` : ""}</p>}
        </div>
        <JobStatusBadge job={job} />
        {job.filesAvailable && <a className={buttonVariants({ size: "sm", variant: "outline" })} href={job.downloadUrl ?? `/api/download/${job.jobId}`}>Download</a>}
      </li>)}
    </ul>
  </div>;
}
