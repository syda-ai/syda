import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router";

import { DataPreview } from "~/components/studio/data-preview";
import { StatusMessage } from "~/components/studio/status";
import { Button, buttonVariants } from "~/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "~/components/ui/dialog";
import { Progress } from "~/components/ui/progress";
import { instanceNoun } from "~/lib/scenario-words";
import type { GenerationJob, ScenarioConfiguration } from "~/lib/studio-types";
import { statusHint } from "~/lib/http-errors";

/** Instances in a preview run; the server uses the same number. */
export const PREVIEW_INSTANCES = 5;

const FINISHED = ["complete", "failed", "cancelled"];

/** Expected rows per table, in workflow order, from the estimate's tableRowCounts. */
export function RowsPerTable({ scenario, counts }: { scenario: ScenarioConfiguration; counts?: Record<string, number> }) {
  if (!counts || !Object.keys(counts).length) return null;
  const order = [...scenario.workflow, ...Object.keys(counts).filter((table) => !scenario.workflow.includes(table))];
  const tables = order.filter((table) => table in counts);
  return <section aria-label="Rows per table" className="space-y-1.5">
    <h3 className="text-xs font-medium">You'll get</h3>
    <dl className="space-y-1 text-xs">
      {tables.map((table) => <div className="flex justify-between gap-3" key={table}>
        <dt className="min-w-0 truncate text-muted-foreground" title={table}>{table}{scenario.sharedTables && table in scenario.sharedTables && <span className="ml-1 text-[11px]">(shared)</span>}</dt>
        <dd className="font-medium tabular-nums">{counts[table].toLocaleString()} rows</dd>
      </div>)}
    </dl>
  </section>;
}

/**
 * A small real sample made with the current settings, shown in a dialog.
 * Preview runs stay out of the scenario's runs and chats.
 */
export function useScenarioPreview(scenario: ScenarioConfiguration | undefined, scenarioId?: string): {
  start: () => void;
  running: boolean;
  label: string;
  dialog: ReactNode;
} {
  const [open, setOpen] = useState(false);
  const [jobId, setJobId] = useState<string>();
  const [job, setJob] = useState<GenerationJob>();
  const [error, setError] = useState<string>();
  const [starting, setStarting] = useState(false);
  const noun = scenario ? instanceNoun(scenario) : { one: "instance", many: "instances" };
  const size = Math.min(PREVIEW_INSTANCES, scenario?.recordCount ?? PREVIEW_INSTANCES);
  const running = starting || Boolean(jobId && !FINISHED.includes(job?.status ?? ""));

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (!response.ok) throw new Error(`Could not load the preview. ${statusHint(response.status)}`);
        const next = await response.json() as GenerationJob;
        if (cancelled) return;
        setJob(next);
        if (!FINISHED.includes(next.status)) timer = window.setTimeout(() => void poll(), 2000);
      } catch (pollError) {
        if (!cancelled) setError(pollError instanceof Error ? pollError.message : "Could not load the preview.");
      }
    };
    void poll();
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [jobId]);

  const start = () => {
    setOpen(true);
    if (!scenario || running) return;
    setStarting(true);
    setError(undefined);
    setJob(undefined);
    setJobId(undefined);
    fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario, scenarioId, preview: true }),
    }).then(async (response) => {
      const body = await response.json().catch(() => undefined) as { jobId?: string; detail?: unknown } | undefined;
      if (!response.ok || !body?.jobId) throw new Error(typeof body?.detail === "string" ? body.detail : `Could not start the preview. ${statusHint(response.status)}`);
      setJobId(body.jobId);
    }).catch((startError) => {
      setError(startError instanceof Error ? startError.message : "Could not start the preview.");
    }).finally(() => setStarting(false));
  };

  const what = `${size.toLocaleString()} ${size === 1 ? noun.one : noun.many}`;
  const complete = job?.status === "complete";
  const failed = job && ["failed", "cancelled"].includes(job.status);
  // Judge by failed tests, not evaluationResult: "partial" also covers tests that didn't apply.
  const failedTests = (job?.stats?.evaluationMetrics ?? []).filter((metric) => metric.status === "fail");

  const dialog = <Dialog onOpenChange={setOpen} open={open}>
    <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-4xl">
      <DialogHeader>
        <DialogTitle>Preview: {what}</DialogTitle>
        <DialogDescription>A small sample made with your current settings, including unsaved changes. It isn't added to this scenario's runs.</DialogDescription>
      </DialogHeader>
      {error ? <StatusMessage tone="destructive">{error}</StatusMessage>
        : failed ? <StatusMessage tone="destructive">The preview didn't finish: {job.currentStage}</StatusMessage>
        : complete ? <div className="min-w-0 space-y-3">
          {job?.stats && <p className="text-xs text-muted-foreground">{failedTests.length
            ? `Failed on this sample: ${failedTests.map((metric) => metric.label).join(", ")}. Open it to see why.`
            : "No test failed on this sample."}</p>}
          <DataPreview compact complete jobId={jobId} showDownloads={false} />
        </div>
        : <div className="space-y-2" role="status">
          <Progress value={job?.progress ?? 0} />
          <p className="text-xs text-muted-foreground">{job?.currentStage ?? "Starting…"}</p>
        </div>}
      <DialogFooter className="gap-2">
        {complete && jobId && <Link className={buttonVariants({ variant: "outline" })} to={`/runs/${jobId}`}>Open the sample</Link>}
        {(complete || failed || error) && <Button onClick={start} variant="secondary">Preview again</Button>}
      </DialogFooter>
    </DialogContent>
  </Dialog>;

  return { start, running, label: running ? "Making preview…" : `Preview ${what}`, dialog };
}
