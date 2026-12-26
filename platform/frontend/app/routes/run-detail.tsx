import { RunQualitySummary } from "~/components/studio/run-quality-summary";
import { useCallback, useEffect, useState } from "react";
import { RetestButton } from "~/components/studio/chat-evaluations";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";

import type { Route } from "./+types/run-detail";
import { AppShell } from "~/components/studio/app-shell";
import { JobStatusBadge, RunMark } from "~/components/studio/status";
import { ExtensionSlot } from "~/lib/extensions";
import { RunSheet } from "~/components/studio/run-sheet";
import { DocumentViewer, documentTables } from "~/components/studio/document-viewer";
import { EvaluationReport } from "~/components/studio/evaluation-report";
import { ExportToDatabase } from "~/components/studio/export-to-database";
import { Alert, AlertDescription, AlertTitle } from "~/components/ui/alert";
import { Badge } from "~/components/ui/badge";
import { Button, buttonVariants } from "~/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "~/components/ui/card";
import { Progress, ProgressLabel, ProgressValue } from "~/components/ui/progress";
import { Spinner } from "~/components/ui/spinner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "~/components/ui/tabs";
import type { GenerationJob, ScenarioConfiguration } from "~/lib/studio-types";
import { statusHint } from "~/lib/http-errors";

export function meta({}: Route.MetaArgs) { return [{ title: "Generation run — Syda" }]; }


export default function RunDetail() {
  const { jobId } = useParams();
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const [job, setJob] = useState<GenerationJob>();
  const [error, setError] = useState<string>();
  const [actionError, setActionError] = useState<string>();
  const [savingScenario, setSavingScenario] = useState(false);
  const [cancelling, setCancelling] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const response = await fetch(`/api/jobs/${jobId}`);
      if (!response.ok) throw new Error(response.status === 404 ? "Run not found." : `Could not load run. ${statusHint(response.status)}`);
      setJob(await response.json());
      setError(undefined);
    } catch (fetchError) {
      setError(fetchError instanceof Error ? fetchError.message : "Could not load run.");
    }
  }, [jobId]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 3000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const complete = job?.status === "complete";
  const filesAvailable = complete && job.filesAvailable;
  const active = job && !["complete", "failed", "cancelled"].includes(job.status);
  const requestedTab = searchParams.get("tab");
  const documentCount = documentTables(job?.scenario?.schemas).reduce(
    // ponytail: mirrors the backend's 1000-documents-per-table cap.
    (total, table) => total + Math.min(1000, job?.stats?.tableRowCounts?.[table] ?? 0), 0,
  );
  const hasDocuments = Boolean(filesAvailable) && documentCount > 0;
  const activeTab = requestedTab === "data" || requestedTab === "evaluation" || (requestedTab === "documents" && hasDocuments) ? requestedTab : "overview";

  const cancelJob = async () => {
    if (!job?.jobId) return;
    setCancelling(true);
    setActionError(undefined);
    try {
      const response = await fetch(`/api/jobs/${job.jobId}/cancel`, { method: "POST" });
      if (!response.ok) {
        const body = await response.json().catch(() => undefined) as { detail?: string } | undefined;
        throw new Error(body?.detail || `Could not cancel generation. ${statusHint(response.status)}`);
      }
      await refresh();
    } catch (cancelErr) {
      setActionError(cancelErr instanceof Error ? cancelErr.message : "Could not cancel generation.");
    } finally { setCancelling(false); }
  };

  const saveScenario = async () => {
    if (!job?.scenario) return;
    setSavingScenario(true);
    setActionError(undefined);
    try {
      const response = await fetch(`/api/scenarios?jobId=${encodeURIComponent(job.jobId)}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(job.scenario) });
      if (!response.ok) throw new Error(`Could not save scenario. ${statusHint(response.status)}`);
      const saved = await response.json() as { id: string };
      navigate(`/scenarios/${saved.id}`);
    } catch (saveError) {
      setActionError(saveError instanceof Error ? saveError.message : "Could not save scenario.");
    } finally { setSavingScenario(false); }
  };

  return <AppShell title={job?.scenario?.title ?? (job ? `Run ${job.jobId}` : "Generation run")} headerActions={job && <div className="flex flex-wrap items-center justify-end gap-2">{active && <Button disabled={cancelling} onClick={() => void cancelJob()} size="sm" variant="destructive">{cancelling ? "Cancelling…" : "Cancel run"}</Button>}{job.scenarioId ? <Link className={buttonVariants({ size: "sm", variant: "outline" })} to={`/scenarios/${job.scenarioId}`}>Edit scenario</Link> : <Button disabled={savingScenario} onClick={() => void saveScenario()} size="sm" variant="outline">{savingScenario ? "Saving…" : "Save as scenario"}</Button>}{filesAvailable && <ExportToDatabase jobId={job.jobId} />}<ExtensionSlot filesAvailable={Boolean(filesAvailable)} jobId={job.jobId} name="run.actions" status={job.status} />{filesAvailable && <a className={buttonVariants({ size: "sm" })} href={job.downloadUrl ?? `/api/download/${job.jobId}`}>Download dataset</a>}{filesAvailable && <a className={buttonVariants({ size: "sm", variant: "outline" })} href={`/api/download/${job.jobId}?format=json`}>JSON</a>}</div>}>
    <main className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8"><div className="mx-auto max-w-6xl space-y-5">
      <Link className="w-fit text-sm font-semibold text-link underline decoration-[1.5px] underline-offset-3" to={job?.scenarioId ? `/scenarios/${job.scenarioId}?tab=runs` : "/history"}>{job?.scenarioId ? "← Runs of this scenario" : "← All runs"}</Link>
      {error && <Alert variant="destructive"><AlertTitle>Run unavailable</AlertTitle><AlertDescription>{error}</AlertDescription></Alert>}
      {actionError && <Alert variant="destructive"><AlertTitle>Action failed</AlertTitle><AlertDescription>{actionError}</AlertDescription></Alert>}
      {!job ? <div className="flex items-center gap-2 py-12 text-sm text-muted-foreground">{error ? "" : <><Spinner /> Loading run…</>}</div> : <>
        <div className="flex flex-wrap items-start justify-between gap-3"><div>{job.scenario?.description && <p className="text-sm text-muted-foreground">{job.scenario.description}</p>}<p className="mt-1 font-mono text-xs text-muted-foreground">Run {job.jobId} · {job.createdAt ? new Date(job.createdAt).toLocaleString() : "Date unavailable"}</p></div><div className="flex items-center gap-2"><RunMark job={job} /><JobStatusBadge job={job} /></div></div>
        {active && <Card><CardContent><Progress value={job.progress}><ProgressLabel>{job.currentStage}</ProgressLabel><ProgressValue>{(value) => value}</ProgressValue></Progress></CardContent></Card>}
        {job.status === "failed" && <Alert variant="destructive"><AlertTitle>Generation failed</AlertTitle><AlertDescription>{job.currentStage}</AlertDescription></Alert>}
        {job.status === "cancelled" && <Alert><AlertTitle>Generation cancelled</AlertTitle><AlertDescription>{job.currentStage || "This run was cancelled."}</AlertDescription></Alert>}
        {complete && !filesAvailable && <Alert><AlertTitle>Dataset files unavailable</AlertTitle><AlertDescription>The run record and evaluation remain available, but its generated files were not retained by the earlier container setup.</AlertDescription></Alert>}
        <Tabs value={activeTab} onValueChange={(value) => setSearchParams(value === "overview" ? {} : { tab: String(value) }, { preventScrollReset: true })}>
          <TabsList variant="line" className="max-w-full justify-start overflow-x-auto"><TabsTrigger value="overview">Overview</TabsTrigger><TabsTrigger disabled={!filesAvailable} value="data">Generated data</TabsTrigger>{hasDocuments && <TabsTrigger value="documents">Documents<Badge variant="outline">{documentCount.toLocaleString()}</Badge></TabsTrigger>}<TabsTrigger disabled={!job.stats} value="evaluation">Evaluation</TabsTrigger></TabsList>
          <TabsContent className="space-y-4 pt-3" value="overview">{hasDocuments && <DocumentViewer compact jobId={job.jobId} schemas={job.scenario?.schemas} />}<div className="grid gap-4 lg:grid-cols-2">
            <Card><CardHeader><CardTitle>Run summary</CardTitle></CardHeader><CardContent><dl className="grid gap-3 text-xs sm:grid-cols-2"><div><dt className="text-muted-foreground">Requested instances</dt><dd className="mt-1 font-medium tabular-nums">{job.scenario?.recordCount?.toLocaleString() ?? "—"}</dd></div><div><dt className="text-muted-foreground">Records generated</dt><dd className="mt-1 font-medium tabular-nums">{job.stats?.recordsGenerated?.toLocaleString() ?? "—"}</dd></div><div><dt className="text-muted-foreground">Tables</dt><dd className="mt-1 font-medium tabular-nums">{Object.keys(job.scenario?.schemas ?? {}).length}</dd></div><div><dt className="text-muted-foreground">Duration</dt><dd className="mt-1 font-medium tabular-nums">{job.stats ? `${job.stats.durationSeconds}s` : "—"}</dd></div></dl></CardContent></Card>
            <Card><CardHeader><CardTitle>Workflow</CardTitle></CardHeader><CardContent><div className="flex flex-wrap gap-2">{job.scenario?.workflow?.map((step, index) => <Badge key={`${step}-${index}`} variant="outline">{index + 1}. {step}</Badge>)}</div>{job.scenario?.paths?.length ? <p className="mt-4 text-xs text-muted-foreground">{job.scenario.paths.length} scenario {job.scenario.paths.length === 1 ? "path" : "paths"} configured</p> : null}</CardContent></Card>
            <Card className="lg:col-span-2"><CardHeader><CardTitle>Rules</CardTitle></CardHeader><CardContent><ul className="list-disc space-y-1 pl-5 text-xs text-muted-foreground">{job.scenario?.rules?.map((rule, index) => <li key={index}>{rule}</li>)}</ul></CardContent></Card>
          </div></TabsContent>
          <TabsContent className="pt-3" value="data">{filesAvailable && <RunSheet job={job} />}</TabsContent>
          <TabsContent className="pt-3" value="documents">{hasDocuments && <DocumentViewer jobId={job.jobId} schemas={job.scenario?.schemas} />}</TabsContent>
          <TabsContent className="space-y-4 pt-3" value="evaluation">{job.scenario && <RunQualitySummary presentation="run-detail" stats={job.stats} scenario={job.scenario} />}{filesAvailable && job.scenarioId && <RetestButton getScenario={() => savedScenario(job.scenarioId as string)} jobId={job.jobId} onDone={setJob} retestedAt={job.stats?.retestedAt} />}<EvaluationReport jobId={job.jobId} stats={job.stats} /></TabsContent>
        </Tabs>
      </>}
    </div></main>
  </AppShell>;
}

/** The saved scenario's current version, whose tests a re-test runs. */
async function savedScenario(scenarioId: string): Promise<ScenarioConfiguration> {
  const response = await fetch(`/api/scenarios/${encodeURIComponent(scenarioId)}`);
  if (!response.ok) throw new Error(`Could not load the scenario. ${statusHint(response.status)}`);
  return (await response.json() as { configuration: ScenarioConfiguration }).configuration;
}
