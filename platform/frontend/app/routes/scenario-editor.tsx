import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router";

import type { Route } from "./+types/scenario-editor";
import { AppShell } from "~/components/studio/app-shell";
import { ScenarioConfigurator } from "~/components/studio/scenario-configurator";
import { RowsPerTable, useScenarioPreview } from "~/components/studio/scenario-preview";
import { ScenarioRuns } from "~/components/studio/scenario-runs";
import { Alert, AlertDescription, AlertTitle } from "~/components/ui/alert";
import { Button } from "~/components/ui/button";
import { Card, CardContent } from "~/components/ui/card";
import { Spinner } from "~/components/ui/spinner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "~/components/ui/tabs";
import { instanceNoun } from "~/lib/scenario-words";
import type { CostEstimate, ReferenceAttachment, SavedScenario, ScenarioConfiguration, ScenarioProblem } from "~/lib/studio-types";
import { cn } from "cn";
import { statusHint } from "~/lib/http-errors";

export function meta({}: Route.MetaArgs) {
  return [{ title: "Scenario editor — Syda" }];
}

const sections = [
  { value: "overview", label: "Overview" },
  { value: "schema", label: "Schema" },
  { value: "workflow", label: "Workflow" },
  { value: "rules", label: "Rules" },
  { value: "evaluations", label: "Evaluations" },
] as const;

type Section = (typeof sections)[number]["value"];

const sectionLabel = (tab: Section) => sections.find((section) => section.value === tab)?.label ?? tab;

/** A small dot: red for something that stops a run, amber for something worth a look. */
function ProblemDot({ severity }: { severity: ScenarioProblem["severity"] }) {
  return <span aria-hidden className={cn("inline-block size-2 shrink-0 rounded-full", severity === "error" ? "bg-destructive" : "bg-warning-fill")} />;
}

export default function ScenarioEditor() {
  const { scenarioId } = useParams();
  const navigate = useNavigate();
  const location = useLocation();
  const referenceAttachment = (location.state as { referenceAttachment?: ReferenceAttachment } | null)?.referenceAttachment;
  const search = new URLSearchParams(location.search);
  const requestedReturnTo = search.get("returnTo");
  const returnTo = requestedReturnTo?.startsWith("/app") ? requestedReturnTo : undefined;
  const returnMessageId = search.get("messageId") ?? undefined;
  // Which of the chat's scenarios this is; a chat can hold several.
  const returnDraftId = search.get("draftId") ?? undefined;
  const [draft, setDraft] = useState<ScenarioConfiguration>();
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [estimate, setEstimate] = useState<CostEstimate>();
  const [problems, setProblems] = useState<ScenarioProblem[]>();
  const [tab, setTab] = useState<Section | "runs">(search.get("tab") === "runs" ? "runs" : "overview");
  const [error, setError] = useState<string>();

  useEffect(() => {
    const controller = new AbortController();
    fetch(`/api/scenarios/${scenarioId}`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error(response.status === 404 ? "Scenario not found." : `Could not load scenario. ${statusHint(response.status)}`);
        return response.json() as Promise<SavedScenario>;
      })
      .then((record) => { setDraft(record.configuration); setDirty(false); })
      .catch((fetchError) => { if (!controller.signal.aborted) setError(fetchError instanceof Error ? fetchError.message : "Could not load scenario."); });
    return () => controller.abort();
  }, [scenarioId]);

  useEffect(() => {
    if (!draft) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      fetch("/api/estimate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scenario: draft }), signal: controller.signal })
        .then((response) => response.ok ? response.json() : undefined)
        .then((value) => { if (!controller.signal.aborted) setEstimate(value); })
        .catch(() => { if (!controller.signal.aborted) setEstimate(undefined); });
      // Check the scenario as it is edited, so problems show on their tabs before a run.
      fetch("/api/validate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scenario: draft }), signal: controller.signal })
        .then((response) => response.ok ? response.json() as Promise<{ problems?: ScenarioProblem[] }> : undefined)
        .then((value) => { if (!controller.signal.aborted) setProblems(value?.problems); })
        .catch(() => { if (!controller.signal.aborted) setProblems(undefined); });
    }, 300);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [draft]);

  const preview = useScenarioPreview(draft, scenarioId);

  const updateDraft = (next: ScenarioConfiguration) => { setDraft(next); setDirty(true); setError(undefined); };

  const save = async () => {
    if (!draft || !scenarioId) return;
    setSaving(true);
    setError(undefined);
    try {
      const response = await fetch(`/api/scenarios/${scenarioId}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(draft) });
      if (!response.ok) throw new Error(`Could not save scenario. ${statusHint(response.status)}`);
      setDirty(false);
      window.dispatchEvent(new Event("syda:scenarios-changed"));
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not save scenario.");
      throw saveError;
    } finally {
      setSaving(false);
    }
  };

  const generate = async () => {
    if (!draft) return;
    setGenerating(true);
    setError(undefined);
    try {
      const validationResponse = await fetch("/api/validate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scenario: draft }) });
      if (!validationResponse.ok) throw new Error(`Could not validate scenario (${validationResponse.status}).`);
      const validation = await validationResponse.json() as { valid: boolean; schema_errors?: string[]; problems?: ScenarioProblem[] };
      if (!validation.valid) {
        const errors = validation.problems?.filter((problem) => problem.severity === "error") ?? [];
        if (errors[0]) setTab(errors[0].tab);
        // The same plain words as the side panel, not the engine's message.
        throw new Error(errors.map((problem) => problem.message).join(" ") || validation.schema_errors?.join(" ") || "Fix the scenario configuration before generating.");
      }
      if (dirty) await save();
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario: draft, scenarioId, referenceData: referenceAttachment?.data }),
      });
      if (!response.ok) {
        const body = await response.json().catch(() => undefined) as { detail?: string } | undefined;
        throw new Error(body?.detail ?? `Could not start generation. ${statusHint(response.status)}`);
      }
      const job = await response.json() as { jobId: string };
      if (returnTo && returnMessageId && scenarioId) {
        navigate(returnTo, {
          state: {
            editedScenario: draft,
            referenceAttachment,
            messageId: returnMessageId,
            draftId: returnDraftId,
            generatedRun: {
              messageId: returnMessageId,
              jobId: job.jobId,
              scenarioId,
              scenario: draft,
              draftId: returnDraftId,
            },
          },
        });
      } else {
        navigate(`/runs/${job.jobId}`);
      }
    } catch (generationError) {
      setError(generationError instanceof Error ? generationError.message : "Could not start generation.");
    } finally {
      setGenerating(false);
    }
  };

  const returnToChat = async () => {
    if (!returnTo) return;
    try {
      if (dirty) await save();
      navigate(returnTo, {
        state: draft && returnMessageId ? { editedScenario: draft, messageId: returnMessageId, draftId: returnDraftId, scenarioId, referenceAttachment } : null,
      });
    } catch {
      // Keep the editor open so the user can correct or retry a failed save.
    }
  };

  return <AppShell title={draft?.title ?? "Scenario editor"} headerActions={draft && <Button disabled={!dirty || saving} onClick={() => void save().catch(() => {})} size="sm" variant="outline">{saving ? <Spinner data-icon="inline-start" /> : null}{dirty ? "Save changes" : "Saved"}</Button>}>
    <main className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8">
      <div className="mx-auto max-w-7xl space-y-5">
        {returnTo ? (
          <Button disabled={saving || generating} onClick={() => void returnToChat()} size="sm" type="button" variant="secondary">
            {dirty ? "Save and return to chat" : "Return to chat"}
          </Button>
        ) : (
          <Link className="w-fit text-sm font-semibold text-link underline decoration-[1.5px] underline-offset-3" to="/scenarios">← All scenarios</Link>
        )}
        {error && <Alert variant="destructive"><AlertTitle>Scenario needs attention</AlertTitle><AlertDescription>{error}</AlertDescription></Alert>}
        {!draft ? <div className="flex items-center gap-2 py-12 text-sm text-muted-foreground">{error ? "" : <><Spinner /> Loading scenario…</>}</div> : <>
          <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_280px]">
            <Tabs className="min-w-0 scroll-mt-4" id="editor-tabs" onValueChange={(value) => setTab(value as Section | "runs")} value={tab}>
              <TabsList className="h-auto! max-w-full flex-wrap justify-start gap-y-2" variant="line">{sections.map((section) => {
                const found = problems?.filter((problem) => problem.tab === section.value) ?? [];
                const worst = found.some((problem) => problem.severity === "error") ? "error" : found.length ? "warning" : undefined;
                return <TabsTrigger key={section.value} value={section.value}>{section.label}{worst && <><ProblemDot severity={worst} /><span className="sr-only">{worst === "error" ? " (needs fixing)" : " (worth a look)"}</span></>}</TabsTrigger>;
              })}<TabsTrigger value="runs">Runs</TabsTrigger></TabsList>
              {sections.map((section) => <TabsContent className="pt-3" key={section.value} value={section.value}><ScenarioConfigurator onChange={updateDraft} scenario={draft} scenarioId={scenarioId} section={section.value} /></TabsContent>)}
              <TabsContent className="pt-3" value="runs">{scenarioId && <ScenarioRuns scenarioId={scenarioId} />}</TabsContent>
            </Tabs>
            <Card className="xl:sticky xl:top-0">
              <CardContent className="space-y-4">
                <dl className="space-y-2 text-xs">
                  <div className="flex justify-between gap-3"><dt className="text-muted-foreground first-letter:uppercase">{instanceNoun(draft).many}</dt><dd className="font-medium tabular-nums">{draft.recordCount.toLocaleString()}</dd></div>
                  <div className="flex justify-between gap-3"><dt className="text-muted-foreground">Workflow steps</dt><dd className="font-medium tabular-nums">{draft.workflow.length}</dd></div>
                  <div className="flex justify-between gap-3"><dt className="text-muted-foreground">Estimated cost</dt><dd className="font-medium tabular-nums">{estimate?.estimatedCostUsd == null ? "Unavailable" : `$${estimate.estimatedCostUsd.toFixed(4)}`}</dd></div>
                  {estimate && <div className="flex justify-between gap-3"><dt className="text-muted-foreground">Model</dt><dd className="min-w-0 truncate font-medium" title={`${estimate.provider} · about ${(estimate.estimatedInputTokens + estimate.estimatedOutputTokens).toLocaleString()} tokens`}>{estimate.model}</dd></div>}
                </dl>
                <RowsPerTable counts={estimate?.tableRowCounts} scenario={draft} />
                {estimate?.note && <p className="text-xs text-muted-foreground">{estimate.note}</p>}
                {problems && (problems.length ? <div className="space-y-1">
                  <p className="text-xs font-medium">{problems.some((problem) => problem.severity === "error") ? "Fix before generating" : "Worth a look"}</p>
                  <ul className="space-y-0.5">{problems.map((problem, index) => <li key={index}>
                    <button className="flex w-full items-start gap-2 rounded-md px-1 py-1 text-left text-xs hover:bg-muted" onClick={() => { setTab(problem.tab); document.getElementById("editor-tabs")?.scrollIntoView({ behavior: "smooth", block: "start" }); }} type="button">
                      <span className="mt-1"><ProblemDot severity={problem.severity} /></span>
                      <span><span className="font-medium">{sectionLabel(problem.tab)}:</span> {problem.message}</span>
                    </button>
                  </li>)}</ul>
                </div> : <p className="text-xs text-muted-foreground">No problems found.</p>)}
                <div className="hidden space-y-2 xl:block">
                  <Button className="w-full" disabled={generating || saving} onClick={() => void generate()}>{generating ? <Spinner data-icon="inline-start" /> : null}{generating ? "Starting run…" : "Generate dataset"}</Button>
                  <Button className="w-full" disabled={generating} onClick={preview.start} variant="outline">{preview.running ? <Spinner data-icon="inline-start" /> : null}{preview.label}</Button>
                </div>
              </CardContent>
            </Card>
          </div>
        </>}
      </div>
      {draft && <div className="sticky -bottom-6 z-10 -mx-5 -mb-6 mt-6 flex gap-2 border-t bg-background/95 px-5 py-3 backdrop-blur sm:-mx-8 sm:px-8 xl:hidden">
        <Button className="min-w-0 flex-1" disabled={generating} onClick={preview.start} variant="outline">{preview.running ? <Spinner data-icon="inline-start" /> : null}<span className="truncate">{preview.label}</span></Button>
        <Button className="min-w-0 flex-1" disabled={generating || saving} onClick={() => void generate()}>{generating ? <Spinner data-icon="inline-start" /> : null}<span className="truncate">{generating ? "Starting run…" : "Generate"}</span></Button>
      </div>}
      {preview.dialog}
    </main>
  </AppShell>;
}
