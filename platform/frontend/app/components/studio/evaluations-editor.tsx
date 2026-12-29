import { useEffect, useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { Add01Icon, Delete02Icon, PencilEdit02Icon } from "@hugeicons/core-free-icons";

import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "~/components/ui/card";
import { Input } from "~/components/ui/input";
import { Textarea } from "~/components/ui/textarea";
import { InWords, StepByStep, type BuiltCheck, type TryRun } from "~/components/studio/check-builder";
import { addCheck, suggestChecks } from "~/lib/evaluations";
import { ExtensionSlot } from "~/lib/extensions";
import {
  builtInsFor,
  hasDocuments,
  checkKey,
  checkMeaning,
  checkFormula,
  evaluationMode,
  evaluationScope,
  evaluationSetting,
  replaceCheck,
  withEvaluation,
  type EvaluationMode,
  type ScenarioCheck,
} from "~/lib/evaluations";
import type { ScenarioConfiguration } from "~/lib/studio-types";
import { statusHint } from "~/lib/http-errors";

function Toggle({ checked, disabled, label, onChange }: { checked: boolean; disabled?: boolean; label: string; onChange: (next: boolean) => void }) {
  return <label className="flex cursor-pointer items-center gap-2 text-xs font-medium has-disabled:cursor-default has-disabled:opacity-60">
    <input checked={checked} className="size-4 accent-[var(--link)]" disabled={disabled} onChange={(event) => onChange(event.target.checked)} type="checkbox" />
    {label}
  </label>;
}

/** Checks as JSON, for anything the form doesn't cover. */
function ChecksJson({ scenario, onChange }: { scenario: ScenarioConfiguration; onChange: (scenario: ScenarioConfiguration) => void }) {
  const [text, setText] = useState(JSON.stringify(scenario.checks ?? [], null, 2));
  const [error, setError] = useState<string>();
  useEffect(() => { setText(JSON.stringify(scenario.checks ?? [], null, 2)); setError(undefined); }, [scenario.checks]);
  const apply = () => {
    try {
      const parsed: unknown = JSON.parse(text);
      if (!Array.isArray(parsed)) throw new Error("Checks must be a JSON array.");
      onChange({ ...scenario, checks: parsed as NonNullable<ScenarioConfiguration["checks"]> });
      setError(undefined);
    } catch (parseError) {
      setError(parseError instanceof Error ? parseError.message : "Invalid JSON.");
    }
  };
  return <div className="text-xs">
    <Textarea aria-label="Executable checks JSON" className="mt-2 min-h-36 font-mono text-xs" onBlur={apply} onChange={(event) => setText(event.target.value)} value={text} />
    {error && <p className="mt-1 text-destructive">{error}</p>}
  </div>;
}

const MODES: { mode: EvaluationMode; label: string }[] = [
  { mode: "off", label: "Off" }, { mode: "report", label: "Report" }, { mode: "must_pass", label: "Must pass" },
];

/** Off / Report / Must pass for one built-in evaluation. */
function ModeSwitch({ scenario, evaluationKey, label, onChange }: { scenario: ScenarioConfiguration; evaluationKey: string; label: string; onChange: (scenario: ScenarioConfiguration) => void }) {
  const current = evaluationMode(scenario, evaluationKey);
  return <div aria-label={label} className="grid grid-cols-3 gap-1 rounded-xl bg-muted p-1" role="radiogroup">
    {MODES.map(({ mode, label: text }) => <button
      aria-checked={current === mode}
      className={`min-h-9 rounded-lg px-2 text-xs ${current === mode ? (mode === "must_pass" ? "bg-primary font-semibold text-primary-foreground" : "bg-background font-semibold") : "text-muted-foreground"}`}
      key={mode}
      onClick={() => onChange(withEvaluation(scenario, evaluationKey, { enabled: mode !== "off", ...(mode === "off" ? {} : { mustPass: mode === "must_pass" }) }))}
      role="radio"
      type="button"
    >{text}</button>)}
  </div>;
}

/** The latest finished run of this saved scenario, to try checks on. */
function useLastRun(scenarioId?: string): string | undefined {
  const [jobId, setJobId] = useState<string>();
  useEffect(() => {
    if (!scenarioId) return;
    let cancelled = false;
    fetch("/api/jobs?limit=50").then((response) => response.ok ? response.json() : []).then((jobs: { jobId: string; scenarioId?: string | null; status: string; filesAvailable?: boolean }[]) => {
      if (!cancelled) setJobId(jobs.find((job) => job.scenarioId === scenarioId && job.status === "complete" && job.filesAvailable)?.jobId);
    }).catch(() => undefined);
    return () => { cancelled = true; };
  }, [scenarioId]);
  return jobId;
}

export function EvaluationsEditor({ scenario, onChange, scenarioId }: { scenario: ScenarioConfiguration; onChange: (scenario: ScenarioConfiguration) => void; scenarioId?: string }) {
  const [adding, setAdding] = useState<"words" | "steps">();
  const [editing, setEditing] = useState<number>();
  const checks = (scenario.checks ?? []) as ScenarioCheck[];
  const rulesOn = evaluationSetting(scenario, "declared_rules").enabled;
  const conflicts = useConflicts(scenario);
  const lastRun = useLastRun(scenarioId);
  const suggestions = suggestChecks(scenario);
  const tryRun: TryRun | undefined = lastRun ? async (tried) => {
    const response = await fetch(`/api/jobs/${encodeURIComponent(lastRun)}/try-checks`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ checks: tried }),
    });
    const body = await response.json().catch(() => undefined) as { checks?: { name: string; tested: number; failing: number; examples: string[] }[]; detail?: string } | undefined;
    if (!response.ok) throw new Error(typeof body?.detail === "string" ? body.detail : `Could not try it. ${statusHint(response.status)}`);
    return body?.checks ?? [];
  } : undefined;
  const save = (index: number | null) => (built: BuiltCheck, mustPass: boolean) => {
    const base = index === null ? scenario : replaceCheck(scenario, index, null);
    onChange(addCheck(base, built.check, built.meaning, mustPass || (index !== null && evaluationSetting(scenario, checkKey(checks[index].name)).mustPass)));
    setAdding(undefined); setEditing(undefined);
  };

  return <div className="flex flex-col gap-4">
    <div className="flex gap-3 rounded-xl bg-selected p-4 text-sm">
      <div className="flex flex-col gap-1">
        <p className="font-semibold">After each run, Syda tests the data</p>
        <p><b>Report</b>: the result is shown and you keep the files. <b>Must pass</b>: if it fails, the run is marked Failed (the files are still kept). <b>Off</b>: not tested.</p>
      </div>
    </div>

    <Card>
      <CardHeader>
        <CardTitle>Your checks</CardTitle>
        <CardDescription>Rules this data must follow, in plain words.{rulesOn ? "" : " Your checks are switched off below, so these won't run."}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {conflicts.length > 0 && (
          <div className="rounded-xl border border-warning/40 bg-warning/5 p-3 text-sm" role="status">
            <p className="font-medium text-warning">{conflicts.length === 1 ? "These checks can't all pass" : `${conflicts.length} conflicts: these checks can't all pass`}</p>
            <ul className="mt-1 flex list-disc flex-col gap-1 pl-4 text-xs">
              {conflicts.map((conflict) => <li key={conflict.message}>{conflict.message}</li>)}
            </ul>
            <p className="mt-1 text-xs text-muted-foreground">Change or delete one of them, or keep both if that's what you want to test.</p>
          </div>
        )}

        {adding ? <div className="flex flex-col gap-3 rounded-xl border p-3">
          <div aria-label="How to add" className="grid grid-cols-2 gap-1 rounded-xl bg-muted p-1" role="tablist">
            {(["words", "steps"] as const).map((mode) => <button aria-selected={adding === mode} className={`min-h-10 rounded-lg text-sm ${adding === mode ? "bg-background font-semibold" : "text-muted-foreground"}`} key={mode} onClick={() => setAdding(mode)} role="tab" type="button">
              {mode === "words" ? "Describe in words" : "Step by step"}
            </button>)}
          </div>
          {adding === "words"
            ? <>
              <InWords onAdd={save(null)} onAddReview={(review, mustPass) => { onChange(withEvaluation({ ...scenario, documentReviews: [...(scenario.documentReviews ?? []), review] }, checkKey(review.name), { mustPass })); setAdding(undefined); }} scenario={scenario} tryRun={tryRun} />
              <Button className="w-fit" onClick={() => setAdding(undefined)} size="sm" type="button" variant="ghost">Close</Button>
            </>
            : <StepByStep onCancel={() => setAdding(undefined)} onSave={save(null)} others={checks} scenario={scenario} tryRun={tryRun} />}
        </div> : <div className="flex flex-wrap gap-2">
          <Button onClick={() => setAdding("words")} size="sm" type="button"><HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} />Add a check</Button>
          <Button onClick={() => setAdding("steps")} size="sm" type="button" variant="outline">Build it step by step</Button>
        </div>}
        {!adding && <ExtensionSlot addChecks={(added) => onChange(added.reduce((next, item) => addCheck(next, item.check, item.meaning), scenario))} name="checks.add" scenario={scenario} />}

        {!adding && suggestions.length > 0 && <div className="flex flex-col gap-1.5">
          <span className="text-xs text-muted-foreground">Ideas from your tables:</span>
          <div className="flex flex-wrap gap-1.5">
            {suggestions.map((suggestion) => <button className="min-h-9 rounded-full border border-dashed border-input px-3 py-1 text-left text-xs" key={suggestion.check.name} onClick={() => onChange(addCheck(scenario, suggestion.check, suggestion.meaning))} type="button">+ {suggestion.meaning}</button>)}
          </div>
        </div>}

        {!checks.length && !adding && <p className="text-sm text-muted-foreground">No checks yet. Add one here, or ask in the chat, e.g. "add a check that discharge date is after admission".</p>}
        <ul className="flex flex-col divide-y rounded-xl border">
          {checks.map((check, index) => editing === index
            ? <li className="p-3" key={`edit-${index}`}><StepByStep initial={check} onCancel={() => setEditing(undefined)} onSave={save(index)} others={checks.filter((_, other) => other !== index)} scenario={scenario} tryRun={tryRun} /></li>
            : <li className="flex flex-col gap-2 p-3" key={`${check.name}-${index}`}>
              <div className="flex items-start gap-2">
                <span aria-hidden className="mt-0.5 text-success">✓</span>
                <p className="min-w-0 flex-1 break-words text-sm">{checkMeaning(scenario, check)}</p>
                <Badge variant={evaluationSetting(scenario, checkKey(check.name)).mustPass ? "default" : "outline"}>{evaluationSetting(scenario, checkKey(check.name)).mustPass ? "Must pass" : "Report"}</Badge>
              </div>
              <div className="flex flex-wrap items-center gap-2 pl-6">
                <Toggle checked={rulesOn && evaluationSetting(scenario, checkKey(check.name)).mustPass} disabled={!rulesOn} label="Must pass" onChange={(mustPass) => onChange(withEvaluation(scenario, checkKey(check.name), { mustPass }))} />
                <Button aria-label={`Edit check ${check.name}`} onClick={() => setEditing(index)} size="sm" type="button" variant="ghost"><HugeiconsIcon data-icon="inline-start" icon={PencilEdit02Icon} strokeWidth={2} />Edit</Button>
                <Button aria-label={`Delete check ${check.name}`} onClick={() => { onChange(replaceCheck(scenario, index, null)); setEditing(undefined); }} size="sm" type="button" variant="ghost"><HugeiconsIcon data-icon="inline-start" icon={Delete02Icon} strokeWidth={2} />Delete</Button>
                <details className="text-xs text-muted-foreground"><summary className="cursor-pointer">Show as formula</summary><code className="mt-1 block break-all font-mono">{checkFormula(check)}</code></details>
              </div>
            </li>)}
        </ul>
        {!!scenario.rules.length && <p className="text-xs text-muted-foreground">
          {scenario.rules.length} rule{scenario.rules.length === 1 ? "" : "s"} written in words (Rules tab) guide the AI while generating but aren't tested. Add a check to test one.
        </p>}
        <div className="flex flex-col gap-1 rounded-xl border p-3">
          <Toggle checked={scenario.autoFix !== false} label="Auto-fix rows that break a check" onChange={(autoFix) => onChange({ ...scenario, autoFix })} />
          <p className="text-xs text-muted-foreground">While generating, rows that break one of your checks are generated again (at most twice) with the problem explained to the model. Adds a little model cost; the report says how many rows were fixed.</p>
        </div>
      </CardContent>
    </Card>
    {hasDocuments(scenario) && <DocumentReviews onChange={onChange} scenario={scenario} />}

    <Card>
      <CardHeader>
        <CardTitle>Built-in tests</CardTitle>
        <CardDescription>Syda runs these on every dataset.</CardDescription>
      </CardHeader>
      <CardContent>
        <ul className="divide-y">
          {builtInsFor(scenario).map((evaluation) => {
            const setting = evaluationSetting(scenario, evaluation.key);
            const scope = evaluationScope(scenario, evaluation.key);
            return <li className="flex flex-col gap-2 py-3 first:pt-0 last:pb-0" key={evaluation.key}>
              <div className={`min-w-0 ${setting.enabled ? "" : "opacity-60"}`}>
                <p className="flex flex-wrap items-center gap-2 text-sm font-medium">
                  {evaluation.name}
                  {evaluation.needsSample && <Badge variant="outline">Only with real data attached in chat</Badge>}
                </p>
                <p className="mt-0.5 text-xs text-muted-foreground">{scope ?? evaluation.summary}</p>
                {evaluation.key === "statistical_similarity" && setting.enabled && (
                  <label className="mt-2 flex items-center gap-2 text-xs">Passes at
                    <Input aria-label="Statistical similarity pass score" className="w-20" max={99} min={50} onChange={(event) => {
                      const percent = Number(event.target.value);
                      if (Number.isFinite(percent) && percent >= 50 && percent <= 99) onChange(withEvaluation(scenario, evaluation.key, { threshold: percent / 100 }));
                    }} type="number" value={Math.round(setting.threshold * 100)} />% similar
                  </label>
                )}
              </div>
              <ModeSwitch evaluationKey={evaluation.key} label={evaluation.name} onChange={onChange} scenario={scenario} />
            </li>;
          })}
        </ul>
      </CardContent>
    </Card>

    <details className="rounded-xl border p-3 text-sm">
      <summary className="cursor-pointer font-medium">Advanced: all checks as code</summary>
      <p className="mt-2 text-xs text-muted-foreground">For copying checks between scenarios or changing many at once.</p>
      <ChecksJson onChange={onChange} scenario={scenario} />
    </details>
  </div>;
}

/** Rules about what documents say, which the AI model checks by reading a sample of documents. */
function DocumentReviews({ scenario, onChange }: { scenario: ScenarioConfiguration; onChange: (scenario: ScenarioConfiguration) => void }) {
  const reviews = scenario.documentReviews ?? [];
  const tables = Object.entries(scenario.schemas ?? {}).filter(([, schema]) => (schema as Record<string, unknown>).__template__).map(([name]) => name);
  const [draft, setDraft] = useState({ table: tables[0] ?? "", rule: "", sample: 10 });
  const on = evaluationSetting(scenario, "document_review").enabled;
  const add = () => {
    const base = draft.rule.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 40) || "document_rule";
    let name = base;
    for (let n = 2; reviews.some((review) => review.name === name); n += 1) name = `${base}_${n}`;
    onChange({ ...scenario, documentReviews: [...reviews, { name, table: draft.table, rule: draft.rule.trim(), sample: draft.sample }] });
    setDraft({ ...draft, rule: "" });
  };
  const remove = (name: string) => {
    const evaluations = { ...scenario.evaluations };
    delete evaluations[checkKey(name)];
    onChange({ ...scenario, documentReviews: reviews.filter((review) => review.name !== name), evaluations });
  };
  return <Card>
    <CardHeader>
      <CardTitle>Rules the AI reads in documents</CardTitle>
      <CardDescription>
        For what only reading can tell, e.g. "each clinical note mentions the diagnosis". After each run the AI model reads a sample of documents and checks each one: one model call per document, so this adds model cost. Whether documents show their row's values is already checked for free.
      </CardDescription>
    </CardHeader>
    <CardContent className="flex flex-col gap-3">
      {reviews.length > 0 && <ul className="flex flex-col gap-2">
        {reviews.map((review) => <li className="flex flex-col gap-2 rounded-xl border p-3 sm:flex-row sm:items-center sm:justify-between" key={review.name}>
          <div className="min-w-0">
            <p className="break-words text-sm">{review.rule}</p>
            <p className="text-xs text-muted-foreground">{review.table} · reads {review.sample ?? 10} documents per run</p>
          </div>
          <div className="flex items-center gap-3">
            <Toggle checked={on && evaluationSetting(scenario, checkKey(review.name)).mustPass} disabled={!on} label="Must pass" onChange={(mustPass) => onChange(withEvaluation(scenario, checkKey(review.name), { mustPass }))} />
            <Button aria-label={`Delete rule ${review.rule}`} onClick={() => remove(review.name)} size="icon-sm" type="button" variant="ghost"><HugeiconsIcon icon={Delete02Icon} strokeWidth={2} /></Button>
          </div>
        </li>)}
      </ul>}
      <div className="flex flex-col gap-2 rounded-xl border border-dashed p-3">
        <label className="flex flex-col gap-1 text-xs font-medium">Rule, in plain words
          <Input onChange={(event) => setDraft({ ...draft, rule: event.target.value })} placeholder="e.g. Each note mentions the claim's diagnosis" value={draft.rule} />
        </label>
        <div className="flex flex-wrap items-end gap-3">
          <label className="flex flex-col gap-1 text-xs font-medium">Documents
            <select className="h-9 rounded-md border border-input bg-background px-2 text-sm" onChange={(event) => setDraft({ ...draft, table: event.target.value })} value={draft.table}>
              {tables.map((table) => <option key={table}>{table}</option>)}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-xs font-medium">Read per run
            <Input className="w-20" max={50} min={1} onChange={(event) => setDraft({ ...draft, sample: Math.min(50, Math.max(1, Number(event.target.value) || 1)) })} type="number" value={draft.sample} />
          </label>
          <Button disabled={draft.rule.trim().length < 3 || !draft.table} onClick={add} size="sm" type="button" variant="outline"><HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} />Add rule</Button>
        </div>
      </div>
    </CardContent>
  </Card>;
}

type Conflict = { checks: string[]; message: string };

/** Checks that can't all pass, from the server's validation; refreshed shortly after each change. */
function useConflicts(scenario: ScenarioConfiguration): Conflict[] {
  const [conflicts, setConflicts] = useState<Conflict[]>([]);
  const key = JSON.stringify([scenario.checks, scenario.paths, scenario.schemas, scenario.evaluations]);
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      fetch("/api/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario }),
        signal: controller.signal,
      })
        .then((response) => response.ok ? response.json() : undefined)
        .then((body: { conflicts?: Conflict[] } | undefined) => setConflicts(body?.conflicts ?? []))
        .catch(() => undefined);
    }, 500);
    return () => { window.clearTimeout(timer); controller.abort(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return conflicts;
}
