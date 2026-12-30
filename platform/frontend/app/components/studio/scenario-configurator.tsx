import { useEffect, useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Add01Icon,
  Delete02Icon,
  WorkflowIcon,
} from "@hugeicons/core-free-icons";

import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Card, CardContent } from "~/components/ui/card";
import { Field, FieldDescription, FieldGroup, FieldLabel, FieldSet, FieldLegend } from "~/components/ui/field";
import { Input } from "~/components/ui/input";
import { Textarea } from "~/components/ui/textarea";
import { EvaluationsEditor } from "~/components/studio/evaluations-editor";
import { GenerationSettingsEditor } from "~/components/studio/generation-settings";
import { SchemaEditor } from "~/components/studio/schema-editor";
import { canBeShared, followedTables, instanceNoun, makePerInstance, makeShared, overrideWords, pathShares, pickedBy, rowNoun, tableWords } from "~/lib/scenario-words";
import type { RowRange, ScenarioConfiguration } from "~/lib/studio-types";

type ScenarioPath = NonNullable<ScenarioConfiguration["paths"]>[number];

/** Min/max rows of one table per lifecycle instance, in words; both empty means the default. */
function RowRangeInputs({ step, value, onChange, per, follows }: { step: string; value?: RowRange; onChange: (next: RowRange | undefined) => void; per: string; follows?: string }) {
  const parse = (text: string) => (text.trim() === "" ? undefined : Math.min(1000, Math.max(1, Math.round(Number(text)) || 1)));
  const update = (min: number | undefined, max: number | undefined) => {
    if (min === undefined && max === undefined) return onChange(undefined);
    const low = min ?? 1;
    onChange({ min: low, max: max === undefined || max === low ? null : Math.max(low, max) });
  };
  const fallback = follows ? `Left empty: one per ${rowNoun(follows)}.` : `Left empty: one per ${per}.`;
  return <div className="space-y-1">
    <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
      <span className="sr-only font-medium text-foreground sm:not-sr-only">{tableWords(step)}:</span>
      <Input aria-label={`${step}: fewest rows per ${per}`} className="w-16" inputMode="numeric" min={1} onChange={(event) => update(parse(event.target.value), value?.max ?? undefined)} type="number" value={value?.min ?? ""} />
      <span>to</span>
      <Input aria-label={`${step}: most rows per ${per}`} className="w-16" inputMode="numeric" min={1} onChange={(event) => update(value?.min, parse(event.target.value))} placeholder={value ? String(value.min) : undefined} type="number" value={value?.max ?? ""} />
      <span>per {per}</span>
    </div>
    {!value && <p className="text-xs text-muted-foreground">{fallback}</p>}
  </div>;
}

/** Which workflow steps a path goes through, as tick boxes in workflow order. */
function PathStepsEditor({ value, workflow, index, onChange }: { value: string[]; workflow: string[]; index: number; onChange: (next: string[]) => void }) {
  const unknown = value.filter((step) => !workflow.includes(step));
  const toggle = (step: string, on: boolean) => {
    const chosen = new Set(value);
    if (on) chosen.add(step); else chosen.delete(step);
    onChange([...workflow.filter((item) => chosen.has(item)), ...unknown.filter((item) => chosen.has(item))]);
  };
  return <fieldset className="space-y-1.5">
    <legend className="text-xs font-medium">Steps in this path</legend>
    <div className="flex flex-wrap gap-x-4 gap-y-1.5">
      {[...workflow, ...unknown].map((step) => <label className="flex items-center gap-1.5 text-sm" key={step}>
        <input aria-label={`Path ${index + 1} includes ${step}`} checked={value.includes(step)} onChange={(event) => toggle(step, event.target.checked)} type="checkbox" />
        {step}{unknown.includes(step) && <span className="text-xs text-destructive">(not in the workflow)</span>}
      </label>)}
    </div>
  </fieldset>;
}

/** A path's share in percent. The other paths shrink or grow so the shares still add up to 100. */
function PathShareEditor({ value, index, alone, onChange }: { value: number; index: number; alone: boolean; onChange: (next: number) => void }) {
  const [text, setText] = useState(String(value));
  useEffect(() => { setText(String(value)); }, [value]);
  const commit = () => {
    const parsed = Math.round(Number(text));
    if (!Number.isFinite(parsed) || parsed < 1 || parsed > 99) { setText(String(value)); return; }
    if (parsed !== value) onChange(parsed);
  };
  return <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
    <Input aria-label={`Path ${index + 1} share in percent`} className="w-16" disabled={alone} inputMode="numeric" max={99} min={1} onBlur={commit} onChange={(event) => setText(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") commit(); }} type="number" value={alone ? "100" : text} />
    <span>%</span>
  </div>;
}

/** How many rows a shared table gets in total. */
function SharedRowsInput({ table, value, onChange }: { table: string; value: number; onChange: (rows: number) => void }) {
  const [text, setText] = useState(String(value));
  useEffect(() => { setText(String(value)); }, [value]);
  const commit = () => {
    const parsed = Math.round(Number(text));
    if (!Number.isFinite(parsed) || parsed < 1 || parsed > 100000) { setText(String(value)); return; }
    if (parsed !== value) onChange(parsed);
  };
  return <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
    <Input aria-label={`${table}: rows in total`} className="w-24" inputMode="numeric" max={100000} min={1} onBlur={commit} onChange={(event) => setText(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") commit(); }} type="number" value={text} />
    <span>rows in total</span>
  </div>;
}

const SHARE_COLOURS = ["bg-chart-1", "bg-chart-2", "bg-chart-3", "bg-chart-4", "bg-chart-5"];

function ShareBar({ paths, shares, noun }: { paths: ScenarioPath[]; shares: number[]; noun: string }) {
  return <div className="space-y-1.5">
    <div aria-hidden className="flex h-2.5 overflow-hidden rounded-full bg-muted">
      {shares.map((share, index) => <div className={SHARE_COLOURS[index % SHARE_COLOURS.length]} key={index} style={{ width: `${share}%` }} />)}
    </div>
    <p className="text-xs text-muted-foreground">{paths.map((path, index) => `${path.name} ${shares[index]}%`).join(" · ")} of {noun}</p>
  </div>;
}

function PathOverridesEditor({ value, onChange }: { value: ScenarioPath["overrides"]; onChange: (next: ScenarioPath["overrides"]) => void }) {
  const [text, setText] = useState(JSON.stringify(value, null, 2));
  const [error, setError] = useState<string>();

  useEffect(() => { setText(JSON.stringify(value, null, 2)); }, [value]);

  const apply = () => {
    try {
      const parsed = JSON.parse(text);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Use a JSON object keyed by workflow step.");
      onChange(parsed);
      setError(undefined);
    } catch (parseError) {
      setError(parseError instanceof Error ? parseError.message : "Invalid JSON.");
    }
  };

  const phrases = overrideWords(value);
  return <div className="space-y-1">
    <p className="text-xs text-muted-foreground">{phrases.length ? <>Sets: {phrases.join("; ")}.</> : "Sets no values of its own."}</p>
    <details className="text-xs">
      <summary className="cursor-pointer font-medium">Advanced: values this path sets (JSON)</summary>
      <Textarea aria-label="Step overrides JSON" className="mt-1.5 min-h-24 font-mono text-xs" onBlur={apply} onChange={(event) => setText(event.target.value)} value={text} />
      <p className="mt-1 text-muted-foreground">Keyed by step, for example {'{"Claim": {"status": "denied"}}'}.</p>
      {error && <p className="text-destructive">{error}</p>}
    </details>
  </div>;
}

export function ScenarioConfigurator({
  scenario,
  onChange,
  section = "all",
  scenarioId,
}: {
  scenario: ScenarioConfiguration;
  onChange: (scenario: ScenarioConfiguration) => void;
  /** The saved scenario, so checks can be tried on its last run. */
  scenarioId?: string;
  section?: "all" | "overview" | "schema" | "workflow" | "rules" | "evaluations";
}) {
  const updateRowRange = (step: string, range: RowRange | undefined) => {
    const ranges = { ...scenario.rowsPerInstance };
    if (range) ranges[step] = range;
    else delete ranges[step];
    onChange({ ...scenario, rowsPerInstance: ranges });
  };

  const updateWorkflow = (index: number, value: string) => {
    const workflow = [...scenario.workflow];
    const previous = workflow[index];
    workflow[index] = value;
    const ranges = { ...scenario.rowsPerInstance };
    if (previous in ranges) {
      ranges[value] = ranges[previous];
      delete ranges[previous];
    }
    onChange({ ...scenario, workflow, rowsPerInstance: ranges });
  };

  const updateRule = (index: number, value: string) => {
    const rules = [...scenario.rules];
    rules[index] = value;
    onChange({ ...scenario, rules });
  };

  const updatePath = (index: number, changes: Partial<ScenarioPath>) => {
    const paths = [...(scenario.paths ?? [])];
    paths[index] = { ...paths[index], ...changes };
    onChange({ ...scenario, paths });
  };

  const setShare = (index: number, share: number) => {
    const paths = scenario.paths ?? [];
    const shares = pathShares(paths);
    const othersTotal = shares.reduce((sum, value, at) => (at === index ? sum : sum + value), 0);
    const rest = 100 - share;
    const next = paths.map((path, at) => {
      if (at === index) return { ...path, weight: share / 100 };
      const portion = othersTotal ? (shares[at] / othersTotal) * rest : rest / (paths.length - 1);
      return { ...path, weight: Math.max(0.0001, portion / 100) };
    });
    onChange({ ...scenario, paths: next });
  };

  const noun = instanceNoun(scenario);
  const follows = followedTables(scenario);
  const shares = pathShares(scenario.paths ?? []);
  const laterTables = scenario.workflow.slice(1).map((step) => step.replace(/_/g, " "));
  const sharedTables = Object.keys(scenario.sharedTables ?? {});
  // Without paths, a rule that leaves tables out for some outcomes splits instances by the share the assistant set.
  const inferredShare = !(scenario.paths?.length) && scenario.checks?.some((check) => check.kind === "absence_by_value")
    ? scenario.secondaryMetric?.value?.match(/^\s*(\d+(?:\.\d+)?)\s*%\s*$/)?.[1]
    : undefined;

  return (
    <div className="flex flex-col gap-4">
      {(section === "all" || section === "overview") && <Card>
        <CardContent>
          <FieldGroup>
            <Field>
              <FieldLabel htmlFor="scenario-title">Scenario name</FieldLabel>
              <Input id="scenario-title" value={scenario.title} onChange={(event) => onChange({ ...scenario, title: event.target.value })} />
            </Field>
            <Field>
              <FieldLabel htmlFor="scenario-description">Description</FieldLabel>
              <Textarea id="scenario-description" value={scenario.description} onChange={(event) => onChange({ ...scenario, description: event.target.value })} />
            </Field>
            <Field>
              <FieldLabel htmlFor="record-count">How many {noun.many}?</FieldLabel>
              <Input
                id="record-count"
                min={1}
                type="number"
                value={scenario.recordCount}
                onChange={(event) => onChange({ ...scenario, recordCount: Math.max(1, Number(event.target.value) || 1) })}
              />
              <FieldDescription>{laterTables.length
                ? <>Each {noun.one} is one complete story: Syda makes its own rows in {laterTables.join(", ")}, all linked to it. Set how many rows each {noun.one} gets in Workflow.</>
                : <>Each {noun.one} is one complete story.</>}{sharedTables.length > 0 && <> {sharedTables.map(tableWords).join(", ")} {sharedTables.length === 1 ? "is a shared table" : "are shared tables"}: made once, and every {noun.one} picks from {sharedTables.length === 1 ? "it" : "them"}.</>}</FieldDescription>
            </Field>
            <GenerationSettingsEditor onChange={onChange} scenario={scenario} />
          </FieldGroup>
        </CardContent>
      </Card>}

      {(section === "all" || section === "schema") && <Card>
        <CardContent>
          <SchemaEditor onChange={onChange} scenario={scenario} />
        </CardContent>
      </Card>}

      {(section === "all" || section === "workflow") && <Card>
        <CardContent className="flex flex-col gap-5">
          <FieldSet>
            <FieldLegend>Workflow steps</FieldLegend>
            <FieldGroup className="gap-2">
              <FieldDescription>Steps happen in this order for each {noun.one}. For each later step, set how many rows one {noun.one} gets.</FieldDescription>
              {scenario.workflow.map((step, index) => (
                <div className="space-y-2 rounded-lg border p-2.5" key={index}>
                <Field orientation="horizontal">
                  <Badge variant="outline">{index + 1}</Badge>
                  <Input aria-label={`Workflow step ${index + 1}`} value={step} onChange={(event) => updateWorkflow(index, event.target.value)} />
                  <Button aria-label={`Remove ${step}`} disabled={scenario.workflow.length <= 2} onClick={() => { const ranges = { ...scenario.rowsPerInstance }; delete ranges[step]; onChange({ ...scenario, workflow: scenario.workflow.filter((_, itemIndex) => itemIndex !== index), rowsPerInstance: ranges }); }} size="icon-sm" type="button" variant="ghost">
                    <HugeiconsIcon icon={Delete02Icon} strokeWidth={2} />
                  </Button>
                </Field>
                {index > 0
                  ? <RowRangeInputs follows={follows[step]} onChange={(range) => updateRowRange(step, range)} per={noun.one} step={step} value={scenario.rowsPerInstance?.[step]} />
                  : <p className="text-xs text-muted-foreground">One row per {noun.one}: this is the {noun.one} itself.</p>}
                {canBeShared(scenario, step) && <Button onClick={() => onChange(makeShared(scenario, step))} size="xs" type="button" variant="ghost">Make it a shared table</Button>}
                </div>
              ))}
              <Button onClick={() => onChange({ ...scenario, workflow: [...scenario.workflow, `Step ${scenario.workflow.length + 1}`] })} size="sm" type="button" variant="outline">
                <HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} />
                Add workflow step
              </Button>
            </FieldGroup>
          </FieldSet>
          <FieldSet>
            <FieldLegend>Shared tables</FieldLegend>
            <FieldDescription>Made once for the whole dataset, not per {noun.one}. Rows that link to a shared table pick one of its rows, so every {noun.one} picks from the same products, plans or doctors.</FieldDescription>
            {sharedTables.length === 0
              ? <p className="text-xs text-muted-foreground">None yet. Use "Make it a shared table" on a step.</p>
              : <div className="mt-2 space-y-2">{sharedTables.map((table) => {
                const pickers = pickedBy(scenario, table).filter((name) => name !== table);
                return <div className="space-y-2 rounded-lg border p-2.5" key={table}>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-medium">{table}</span>
                    <SharedRowsInput onChange={(rows) => onChange({ ...scenario, sharedTables: { ...scenario.sharedTables, [table]: rows } })} table={table} value={scenario.sharedTables?.[table] ?? 1} />
                  </div>
                  <p className="text-xs text-muted-foreground">{pickers.length
                    ? `Each ${pickers.map(rowNoun).join(" and each ")} picks one ${rowNoun(table)}.`
                    : `Nothing links to ${tableWords(table)} yet, so no rows pick from it.`}</p>
                  <Button onClick={() => onChange(makePerInstance(scenario, table))} size="xs" type="button" variant="ghost">Make it a workflow step again</Button>
                </div>;
              })}</div>}
          </FieldSet>
          <FieldSet>
            <FieldLegend>Scenario paths</FieldLegend>
            <FieldDescription>Split your {noun.many} between outcomes, for example most claims paid and some denied. A path can skip steps and set values. Leave empty to send every {noun.one} through the whole workflow.</FieldDescription>
            {inferredShare && <FieldDescription>No paths yet, so Syda sends {inferredShare}% of {noun.many} down the outcome that skips tables ({scenario.secondaryMetric.label || "the assistant's rate"}). Add paths to set the shares yourself.</FieldDescription>}
            {(scenario.paths?.length ?? 0) > 0 && <div className="mt-3"><ShareBar noun={noun.many} paths={scenario.paths ?? []} shares={shares} /></div>}
            <div className="mt-3 space-y-3">{(scenario.paths ?? []).map((path, index) => <div className="space-y-3 rounded-lg border p-3" key={index}>
              <div className="flex flex-wrap items-center gap-2"><span aria-hidden className={`size-2.5 shrink-0 rounded-full ${SHARE_COLOURS[index % SHARE_COLOURS.length]}`} /><Input aria-label={`Path ${index + 1} name`} className="min-w-0 flex-1 basis-48" onChange={(event) => updatePath(index, { name: event.target.value })} value={path.name} /><PathShareEditor alone={(scenario.paths?.length ?? 0) < 2} index={index} onChange={(share) => setShare(index, share)} value={shares[index]} /><Button aria-label={`Remove path ${path.name}`} className="ml-auto" onClick={() => onChange({ ...scenario, paths: (scenario.paths ?? []).filter((_, pathIndex) => pathIndex !== index) })} size="icon-sm" type="button" variant="ghost"><HugeiconsIcon icon={Delete02Icon} strokeWidth={2} /></Button></div>
              <PathStepsEditor index={index} onChange={(steps) => updatePath(index, { steps })} value={path.steps} workflow={scenario.workflow} />
              <PathOverridesEditor onChange={(overrides) => updatePath(index, { overrides })} value={path.overrides} />
            </div>)}</div>
            <Button onClick={() => { const paths = scenario.paths ?? []; const total = paths.reduce((sum, path) => sum + path.weight, 0); onChange({ ...scenario, paths: [...paths, { name: `path_${paths.length + 1}`, steps: [...scenario.workflow], weight: paths.length ? total / paths.length : 1, overrides: {} }] }); }} size="sm" type="button" variant="outline"><HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} />Add path</Button>
          </FieldSet>
        </CardContent>
      </Card>}

      {(section === "all" || section === "rules") && <Card>
        <CardContent>
          <FieldSet>
            <FieldLegend>Rules in words</FieldLegend>
            <FieldDescription>The AI follows these while generating. To check one against every row, add it under Evaluations.</FieldDescription>
            <FieldGroup className="gap-2">
              {scenario.rules.map((rule, index) => (
                <Field key={index} orientation="horizontal">
                  <HugeiconsIcon icon={WorkflowIcon} strokeWidth={2} />
                  <Input aria-label={`Rule ${index + 1}`} value={rule} onChange={(event) => updateRule(index, event.target.value)} />
                  <Button aria-label="Remove rule" onClick={() => onChange({ ...scenario, rules: scenario.rules.filter((_, itemIndex) => itemIndex !== index) })} size="icon-sm" type="button" variant="ghost">
                    <HugeiconsIcon icon={Delete02Icon} strokeWidth={2} />
                  </Button>
                </Field>
              ))}
              <Button onClick={() => onChange({ ...scenario, rules: [...scenario.rules, "Describe the new causal or semantic rule"] })} size="sm" type="button" variant="outline">
                <HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} />
                Add custom rule
              </Button>
            </FieldGroup>
          </FieldSet>
        </CardContent>
      </Card>}

      {(section === "all" || section === "evaluations") && <EvaluationsEditor onChange={onChange} scenario={scenario} scenarioId={scenarioId} />}

    </div>
  );
}
