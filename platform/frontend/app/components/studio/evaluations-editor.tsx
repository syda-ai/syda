import { useEffect, useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { Add01Icon, Delete02Icon, PencilEdit02Icon } from "@hugeicons/core-free-icons";

import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "~/components/ui/card";
import { Input } from "~/components/ui/input";
import { Textarea } from "~/components/ui/textarea";
import {
  builtInsFor,
  hasDocuments,
  CHECK_KINDS,
  checkKey,
  checkProblem,
  checkMeaning,
  evaluationScope,
  evaluationSetting,
  formatTransitions,
  parseTransitions,
  replaceCheck,
  suggestCheckName,
  withEvaluation,
  type CheckKind,
  type ScenarioCheck,
} from "~/lib/evaluations";
import type { ScenarioConfiguration } from "~/lib/studio-types";

const selectClass = "h-9 w-full min-w-0 rounded-xl border bg-background px-3 text-sm";

function Toggle({ checked, disabled, label, onChange }: { checked: boolean; disabled?: boolean; label: string; onChange: (next: boolean) => void }) {
  return <label className="flex cursor-pointer items-center gap-2 text-xs font-medium has-disabled:cursor-default has-disabled:opacity-60">
    <input checked={checked} className="size-4 accent-[var(--link)]" disabled={disabled} onChange={(event) => onChange(event.target.checked)} type="checkbox" />
    {label}
  </label>;
}

/** Every "Table.column" in the scenario, for pickers. */
function columnRefs(scenario: ScenarioConfiguration): string[] {
  return Object.entries(scenario.schemas ?? {}).flatMap(([table, schema]) =>
    Object.keys(schema).filter((column) => !column.startsWith("__")).map((column) => `${table}.${column}`));
}

function RefSelect({ label, refs, value, onChange }: { label: string; refs: string[]; value?: string | null; onChange: (next: string) => void }) {
  return <label className="flex min-w-0 flex-col gap-1 text-xs font-medium">{label}
    <select className={selectClass} onChange={(event) => onChange(event.target.value)} value={value ?? ""}>
      <option value="">Choose a column…</option>
      {refs.map((ref) => <option key={ref} value={ref}>{ref}</option>)}
    </select>
  </label>;
}

function TableSelect({ label, tables, value, onChange }: { label: string; tables: string[]; value?: string | null; onChange: (next: string) => void }) {
  return <label className="flex min-w-0 flex-col gap-1 text-xs font-medium">{label}
    <select className={selectClass} onChange={(event) => onChange(event.target.value)} value={value ?? ""}>
      <option value="">Choose a table…</option>
      {tables.map((table) => <option key={table} value={table}>{table}</option>)}
    </select>
  </label>;
}

function TextField({ label, value, placeholder, onChange }: { label: string; value: string; placeholder?: string; onChange: (next: string) => void }) {
  return <label className="flex min-w-0 flex-col gap-1 text-xs font-medium">{label}
    <Input onChange={(event) => onChange(event.target.value)} placeholder={placeholder} value={value} />
  </label>;
}

/** Add or edit one check with fields for its kind. */
function CheckForm({ scenario, initial, others, onSave, onCancel }: {
  scenario: ScenarioConfiguration;
  initial: ScenarioCheck;
  others: ScenarioCheck[];
  onSave: (check: ScenarioCheck) => void;
  onCancel: () => void;
}) {
  const [check, setCheck] = useState<ScenarioCheck>(initial);
  const [valuesText, setValuesText] = useState((initial.values ?? []).map(String).join(", "));
  const [transitionsText, setTransitionsText] = useState(formatTransitions(initial.transitions));
  const [problem, setProblem] = useState<string>();
  const tables = Object.keys(scenario.schemas ?? {});
  const refs = columnRefs(scenario);
  const set = (change: Partial<ScenarioCheck>) => { setCheck((current) => ({ ...current, ...change })); setProblem(undefined); };
  const fieldRef = check.table && check.field ? `${check.table}.${check.field}` : "";
  const setFieldRef = (ref: string) => { const [table, ...rest] = ref.split("."); set({ table: table || null, field: rest.join(".") || null }); };

  const save = () => {
    const values = valuesText.split(",").map((value) => value.trim()).filter(Boolean);
    let next: ScenarioCheck = { ...check };
    if (next.kind === "allowed_values") next.values = values;
    if (next.kind === "state_machine" || next.kind === "state_transition") next.transitions = parseTransitions(transitionsText);
    if (next.kind === "absence_by_value") next.absent_table = next.absent_table || null;
    if (!next.name.trim()) next = { ...next, name: suggestCheckName(next, others) };
    const found = checkProblem(next, others);
    if (found) return setProblem(found);
    onSave(next);
  };

  return <div className="flex flex-col gap-3 rounded-xl border bg-muted/20 p-3">
    <label className="flex flex-col gap-1 text-xs font-medium">Kind of check
      <select className={selectClass} onChange={(event) => set({ kind: event.target.value as CheckKind })} value={check.kind === "state_transition" ? "state_machine" : check.kind}>
        {CHECK_KINDS.map((item) => <option key={item.kind} value={item.kind}>{item.label}: {item.hint}</option>)}
      </select>
    </label>
    <div className="grid gap-3 sm:grid-cols-2">
      {check.kind === "allowed_values" && <>
        <RefSelect label="Column" onChange={setFieldRef} refs={refs} value={fieldRef} />
        <TextField label="Allowed values (comma-separated)" onChange={(text) => { setValuesText(text); setProblem(undefined); }} placeholder="paid, denied, pending" value={valuesText} />
      </>}
      {check.kind === "temporal_order" && <>
        <RefSelect label="Earlier date" onChange={(before) => set({ before, chain: null })} refs={refs} value={check.before} />
        <RefSelect label="Later date" onChange={(after) => set({ after, chain: null })} refs={refs} value={check.after} />
        <div className="sm:col-span-2"><label className="flex items-center gap-2 text-xs"><input checked={Boolean(check.strict)} className="size-4 accent-[var(--link)]" onChange={(event) => set({ strict: event.target.checked })} type="checkbox" />Never on the same date</label></div>
      </>}
      {check.kind === "absence_by_value" && <>
        <RefSelect label="When this column" onChange={(source) => set({ source })} refs={refs} value={check.source} />
        <TextField label="Has this value" onChange={(value) => set({ value })} placeholder="denied" value={check.value == null ? "" : String(check.value)} />
        <TableSelect label="This table has no row" onChange={(absent_table) => set({ absent_table })} tables={tables} value={check.absent_table} />
      </>}
      {(check.kind === "state_machine" || check.kind === "state_transition") && <>
        <RefSelect label="Status column" onChange={setFieldRef} refs={refs} value={fieldRef} />
        <label className="flex min-w-0 flex-col gap-1 text-xs font-medium sm:col-span-2">Allowed changes, one status per line
          <Textarea className="min-h-20 font-mono text-xs" onChange={(event) => { setTransitionsText(event.target.value); setProblem(undefined); }} placeholder={"submitted -> approved, denied\napproved -> paid\ndenied ->"} value={transitionsText} />
          <span className="font-normal text-muted-foreground">Leave the right side empty for a final status.</span>
        </label>
      </>}
      {check.kind === "semantic_invariant" && <>
        <TableSelect label="Table" onChange={(table) => set({ table })} tables={tables} value={check.table} />
        <span className="hidden sm:block" />
        <TextField label="If" onChange={(condition) => set({ condition, expression: null })} placeholder="status == 'paid'" value={check.condition ?? ""} />
        <TextField label="Then" onChange={(assertion) => set({ assertion, expression: null })} placeholder="amount > 0" value={check.assertion ?? ""} />
      </>}
      {check.kind === "custom_rule" && <>
        <TableSelect label="Table" onChange={(table) => set({ table })} tables={tables} value={check.table} />
        <TextField label="Every row satisfies" onChange={(expression) => set({ expression })} placeholder="amount >= 0 and amount <= 10000" value={check.expression ?? ""} />
      </>}
      <TextField label="Name (shown in reports; optional)" onChange={(name) => set({ name })} placeholder="Made from the check if empty" value={check.name} />
    </div>
    {(check.kind === "semantic_invariant" || check.kind === "custom_rule") && <p className="text-xs text-muted-foreground">Write expressions with the table's column names, == for equals, and, or, not, None, True and False.</p>}
    {problem && <p className="text-xs text-destructive" role="alert">{problem}</p>}
    <div className="flex flex-wrap justify-end gap-2">
      <Button onClick={onCancel} size="sm" type="button" variant="outline">Cancel</Button>
      <Button onClick={save} size="sm" type="button">Save check</Button>
    </div>
  </div>;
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
  return <details className="text-xs">
    <summary className="cursor-pointer font-medium">Advanced: edit checks as JSON</summary>
    <Textarea aria-label="Executable checks JSON" className="mt-2 min-h-36 font-mono text-xs" onBlur={apply} onChange={(event) => setText(event.target.value)} value={text} />
    {error && <p className="mt-1 text-destructive">{error}</p>}
  </details>;
}

export function EvaluationsEditor({ scenario, onChange }: { scenario: ScenarioConfiguration; onChange: (scenario: ScenarioConfiguration) => void }) {
  const [editing, setEditing] = useState<{ index: number | null; check: ScenarioCheck }>();
  const checks = (scenario.checks ?? []) as ScenarioCheck[];
  const rulesOn = evaluationSetting(scenario, "declared_rules").enabled;

  const conflicts = useConflicts(scenario);

  const startAdding = () => setEditing({ index: null, check: { name: "", kind: "allowed_values" } });
  const saveCheck = (check: ScenarioCheck) => {
    onChange(replaceCheck(scenario, editing?.index ?? null, check));
    setEditing(undefined);
  };

  return <div className="flex flex-col gap-4">
    <Card>
      <CardHeader>
        <CardTitle>Built-in evaluations</CardTitle>
        <CardDescription>Every run reports these and keeps its files. A failed evaluation that must pass marks the run Failed; any other failure marks it Needs review.</CardDescription>
      </CardHeader>
      <CardContent>
        <ul className="divide-y">
          {builtInsFor(scenario).map((evaluation) => {
            const setting = evaluationSetting(scenario, evaluation.key);
            const scope = evaluationScope(scenario, evaluation.key);
            return <li className="flex flex-col gap-2 py-3 first:pt-0 last:pb-0 sm:flex-row sm:items-start sm:justify-between sm:gap-6" key={evaluation.key}>
              <div className={`min-w-0 ${setting.enabled ? "" : "opacity-60"}`}>
                <p className="flex flex-wrap items-center gap-2 text-sm font-medium">
                  {evaluation.label}
                  {evaluation.needsSample && <Badge variant="outline">Needs a reference sample</Badge>}
                </p>
                <p className="mt-0.5 text-xs text-muted-foreground">{evaluation.summary}</p>
                {scope && <p className="mt-0.5 text-xs text-muted-foreground">{scope}</p>}
                {evaluation.key === "statistical_similarity" && setting.enabled && (
                  <label className="mt-2 flex items-center gap-2 text-xs">Passes at
                    <Input aria-label="Statistical similarity pass score" className="w-20" max={99} min={50} onChange={(event) => {
                      const percent = Number(event.target.value);
                      if (Number.isFinite(percent) && percent >= 50 && percent <= 99) onChange(withEvaluation(scenario, evaluation.key, { threshold: percent / 100 }));
                    }} type="number" value={Math.round(setting.threshold * 100)} />% similar
                  </label>
                )}
              </div>
              <div className="flex shrink-0 gap-4">
                <Toggle checked={setting.enabled} label="On" onChange={(enabled) => onChange(withEvaluation(scenario, evaluation.key, { enabled }))} />
                <Toggle checked={setting.enabled && setting.mustPass} disabled={!setting.enabled} label="Must pass" onChange={(mustPass) => onChange(withEvaluation(scenario, evaluation.key, { mustPass }))} />
              </div>
            </li>;
          })}
        </ul>
      </CardContent>
    </Card>

    <Card>
      <CardHeader>
        <CardTitle>Your checks</CardTitle>
        <CardDescription>Rules Syda checks against every generated row, under Declared rule checks.{rulesOn ? "" : " Declared rule checks is off, so these won't run."}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <div className="flex flex-col gap-1 rounded-xl border p-3">
          <Toggle checked={scenario.autoFix !== false} label="Auto-fix rows that break a check" onChange={(autoFix) => onChange({ ...scenario, autoFix })} />
          <p className="text-xs text-muted-foreground">While generating, rows that break one of these checks are generated again (at most twice) with the problem explained to the model. Adds a little model cost; the report says how many rows were fixed.</p>
        </div>
        {conflicts.length > 0 && (
          <div className="rounded-xl border border-warning/40 bg-warning/5 p-3 text-sm" role="status">
            <p className="font-medium text-warning">{conflicts.length === 1 ? "These checks can't all pass" : `${conflicts.length} conflicts: these checks can't all pass`}</p>
            <ul className="mt-1 flex list-disc flex-col gap-1 pl-4 text-xs">
              {conflicts.map((conflict) => <li key={conflict.message}>{conflict.message}</li>)}
            </ul>
            <p className="mt-1 text-xs text-muted-foreground">Change or delete one of them, or keep both if that's what you want to test.</p>
          </div>
        )}
        {!checks.length && !editing && <p className="text-sm text-muted-foreground">No checks yet. Add one, or ask in the chat, e.g. “add a check that discharge date is after admission”.</p>}
        <ul className="flex flex-col gap-2">
          {checks.map((check, index) => editing?.index === index
            ? <li key={`edit-${index}`}><CheckForm initial={editing.check} onCancel={() => setEditing(undefined)} onSave={saveCheck} others={checks.filter((_, other) => other !== index)} scenario={scenario} /></li>
            : <li className="flex flex-col gap-2 rounded-xl border p-3 sm:flex-row sm:items-center sm:justify-between" key={`${check.name}-${index}`}>
              <div className="min-w-0">
                <p className="break-words text-sm">{checkMeaning(scenario, check)}</p>
                <p className="mt-0.5 break-all text-xs text-muted-foreground">{CHECK_KINDS.find((item) => item.kind === (check.kind === "state_transition" ? "state_machine" : check.kind))?.label ?? check.kind} · {check.name}</p>
              </div>
              <div className="flex shrink-0 items-center gap-2">
                <Toggle checked={rulesOn && evaluationSetting(scenario, checkKey(check.name)).mustPass} disabled={!rulesOn} label="Must pass" onChange={(mustPass) => onChange(withEvaluation(scenario, checkKey(check.name), { mustPass }))} />
                <Button aria-label={`Edit check ${check.name}`} onClick={() => setEditing({ index, check })} size="icon-sm" type="button" variant="ghost"><HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={2} /></Button>
                <Button aria-label={`Delete check ${check.name}`} onClick={() => { onChange(replaceCheck(scenario, index, null)); setEditing(undefined); }} size="icon-sm" type="button" variant="ghost"><HugeiconsIcon icon={Delete02Icon} strokeWidth={2} /></Button>
              </div>
            </li>)}
        </ul>
        {editing?.index === null
          ? <CheckForm initial={editing.check} onCancel={() => setEditing(undefined)} onSave={saveCheck} others={checks} scenario={scenario} />
          : <Button className="w-fit" onClick={startAdding} size="sm" type="button" variant="outline"><HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} />Add check</Button>}
        {!!scenario.rules.length && <p className="text-xs text-muted-foreground">
          {scenario.rules.length} rule{scenario.rules.length === 1 ? "" : "s"} written in words (Rules tab) guide the AI but are not checked against rows. Add a check here to verify one.
        </p>}
        <ChecksJson onChange={onChange} scenario={scenario} />
      </CardContent>
    </Card>
    {hasDocuments(scenario) && <DocumentReviews onChange={onChange} scenario={scenario} />}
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
