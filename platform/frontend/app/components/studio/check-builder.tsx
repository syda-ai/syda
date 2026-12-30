import { useEffect, useState } from "react";

import { Button } from "~/components/ui/button";
import { Input } from "~/components/ui/input";
import { Spinner } from "~/components/ui/spinner";
import {
  OPERATORS, columnsOf, conditionWords, conditionsExpression, knownValues, numberColumns, partsFor, rangeCheck, rangeWords,
  rowsFromTransitions, sumWords, transitionsFromRows, type Condition, type Operator,
} from "~/lib/evaluations";
import { checkProblem, describeCheck, rollupTotal, splitTotal, suggestCheckName, type ScenarioCheck } from "~/lib/evaluations";
import type { DocumentReview, ScenarioConfiguration } from "~/lib/studio-types";
import { statusHint } from "~/lib/http-errors";

const selectClass = "h-10 w-full min-w-0 rounded-xl border bg-background px-3 text-sm";

export type BuiltCheck = { check: ScenarioCheck; meaning: string };

/** Where "try it on your last run" sends the checks. */
export type TryRun = (checks: ScenarioCheck[]) => Promise<{ name: string; tested: number; failing: number; examples: string[] }[]>;

const KINDS = [
  { id: "values", title: "A column only has certain values", example: "Status is active or inactive", badge: "A·B" },
  { id: "dates", title: "One date comes before another", example: "Date of birth is before coverage start", badge: "1→2" },
  { id: "range", title: "A number stays in a range", example: "Premium is between 50 and 2,000", badge: "5–9" },
  { id: "sum", title: "A total adds up", example: "Order total is the sum of its items", badge: "Σ" },
  { id: "if", title: "If one thing is true, so is another", example: "If the plan is Gold, the premium is over 500", badge: "If" },
  { id: "status", title: "A status changes only in set ways", example: "Active can become inactive, never back", badge: "↻" },
  { id: "absent", title: "Some cases have no rows in a table", example: "Denied claims have no payment", badge: "∅" },
] as const;
type KindId = (typeof KINDS)[number]["id"] | "formula";

function Select({ label, value, options, onChange, placeholder = "Choose…", labels }: {
  label: string; value: string; options: string[]; onChange: (next: string) => void; placeholder?: string | null;
  labels?: Record<string, string>;
}) {
  return <label className="flex min-w-0 flex-col gap-1 text-xs font-medium">{label}
    <select className={selectClass} onChange={(event) => onChange(event.target.value)} value={value}>
      {placeholder !== null && <option value="">{placeholder}</option>}
      {options.map((option) => <option key={option} value={option}>{labels?.[option] ?? option.replaceAll("_", " ")}</option>)}
    </select>
  </label>;
}

function ConditionRow({ scenario, table, condition, onChange, onRemove }: {
  scenario: ScenarioConfiguration; table: string; condition: Condition; onChange: (next: Condition) => void; onRemove?: () => void;
}) {
  const needsValue = OPERATORS.find((item) => item.value === condition.operator)?.needsValue ?? true;
  const values = condition.column ? knownValues(scenario, table, condition.column) : [];
  const listId = `values-${table}-${condition.column}`;
  return <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-2 sm:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)_minmax(0,1fr)_auto]">
    <Select label="Column" onChange={(column) => onChange({ ...condition, column })} options={columnsOf(scenario, table)} value={condition.column} />
    <label className="flex min-w-0 flex-col gap-1 text-xs font-medium">Is
      <select className={selectClass} onChange={(event) => onChange({ ...condition, operator: event.target.value as Operator })} value={condition.operator}>
        {OPERATORS.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
      </select>
    </label>
    {needsValue ? <label className="flex min-w-0 flex-col gap-1 text-xs font-medium">Value
      <Input list={listId} onChange={(event) => onChange({ ...condition, value: event.target.value })} value={condition.value} />
      <datalist id={listId}>{values.map((value) => <option key={value} value={value} />)}</datalist>
    </label> : <span />}
    {onRemove ? <Button aria-label="Remove condition" className="self-end" onClick={onRemove} size="sm" type="button" variant="ghost">×</Button> : <span className="hidden sm:block" />}
  </div>;
}

/** Step 2: fill in the blanks for one kind of check. Every choice is a dropdown of the scenario's own tables and columns. */
const AGGREGATE_LABELS: Record<string, string> = { sum: "Sum", count: "Number of rows", min: "Lowest", max: "Highest", avg: "Average" };
const COMPARE_LABELS: Record<string, string> = { "==": "Equal to", "<=": "At most", ">=": "At least" };
const ADJUST_LABELS: Record<string, string> = { "": "Just this column", "-": "Minus another of its columns", "+": "Plus another of its columns" };

function KindForm({ scenario, kind, others, initial, onBuilt }: {
  scenario: ScenarioConfiguration; kind: KindId; others: ScenarioCheck[]; initial?: ScenarioCheck;
  onBuilt: (built: BuiltCheck | undefined) => void;
}) {
  const tables = Object.keys(scenario.schemas ?? {}).filter((table) => !(scenario.schemas?.[table] as Record<string, unknown>)?.__template__);
  const dateRefs = tables.flatMap((table) => columnsOf(scenario, table, ["date", "datetime"]).map((column) => `${table}.${column}`));
  // Keys are numbers too, but a range on an id is never what anyone means.
  const numberRefs = tables.flatMap((table) => columnsOf(scenario, table, ["integer", "float", "number", "decimal"])
    .filter((column) => !/(^|_)id$/i.test(column)).map((column) => `${table}.${column}`));
  const totalRefs = tables.flatMap((table) => numberColumns(scenario, table).map((column) => `${table}.${column}`))
    .filter((ref) => partsFor(scenario, ref).length > 0);
  // A count picks the linked table; the others pick a number or formula of it.
  const rollupParts = (total: string, aggregate: string) => {
    const parts = total ? partsFor(scenario, total) : [];
    return aggregate === "count" ? [...new Set(parts.map((part) => part.split(".")[0]))] : parts;
  };
  const allRefs = tables.flatMap((table) => columnsOf(scenario, table).map((column) => `${table}.${column}`));
  const [state, setState] = useState(() => ({
    field: initial?.table && initial.field ? `${initial.table}.${initial.field}` : "",
    values: (initial?.values ?? []).map(String),
    valueDraft: "",
    before: initial?.before ?? "", after: initial?.after ?? "", strict: Boolean(initial?.strict),
    number: "", min: "", max: "",
    table: initial?.table ?? tables[0] ?? "",
    when: [{ column: "", operator: "is" as Operator, value: "" }] as Condition[],
    then: [{ column: "", operator: "is" as Operator, value: "" }] as Condition[],
    rows: rowsFromTransitions(initial?.transitions),
    source: initial?.source ?? "", sourceValue: initial?.value == null ? "" : String(initial.value), absent: initial?.absent_table ?? "",
    expression: initial?.expression ?? "",
    total: splitTotal(initial?.total ?? "")?.[0] ?? initial?.total ?? "", parts: initial?.parts ?? "",
    adjustSign: (splitTotal(initial?.total ?? "")?.[1] ?? "") as "" | "+" | "-", adjustBy: splitTotal(initial?.total ?? "")?.[2] ?? "",
    weight: initial?.weight ?? "", empty: initial?.empty == null ? "" : String(initial.empty),
    aggregate: (initial?.aggregate as string | undefined) ?? "sum", where: (initial?.where as string | undefined) ?? "",
    compare: (initial?.compare as string | undefined) ?? "==",
  }));
  const set = (change: Partial<typeof state>) => setState((current) => ({ ...current, ...change }));
  // Columns that can join the total (balance minus opening balance), and a weighted average's weights.
  const totalTable = state.total.split(".")[0];
  const siblingNumbers = state.total ? numberColumns(scenario, totalTable).map((column) => `${totalTable}.${column}`).filter((ref) => ref !== state.total) : [];
  const partsTable = state.parts.split(".")[0];
  const weightRefs = state.parts ? numberColumns(scenario, partsTable).map((column) => `${partsTable}.${column}`).filter((ref) => ref !== state.parts) : [];

  const build = (): BuiltCheck | undefined => {
    const named = (check: ScenarioCheck): ScenarioCheck => ({ ...check, name: initial?.name || suggestCheckName(check, others) });
    const [fieldTable, fieldColumn] = state.field.split(".");
    switch (kind) {
      case "values": {
        if (!fieldColumn || !state.values.length) return undefined;
        const check = named({ name: "", kind: "allowed_values", table: fieldTable, field: fieldColumn, values: state.values });
        return { check, meaning: `${fieldTable} ${fieldColumn.replaceAll("_", " ")} is ${state.values.length > 1 ? `${state.values.slice(0, -1).join(", ")} or ${state.values.at(-1)}` : state.values[0]}` };
      }
      case "dates": {
        if (!state.before || !state.after || state.before === state.after) return undefined;
        const check = named({ name: "", kind: "temporal_order", before: state.before, after: state.after, strict: state.strict });
        return { check, meaning: `${state.before.replace(".", " ").replaceAll("_", " ")} comes ${state.strict ? "before" : "on or before"} ${state.after.replace(".", " ").replaceAll("_", " ")}` };
      }
      case "range": {
        const [table, column] = state.number.split(".");
        if (!column || (!state.min.trim() && !state.max.trim())) return undefined;
        return { check: initial ? { ...rangeCheck(table, column, state.min, state.max, others), name: initial.name } : rangeCheck(table, column, state.min, state.max, others), meaning: rangeWords(table, column, state.min, state.max) };
      }
      case "if": {
        const condition = conditionsExpression(state.when);
        const assertion = conditionsExpression(state.then);
        if (!state.table || !condition || !assertion) return undefined;
        const check = named({ name: "", kind: "semantic_invariant", table: state.table, condition, assertion });
        return { check, meaning: `In ${state.table}, if ${state.when.filter((item) => item.column).map(conditionWords).join(" and ")}, then ${state.then.filter((item) => item.column).map(conditionWords).join(" and ")}` };
      }
      case "status": {
        const transitions = transitionsFromRows(state.rows);
        if (!fieldColumn || !Object.keys(transitions).length) return undefined;
        const check = named({ name: "", kind: "state_machine", table: fieldTable, field: fieldColumn, transitions });
        return { check, meaning: `${fieldTable} ${fieldColumn.replaceAll("_", " ")} changes only: ${state.rows.filter(([from]) => from.trim()).map(([from, to]) => to.trim() ? `${from} → ${to}` : `${from} (final)`).join(", ")}` };
      }
      case "absent": {
        if (!state.source || !state.absent || !state.sourceValue.trim()) return undefined;
        const check = named({ name: "", kind: "absence_by_value", source: state.source, value: state.sourceValue.trim(), absent_table: state.absent });
        return { check, meaning: `When ${state.source.replace(".", " ").replaceAll("_", " ")} is ${state.sourceValue.trim()}, there are no ${state.absent} rows` };
      }
      case "sum": {
        if (!state.total || !state.parts) return undefined;
        const empty = Number(state.empty);
        const check = named({
          name: "", kind: "sum_matches", total: rollupTotal(state.total, state.adjustSign, state.adjustBy), parts: state.parts,
          ...(state.aggregate === "avg" && state.weight ? { weight: state.weight } : {}),
          ...(["min", "max", "avg"].includes(state.aggregate) && state.empty.trim() && Number.isFinite(empty) ? { empty } : {}),
          ...(state.aggregate !== "sum" ? { aggregate: state.aggregate as ScenarioCheck["aggregate"] } : {}),
          ...(state.where.trim() ? { where: state.where.trim() } : {}),
          ...(state.compare !== "==" ? { compare: state.compare as ScenarioCheck["compare"] } : {}),
        });
        return { check, meaning: sumWords(check.total ?? state.total, state.parts, check) };
      }
      case "formula": {
        if (!state.table || !state.expression.trim()) return undefined;
        const check = named({ name: "", kind: "custom_rule", table: state.table, expression: state.expression.trim() });
        return { check, meaning: describeCheck(check) };
      }
    }
  };
  const built = build();
  const builtKey = JSON.stringify(built ?? null);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => onBuilt(built), [builtKey]);

  const statusValues = (() => { const [t, c] = state.field.split("."); return t && c ? knownValues(scenario, t, c) : []; })();

  return <div className="flex flex-col gap-3">
    {kind === "values" && <>
      <Select label="Column" onChange={(field) => { const [t, c] = field.split("."); set({ field, values: t && c && !state.values.length ? knownValues(scenario, t, c) : state.values }); }} options={allRefs} value={state.field} />
      <div className="flex flex-col gap-1 text-xs font-medium">Can only be
        <div className="flex flex-wrap items-center gap-1.5">
          {state.values.map((value) => <span className="inline-flex items-center gap-1 rounded-full bg-foreground py-1 pl-3 pr-1 text-xs text-background" key={value}>{value}
            <button aria-label={`Remove ${value}`} className="size-6 rounded-full" onClick={() => set({ values: state.values.filter((item) => item !== value) })} type="button">×</button></span>)}
          <Input aria-label="Add a value" className="h-8 w-36" onChange={(event) => set({ valueDraft: event.target.value })} onKeyDown={(event) => {
            if ((event.key === "Enter" || event.key === ",") && state.valueDraft.trim()) {
              event.preventDefault();
              if (!state.values.includes(state.valueDraft.trim())) set({ values: [...state.values, state.valueDraft.trim()], valueDraft: "" });
            }
          }} placeholder="+ add value, Enter" value={state.valueDraft} />
        </div>
      </div>
    </>}
    {kind === "dates" && <>
      <Select label="This date" onChange={(before) => set({ before })} options={dateRefs} value={state.before} />
      <label className="flex items-center gap-2 text-xs"><input checked={state.strict} className="size-4 accent-[var(--link)]" onChange={(event) => set({ strict: event.target.checked })} type="checkbox" />Never on the same day</label>
      <Select label="Comes before this date" onChange={(after) => set({ after })} options={dateRefs} value={state.after} />
      {!dateRefs.length && <p className="text-xs text-muted-foreground">This scenario has no date columns.</p>}
    </>}
    {kind === "range" && <>
      <Select label="Number column" onChange={(number) => set({ number })} options={numberRefs} value={state.number} />
      <div className="flex flex-wrap items-end gap-2 text-xs font-medium">
        <label className="flex flex-col gap-1">At least<Input className="w-28" inputMode="decimal" onChange={(event) => set({ min: event.target.value })} value={state.min} /></label>
        <label className="flex flex-col gap-1">At most<Input className="w-28" inputMode="decimal" onChange={(event) => set({ max: event.target.value })} value={state.max} /></label>
      </div>
      <p className="text-xs text-muted-foreground">Leave one side empty for "at least" or "at most".</p>
    </>}
    {kind === "sum" && <>
      <Select label="Total" onChange={(total) => set({ total, adjustBy: "", parts: rollupParts(total, state.aggregate).includes(state.parts) ? state.parts : "" })} options={totalRefs.includes(state.total) || !state.total ? totalRefs : [state.total, ...totalRefs]} value={state.total} />
      {state.total && siblingNumbers.length > 0 && <div className="grid gap-2 sm:grid-cols-2">
        <Select label="Taking into account (optional)" labels={ADJUST_LABELS} onChange={(adjustSign) => set({ adjustSign: adjustSign as "" | "+" | "-" })} options={Object.keys(ADJUST_LABELS)} placeholder={null} value={state.adjustSign} />
        {state.adjustSign && <Select label="Its column" onChange={(adjustBy) => set({ adjustBy })} options={siblingNumbers} value={state.adjustBy} />}
      </div>}
      <div className="grid gap-2 sm:grid-cols-2">
        <Select label="Is" labels={COMPARE_LABELS} onChange={(compare) => set({ compare })} options={Object.keys(COMPARE_LABELS)} placeholder={null} value={state.compare} />
        <Select label="Of the linked rows" labels={AGGREGATE_LABELS} onChange={(aggregate) => set({ aggregate, parts: rollupParts(state.total, aggregate).includes(state.parts) ? state.parts : "" })} options={Object.keys(AGGREGATE_LABELS)} placeholder={null} value={state.aggregate} />
      </div>
      <Select label={state.aggregate === "count" ? "Rows counted" : "Of"} onChange={(parts) => set({ parts, weight: "" })} options={state.total ? rollupParts(state.total, state.aggregate) : []} placeholder={state.total ? "Choose…" : "Pick the total first"} value={state.parts} />
      {state.aggregate === "avg" && state.parts && <Select label="Weighted by (optional)" onChange={(weight) => set({ weight })} options={weightRefs} placeholder="Each row counts the same" value={state.weight} />}
      {["min", "max", "avg"].includes(state.aggregate) && <label className="flex flex-col gap-1 text-xs font-medium">When there are no linked rows (optional)
        <Input className="w-40" inputMode="decimal" onChange={(event) => set({ empty: event.target.value })} placeholder="leave empty" value={state.empty} />
      </label>}
      <label className="flex flex-col gap-1 text-xs font-medium">Only rows where (optional)
        <Input onChange={(event) => set({ where: event.target.value })} placeholder="status != 'denied'" value={state.where} />
      </label>
      {!totalRefs.length && <p className="text-xs text-muted-foreground">This needs two linked tables with number columns, such as orders and their items.</p>}
      <p className="text-xs text-muted-foreground">New runs make the total match its rows. A total set by a path stays, and its rows are adjusted instead (when they add up a single column).</p>
    </>}
    {(kind === "if" || kind === "formula") && <Select label="Table" onChange={(table) => set({ table })} options={tables} value={state.table} />}
    {kind === "if" && state.table && <>
      <p className="text-xs font-semibold tracking-wide text-link">WHEN</p>
      {state.when.map((condition, index) => <ConditionRow condition={condition} key={`w${index}`} onChange={(next) => set({ when: state.when.map((item, i) => i === index ? next : item) })} onRemove={state.when.length > 1 ? () => set({ when: state.when.filter((_, i) => i !== index) }) : undefined} scenario={scenario} table={state.table} />)}
      <Button className="w-fit" onClick={() => set({ when: [...state.when, { column: "", operator: "is", value: "" }] })} size="sm" type="button" variant="ghost">+ and another condition</Button>
      <p className="text-xs font-semibold tracking-wide text-link">THEN</p>
      {state.then.map((condition, index) => <ConditionRow condition={condition} key={`t${index}`} onChange={(next) => set({ then: state.then.map((item, i) => i === index ? next : item) })} onRemove={state.then.length > 1 ? () => set({ then: state.then.filter((_, i) => i !== index) }) : undefined} scenario={scenario} table={state.table} />)}
      <Button className="w-fit" onClick={() => set({ then: [...state.then, { column: "", operator: "is", value: "" }] })} size="sm" type="button" variant="ghost">+ and another</Button>
    </>}
    {kind === "status" && <>
      <Select label="Status column" onChange={(field) => set({ field })} options={allRefs} value={state.field} />
      <p className="text-xs font-medium">Allowed changes</p>
      {state.rows.map(([from, to], index) => <div className="flex items-end gap-2" key={index}>
        <label className="flex min-w-0 flex-1 flex-col gap-1 text-xs">From<Input list="status-values" onChange={(event) => set({ rows: state.rows.map((row, i) => i === index ? [event.target.value, row[1]] : row) })} value={from} /></label>
        <span aria-hidden className="pb-2">→</span>
        <label className="flex min-w-0 flex-1 flex-col gap-1 text-xs">To (empty = final)<Input list="status-values" onChange={(event) => set({ rows: state.rows.map((row, i) => i === index ? [row[0], event.target.value] : row) })} value={to} /></label>
        <Button aria-label="Remove change" onClick={() => set({ rows: state.rows.length > 1 ? state.rows.filter((_, i) => i !== index) : [["", ""]] })} size="sm" type="button" variant="ghost">×</Button>
      </div>)}
      <datalist id="status-values">{statusValues.map((value) => <option key={value} value={value} />)}</datalist>
      <Button className="w-fit" onClick={() => set({ rows: [...state.rows, ["", ""]] })} size="sm" type="button" variant="ghost">+ add a change</Button>
    </>}
    {kind === "absent" && <>
      <Select label="When this column" onChange={(source) => set({ source })} options={allRefs} value={state.source} />
      <label className="flex flex-col gap-1 text-xs font-medium">Is
        <Input list="absent-values" onChange={(event) => set({ sourceValue: event.target.value })} value={state.sourceValue} />
        <datalist id="absent-values">{(() => { const [t, c] = state.source.split("."); return t && c ? knownValues(scenario, t, c) : []; })().map((value) => <option key={value} value={value} />)}</datalist>
      </label>
      <Select label="There are no rows in" onChange={(absent) => set({ absent })} options={tables} value={state.absent} />
    </>}
    {kind === "formula" && state.table && <>
      <label className="flex flex-col gap-1 text-xs font-medium">Each row must make this true
        <textarea className="min-h-24 rounded-xl border bg-background p-3 font-mono text-sm" onChange={(event) => set({ expression: event.target.value })} placeholder="amount > 0 and status != 'void'" value={state.expression} />
      </label>
      <div className="flex flex-wrap gap-1.5">
        {[...columnsOf(scenario, state.table), "and", "or", "not", "==", "!=", ">", "<", "is None", "in [ ]"].map((token) => (
          <button className="min-h-8 rounded-lg border px-2 font-mono text-xs" key={token} onClick={() => set({ expression: `${state.expression}${state.expression && !state.expression.endsWith(" ") ? " " : ""}${token}` })} type="button">{token}</button>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">Tap a name to insert it. Columns of linked tables are written Table.column. SQL words like AND and IS NULL work too.</p>
    </>}
  </div>;
}

function kindOf(check: ScenarioCheck): KindId {
  switch (check.kind) {
    case "allowed_values": return "values";
    case "temporal_order": return "dates";
    case "semantic_invariant": return check.condition ? "if" : "formula";
    case "state_machine": case "state_transition": return "status";
    case "absence_by_value": return "absent";
    case "sum_matches": return "sum";
    default: return "formula";
  }
}

/** Add a check step by step: pick what to check, then fill in the blanks. Optionally try it on the last run. */
export function StepByStep({ scenario, others, initial, tryRun, onSave, onCancel }: {
  scenario: ScenarioConfiguration; others: ScenarioCheck[]; initial?: ScenarioCheck; tryRun?: TryRun;
  onSave: (built: BuiltCheck, mustPass: boolean) => void; onCancel: () => void;
}) {
  const [kind, setKind] = useState<KindId | undefined>(initial ? kindOf(initial) : undefined);
  const [built, setBuilt] = useState<BuiltCheck>();
  const [mustPass, setMustPass] = useState(false);
  const [trial, setTrial] = useState<{ busy?: boolean; text?: string; examples?: string[]; error?: string }>({});
  const problem = built ? checkProblem(built.check, others) : undefined;

  if (!kind) {
    return <div className="flex flex-col gap-3">
      <p className="text-xs font-semibold tracking-wide text-muted-foreground">STEP 1 OF 2 · WHAT SHOULD THE DATA ALWAYS FOLLOW?</p>
      <div className="grid gap-2 sm:grid-cols-2">
        {KINDS.map((item) => <button className="flex items-start gap-3 rounded-xl border bg-background p-3 text-left hover:border-ring" key={item.id} onClick={() => setKind(item.id)} type="button">
          <span aria-hidden className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-selected text-xs font-bold text-success">{item.badge}</span>
          <span className="flex flex-col gap-0.5"><span className="text-sm font-medium">{item.title}</span><span className="text-xs text-muted-foreground">e.g. {item.example}</span></span>
        </button>)}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button className="text-xs text-link underline" onClick={() => setKind("formula")} type="button">Something else? Write a formula (advanced)</button>
        <Button onClick={onCancel} size="sm" type="button" variant="outline">Cancel</Button>
      </div>
    </div>;
  }

  const runTrial = async () => {
    if (!built || !tryRun) return;
    setTrial({ busy: true });
    try {
      const [result] = await tryRun([built.check]);
      setTrial(result
        ? { text: `${(result.tested - result.failing).toLocaleString()} of ${result.tested.toLocaleString()} rows pass on your last run`, examples: result.examples }
        : { error: "Nothing to try it on." });
    } catch (cause) {
      setTrial({ error: cause instanceof Error ? cause.message : "Could not try it." });
    }
  };

  return <div className="flex flex-col gap-3">
    <div className="flex items-center justify-between gap-2">
      <p className="text-xs font-semibold tracking-wide text-muted-foreground">STEP 2 OF 2 · {(KINDS.find((item) => item.id === kind)?.title ?? "Write a formula").toUpperCase()}</p>
      {!initial && <button className="text-xs text-link underline" onClick={() => { setKind(undefined); setBuilt(undefined); setTrial({}); }} type="button">Change</button>}
    </div>
    <KindForm initial={initial} kind={kind} onBuilt={(next) => setBuilt((current) => JSON.stringify(current) === JSON.stringify(next) ? current : next)} others={others} scenario={scenario} />
    {built && <div className="flex flex-col gap-1 rounded-xl bg-selected p-3">
      <span className="text-[11px] font-semibold tracking-wide text-success">YOUR CHECK READS</span>
      <span className="text-sm">{built.meaning}</span>
      {tryRun && <div className="flex flex-wrap items-center gap-2 pt-1">
        <Button disabled={trial.busy} onClick={() => void runTrial()} size="sm" type="button" variant="outline">{trial.busy ? <Spinner data-icon="inline-start" /> : null}Try on last run</Button>
        {trial.text && <span className="text-xs">{trial.text}</span>}
        {trial.error && <span className="text-xs text-destructive">{trial.error}</span>}
      </div>}
      {!!trial.examples?.length && <ul className="list-disc pl-4 text-xs text-muted-foreground">{trial.examples.map((example) => <li key={example}>{example}</li>)}</ul>}
    </div>}
    <label className="flex min-h-11 items-center gap-3 text-sm">
      <input checked={mustPass} className="size-5 accent-[var(--link)]" onChange={(event) => setMustPass(event.target.checked)} type="checkbox" />
      <span className="flex flex-col"><span className="font-medium">Must pass</span><span className="text-xs text-muted-foreground">The run is marked Failed if any row breaks it.</span></span>
    </label>
    {problem && built && <p className="text-xs text-destructive" role="alert">{problem}</p>}
    <div className="flex flex-wrap justify-end gap-2">
      <Button onClick={onCancel} size="sm" type="button" variant="outline">Cancel</Button>
      <Button disabled={!built || Boolean(problem)} onClick={() => built && onSave(built, mustPass)} size="sm" type="button">{initial ? "Save check" : "Add check"}</Button>
    </div>
  </div>;
}

type Drafted = { status: "check" | "document_review" | "unclear"; meaning: string; check?: ScenarioCheck | null; review_table?: string | null; suggestions: string[] };

/** Describe a rule in words; the AI model turns it into a check to confirm. */
export function InWords({ scenario, tryRun, onAdd, onAddReview }: {
  scenario: ScenarioConfiguration; tryRun?: TryRun;
  onAdd: (built: BuiltCheck, mustPass: boolean) => void; onAddReview: (review: DocumentReview, mustPass: boolean) => void;
}) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [drafted, setDrafted] = useState<Drafted>();
  const [error, setError] = useState<string>();
  const [mustPass, setMustPass] = useState(false);
  const [trial, setTrial] = useState<string>();

  const draft = async (words = text) => {
    if (words.trim().length < 3) return;
    setBusy(true); setError(undefined); setDrafted(undefined); setTrial(undefined);
    try {
      const response = await fetch("/api/agent/evaluations/draft-check", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scenario, text: words }),
      });
      const body = await response.json().catch(() => undefined) as (Drafted & { detail?: string }) | undefined;
      if (!response.ok || !body) throw new Error(typeof body?.detail === "string" ? body.detail : `Could not turn that into a check. ${statusHint(response.status)}`);
      setDrafted(body);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not turn that into a check.");
    } finally {
      setBusy(false);
    }
  };
  const add = () => {
    if (drafted?.status === "check" && drafted.check) onAdd({ check: drafted.check, meaning: drafted.meaning }, mustPass);
    if (drafted?.status === "document_review" && drafted.review_table) {
      const name = drafted.meaning.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 40) || "document_rule";
      onAddReview({ name, table: drafted.review_table, rule: drafted.meaning, sample: 10 }, mustPass);
    }
    setText(""); setDrafted(undefined); setMustPass(false); setTrial(undefined);
  };

  return <div className="flex flex-col gap-2">
    <label className="text-xs font-medium" htmlFor="check-in-words">Describe a rule the data must follow</label>
    <div className="flex gap-2">
      <Input className="h-11 min-w-0 flex-1" id="check-in-words" onChange={(event) => setText(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); void draft(); } }} placeholder="e.g. a member is born before they enroll" value={text} />
      <Button className="h-11" disabled={busy || text.trim().length < 3} onClick={() => void draft()} type="button">{busy ? <Spinner /> : "Check"}</Button>
    </div>
    <p className="text-[11px] text-muted-foreground">Uses one short AI model call. Nothing is added until you confirm.</p>
    {error && <p className="text-xs text-destructive" role="alert">{error}</p>}
    {drafted?.status === "unclear" && <div className="flex flex-col gap-2 rounded-xl border border-warning/40 bg-warning/5 p-3 text-sm">
      <p className="font-medium text-warning">{drafted.meaning || "That can't be tested as it is. Did you mean one of these?"}</p>
      {drafted.suggestions.map((suggestion) => <button className="min-h-10 rounded-lg border bg-background px-3 py-2 text-left text-sm" key={suggestion} onClick={() => { setText(suggestion); void draft(suggestion); }} type="button">{suggestion}</button>)}
      <p className="text-xs text-muted-foreground">Tip: name a column and a limit, like "premium is under 2,000".</p>
    </div>}
    {(drafted?.status === "check" || drafted?.status === "document_review") && <div className="flex flex-col gap-2 rounded-xl bg-selected p-3">
      <span className="text-[11px] font-semibold tracking-wide text-success">{drafted.status === "check" ? "WE'LL CHECK" : "THE AI WILL READ DOCUMENTS AND CHECK"}</span>
      <span className="text-sm">{drafted.meaning}</span>
      {drafted.status === "document_review" && <span className="text-xs text-muted-foreground">Reads 10 {drafted.review_table} documents per run: one model call each.</span>}
      {drafted.status === "check" && tryRun && drafted.check && <div className="flex flex-wrap items-center gap-2">
        <Button onClick={() => void tryRun([drafted.check as ScenarioCheck]).then(([result]) => setTrial(result ? `${(result.tested - result.failing).toLocaleString()} of ${result.tested.toLocaleString()} rows pass on your last run` : "Nothing to try it on.")).catch((cause: unknown) => setTrial(cause instanceof Error ? cause.message : "Could not try it."))} size="sm" type="button" variant="outline">Try on last run</Button>
        {trial && <span className="text-xs">{trial}</span>}
      </div>}
      <label className="flex min-h-11 items-center gap-3 text-sm">
        <input checked={mustPass} className="size-5 accent-[var(--link)]" onChange={(event) => setMustPass(event.target.checked)} type="checkbox" />
        <span className="flex flex-col"><span className="font-medium">Must pass</span><span className="text-xs text-muted-foreground">The run is marked Failed if it fails.</span></span>
      </label>
      <div className="flex flex-wrap gap-2">
        <Button onClick={add} size="sm" type="button">Add check</Button>
        <Button onClick={() => setDrafted(undefined)} size="sm" type="button" variant="outline">Not quite, reword</Button>
      </div>
    </div>}
  </div>;
}
