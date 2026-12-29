import type { EvaluationSetting, GenerationJob, JobStats, ScenarioConfiguration } from "./studio-types";
import { statusHint } from "./http-errors.ts";

/** Runs from before must-pass evaluations withheld their files on any failed evaluation. */
export function beforeMustPass(stats: Pick<JobStats, "evaluationMetrics">): boolean {
  return stats.evaluationMetrics.every((metric) => metric.mustPass === undefined);
}

/** Failed evaluations that withheld this run's files. Only older runs did; runs now always keep them. */
export function withheldBy(stats: Pick<JobStats, "evaluationMetrics" | "filesKept">): JobStats["evaluationMetrics"] {
  if (stats.filesKept) return [];
  return stats.evaluationMetrics.filter((metric) => metric.status === "fail" && (metric.mustPass || beforeMustPass(stats)));
}

/** Failed evaluations that must pass: they mark the run Failed. */
export function failedMustPass(stats: Pick<JobStats, "evaluationMetrics">): JobStats["evaluationMetrics"] {
  return stats.evaluationMetrics.filter((metric) => metric.status === "fail" && metric.mustPass);
}

export interface BuiltInEvaluation {
  key: string;
  label: string;
  /** What people call it, as the chat shows it. */
  name: string;
  /** How it is evaluated, in one sentence. */
  summary: string;
  mustPassByDefault: boolean;
  /** Only runs when a reference sample is attached in the chat. */
  needsSample?: boolean;
  /** Only for scenarios that produce documents. */
  needsDocuments?: boolean;
  /** Only when the scenario has rules the AI reads in its documents. */
  needsReviews?: boolean;
}

/** The evaluations every run gets, in the order the editor lists them. Keys match the backend's. */
export const BUILT_IN_EVALUATIONS: BuiltInEvaluation[] = [
  { key: "referential_integrity", name: "Links between tables", label: "Referential integrity", mustPassByDefault: true,
    summary: "Every link between tables points at a row that exists." },
  { key: "scenario_coverage", name: "Scenario mix", label: "Scenario coverage", mustPassByDefault: true,
    summary: "Each path gets its planned number of instances and rows." },
  { key: "semantic_correctness", name: "Column settings", label: "Semantic correctness", mustPassByDefault: false,
    summary: "Values follow each column's settings: required, unique, allowed values, min and max." },
  { key: "causal_consistency", name: "Dates and statuses in order", label: "Causal consistency", mustPassByDefault: false,
    summary: "Dates happen in order and statuses change only in allowed ways, from your checks and the ones Syda works out from the workflow." },
  { key: "declared_rules", name: "Your checks", label: "Declared rule checks", mustPassByDefault: false,
    summary: "Runs every check listed under Your checks." },
  { key: "statistical_similarity", name: "Looks like your sample", label: "Statistical similarity", mustPassByDefault: false, needsSample: true,
    summary: "Compares the spread of values with a reference sample attached in the chat." },
  { key: "privacy_leakage", name: "No copied real rows", label: "Privacy: copies of real rows", mustPassByDefault: false, needsSample: true,
    summary: "Flags generated rows that copy a row of a reference sample attached in the chat." },
  { key: "document_completeness", name: "Documents complete", label: "Documents complete", mustPassByDefault: false, needsDocuments: true,
    summary: "Reads every rendered document: none may be empty, show unfilled placeholders or print a missing value as None or nan." },
  { key: "document_data", name: "Documents show their data", label: "Documents show their data", mustPassByDefault: false, needsDocuments: true,
    summary: "Checks that each document shows the values of the fields its template prints, from its own row." },
  { key: "document_review", name: "Documents read by AI", label: "Documents read by AI", mustPassByDefault: false, needsDocuments: true, needsReviews: true,
    summary: "The AI model reads a sample of documents after each run and checks them against your rules in words. One model call per document read." },
];

/** Whether the scenario renders documents (a table with a template). */
export function hasDocuments(scenario: Pick<ScenarioConfiguration, "schemas">): boolean {
  return Object.values(scenario.schemas ?? {}).some((schema) => Boolean((schema as Record<string, unknown>)?.__template__));
}

/** The built-in evaluations that apply to this scenario. */
export function builtInsFor(scenario: Pick<ScenarioConfiguration, "schemas" | "documentReviews">): BuiltInEvaluation[] {
  const documents = hasDocuments(scenario);
  const reviews = Boolean((scenario as ScenarioConfiguration).documentReviews?.length);
  return BUILT_IN_EVALUATIONS.filter((item) => (documents || !item.needsDocuments) && (reviews || !item.needsReviews));
}

export const DEFAULT_SIMILARITY_THRESHOLD = 0.8;

export const checkKey = (name: string) => `check:${name}`;

/** The scenario's choice for one evaluation or check, with the defaults filled in. */
export function evaluationSetting(scenario: ScenarioConfiguration, key: string) {
  const chosen = scenario.evaluations?.[key] ?? {};
  const builtIn = BUILT_IN_EVALUATIONS.find((item) => item.key === key);
  return {
    enabled: chosen.enabled ?? true,
    mustPass: chosen.mustPass ?? builtIn?.mustPassByDefault ?? false,
    threshold: chosen.threshold ?? DEFAULT_SIMILARITY_THRESHOLD,
  };
}

/** Change one setting. Settings back at their defaults are dropped, so saved scenarios stay small. */
export function withEvaluation(
  scenario: ScenarioConfiguration,
  key: string,
  change: EvaluationSetting,
): ScenarioConfiguration {
  const builtIn = BUILT_IN_EVALUATIONS.find((item) => item.key === key);
  const merged: EvaluationSetting = { ...scenario.evaluations?.[key], ...change };
  const kept: EvaluationSetting = {};
  if (merged.enabled === false) kept.enabled = false;
  if (merged.mustPass != null && merged.mustPass !== (builtIn?.mustPassByDefault ?? false)) kept.mustPass = merged.mustPass;
  if (merged.threshold != null && merged.threshold !== DEFAULT_SIMILARITY_THRESHOLD) kept.threshold = merged.threshold;
  if (merged.description) kept.description = merged.description;
  const evaluations = { ...scenario.evaluations };
  if (Object.keys(kept).length) evaluations[key] = kept;
  else delete evaluations[key];
  return { ...scenario, evaluations };
}

/** What a built-in evaluation will look at in this scenario, when that is worth saying. */
export function evaluationScope(scenario: ScenarioConfiguration, key: string): string | undefined {
  if (key === "referential_integrity") {
    const links = Object.entries(scenario.schemas ?? {}).flatMap(([table, schema]) =>
      Object.entries((schema.__foreign_keys__ ?? {}) as Record<string, unknown>)
        .map(([field, target]) => `${table}.${field} → ${String(target).split(".")[0]}`));
    if (!links.length) return "No links between tables yet.";
    return `${links.length} link${links.length === 1 ? "" : "s"}: ${links.slice(0, 3).join(", ")}${links.length > 3 ? ", …" : ""}`;
  }
  if (key === "scenario_coverage") {
    const paths = scenario.paths ?? [];
    if (!paths.length) return "One path: the full workflow.";
    const total = paths.reduce((sum, path) => sum + path.weight, 0) || 1;
    return paths.map((path) => `${path.name} ${Math.round((100 * path.weight) / total)}%`).join(", ");
  }
  if (key === "declared_rules") {
    const count = scenario.checks?.length ?? 0;
    return count ? `${count} check${count === 1 ? "" : "s"}.` : "No checks yet.";
  }
  return undefined;
}

// --- Your own checks --------------------------------------------------------

export type CheckKind = "allowed_values" | "temporal_order" | "absence_by_value" | "state_machine" | "state_transition" | "semantic_invariant" | "custom_rule" | "sum_matches";

export interface ScenarioCheck {
  name: string;
  kind: CheckKind;
  table?: string | null;
  field?: string | null;
  values?: unknown[];
  before?: string | null;
  after?: string | null;
  chain?: string[] | null;
  strict?: boolean;
  source?: string | null;
  value?: unknown;
  absent_table?: string | null;
  transitions?: Record<string, string[]> | null;
  condition?: string | null;
  assertion?: string | null;
  expression?: string | null;
  total?: string | null;
  parts?: string | null;
  aggregate?: "sum" | "count" | "min" | "max" | "avg" | null;
  where?: string | null;
  compare?: "==" | "<=" | ">=" | null;
  weight?: string | null;
  empty?: number | null;
  [other: string]: unknown;
}

/** The kinds a person can add, in plain words. state_transition is shown as state_machine. */
export const CHECK_KINDS: { kind: CheckKind; label: string; hint: string }[] = [
  { kind: "allowed_values", label: "Allowed values", hint: "A column only holds the values you list." },
  { kind: "temporal_order", label: "Date order", hint: "One date or time comes before another." },
  { kind: "absence_by_value", label: "No row when…", hint: "A table has no row when a column has a given value." },
  { kind: "state_machine", label: "Status changes", hint: "A status only moves to the next statuses you allow." },
  { kind: "semantic_invariant", label: "If … then …", hint: "When a condition holds, something else must hold too." },
  { kind: "sum_matches", label: "Total adds up", hint: "A total, count, lowest, highest or average of the rows linked to it." },
  { kind: "custom_rule", label: "Custom expression", hint: "An expression every row must satisfy." },
];

const list = (values: unknown[] | undefined) => (values ?? []).map((value) => String(value)).join(", ");

/** One check as a sentence, e.g. "Claim.submitted_on comes before Payment.paid_on". */
export function describeCheck(check: ScenarioCheck): string {
  switch (check.kind) {
    case "allowed_values":
      return `${check.table}.${check.field} is one of: ${list(check.values)}`;
    case "temporal_order":
      return check.chain?.length
        ? `${check.chain.join(" → ")} happen in this order`
        : `${check.before} comes ${check.strict ? "strictly " : ""}before ${check.after}`;
    case "absence_by_value":
      return `No ${check.absent_table} row when ${check.source} is ${String(check.value)}`;
    case "state_machine":
    case "state_transition": {
      const moves = Object.entries(check.transitions ?? {}).map(([from, to]) => `${from} → ${to.length ? to.join(" or ") : "(final)"}`);
      return `${check.table}.${check.field} changes only: ${moves.join("; ")}`;
    }
    case "semantic_invariant":
      return check.condition && check.assertion
        ? `In ${check.table}, if ${humanizeExpression(check.condition)}, then ${humanizeExpression(check.assertion)}`
        : `In ${check.table}, ${humanizeExpression(check.expression ?? "")}`;
    case "custom_rule":
      return `In ${check.table}, ${humanizeExpression(check.expression ?? "")}`;
    case "sum_matches": {
      const relation = check.compare === "<=" ? "is at most" : check.compare === ">=" ? "is at least" : "is";
      const rows = `its ${check.parts?.split(".")[0]} rows${check.where ? ` where ${check.where}` : ""}`;
      if (check.aggregate === "count") {
        const counted = check.parts?.includes(".") ? ` with a ${check.parts.split(".")[1]}` : "";
        return `${check.total} ${relation} the number of ${rows}${counted}`;
      }
      const word = ({ min: "lowest", max: "highest", avg: "average" } as Record<string, string>)[check.aggregate ?? ""] ?? "sum";
      const weighted = check.weight && check.aggregate === "avg" ? ` weighted by ${check.weight}` : "";
      const none = check.empty != null ? ` (${check.empty} when there are none)` : "";
      return `${check.total} ${relation} the ${word} of ${check.parts}${weighted} over ${rows}${none}`;
    }
    default:
      return check.name;
  }
}

/** What a check still needs before it can be saved; mirrors the backend's rules. */
export function checkProblem(check: ScenarioCheck, others: ScenarioCheck[] = []): string | undefined {
  if (!check.name.trim()) return "Give the check a name.";
  if (others.some((other) => other.name === check.name)) return "Another check already has this name.";
  const isRef = (ref?: string | null) => Boolean(ref && ref.includes("."));
  switch (check.kind) {
    case "allowed_values":
      return check.table && check.field && check.values?.length ? undefined : "Pick a table and column, and list at least one value.";
    case "temporal_order":
      return isRef(check.before) && isRef(check.after) ? undefined : "Pick the earlier and the later date.";
    case "absence_by_value":
      return isRef(check.source) && check.absent_table && check.value !== undefined && check.value !== ""
        ? undefined : "Pick the column, its value and the table that has no row.";
    case "state_machine":
    case "state_transition":
      return check.table && check.field && Object.keys(check.transitions ?? {}).length
        ? undefined : "Pick the status column and list the allowed changes.";
    case "semantic_invariant":
      return check.table && (check.expression || (check.condition && check.assertion))
        ? undefined : "Pick a table and write the condition and what must hold.";
    case "custom_rule":
      return check.table && check.expression ? undefined : "Pick a table and write the expression.";
    case "sum_matches":
      return (isRef(check.total) || Boolean(splitTotal(check.total ?? ""))) && (isRef(check.parts) || (check.aggregate === "count" && check.parts))
        ? undefined : "Pick the total and the column it adds up.";
    default:
      return "Pick a kind of check.";
  }
}

/** "a -> b, c" lines to a transitions map, and back. */
export function parseTransitions(text: string): Record<string, string[]> {
  const transitions: Record<string, string[]> = {};
  for (const line of text.split("\n")) {
    const [from, to = ""] = line.split(/->|→/);
    if (!from?.trim()) continue;
    transitions[from.trim()] = to.split(",").map((state) => state.trim()).filter(Boolean);
  }
  return transitions;
}

export function formatTransitions(transitions: Record<string, string[]> | null | undefined): string {
  return Object.entries(transitions ?? {}).map(([from, to]) => `${from} -> ${to.join(", ")}`).join("\n");
}

/** Save, rename or delete a check and keep its must-pass setting with it. */
export function replaceCheck(
  scenario: ScenarioConfiguration,
  index: number | null,
  next: ScenarioCheck | null,
): ScenarioConfiguration {
  const checks = [...((scenario.checks ?? []) as ScenarioCheck[])];
  const previous = index === null ? undefined : checks[index];
  if (index === null) {
    if (next) checks.push(next);
  } else if (next) checks[index] = next;
  else checks.splice(index, 1);
  const evaluations = { ...scenario.evaluations };
  if (previous) {
    const setting = evaluations[checkKey(previous.name)];
    delete evaluations[checkKey(previous.name)];
    if (setting && next) {
      // Its plain-words meaning described the old fields; keep it only if the fields are unchanged.
      const sameRule = JSON.stringify({ ...previous, name: "" }) === JSON.stringify({ ...next, name: "" });
      const { description, ...rest } = setting;
      const kept = sameRule && description ? { ...rest, description } : rest;
      if (Object.keys(kept).length) evaluations[checkKey(next.name)] = kept;
    }
  }
  return { ...scenario, checks, evaluations };
}

/** A readable, unique snake_case name for a new check. */
export function suggestCheckName(check: ScenarioCheck, others: ScenarioCheck[]): string {
  const words = describeCheck(check).replace(/^In \w+, /, "").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  // Cut long names at a word, not mid-word.
  const base = (words.length <= 40 ? words : words.slice(0, 41).replace(/_[^_]*$/, "")) || "check";
  let name = base;
  for (let n = 2; others.some((other) => other.name === name); n += 1) name = `${base}_${n}`;
  return name;
}

export type EvaluationMode = "off" | "report" | "must_pass";

/** A check's meaning in plain words, when it has one, else its sentence. */
export function checkMeaning(scenario: ScenarioConfiguration, check: ScenarioCheck): string {
  return scenario.evaluations?.[checkKey(check.name)]?.description || describeCheck(check);
}

export function evaluationMode(scenario: ScenarioConfiguration, key: string): EvaluationMode {
  const setting = evaluationSetting(scenario, key);
  return !setting.enabled ? "off" : setting.mustPass ? "must_pass" : "report";
}

export interface TestItem { key: string; label: string; mode: EvaluationMode; builtIn: boolean; needsSample?: boolean }

/** What a scenario tests on every run, for the chat card: built-ins and checks with their mode. */
export function scenarioTests(scenario: ScenarioConfiguration) {
  const checksOn = evaluationSetting(scenario, "declared_rules").enabled;
  const checks = (scenario.checks ?? []) as ScenarioCheck[];
  const items: TestItem[] = [
    ...checks.map((check) => ({
      key: checkKey(check.name), label: checkMeaning(scenario, check), builtIn: false,
      mode: checksOn ? (evaluationSetting(scenario, checkKey(check.name)).mustPass ? "must_pass" : "report") : "off",
    } as TestItem)),
    ...(scenario.documentReviews ?? []).map((review) => ({
      key: checkKey(review.name), builtIn: false,
      label: `Read by AI: ${review.rule} (${review.sample ?? 10} ${review.table} documents per run)`,
      mode: evaluationSetting(scenario, "document_review").enabled
        ? (evaluationSetting(scenario, checkKey(review.name)).mustPass ? "must_pass" : "report") : "off",
    } as TestItem)),
    ...builtInsFor(scenario).filter((item) => item.key !== "declared_rules" && item.key !== "document_review").map((item) => ({
      key: item.key, label: item.name, builtIn: true, needsSample: item.needsSample, mode: evaluationMode(scenario, item.key),
    })),
  ];
  return {
    items,
    checkCount: checks.length + (scenario.documentReviews?.length ?? 0),
    builtInCount: builtInsFor(scenario).filter((item) => item.key !== "declared_rules" && item.key !== "document_review").length,
    mustPassCount: items.filter((item) => item.mode === "must_pass").length,
    offCount: items.filter((item) => item.mode === "off").length,
  };
}

/** The scenario as it was before the chat's evaluation changes: its checks and evaluation settings. */
export function undoEvaluationChanges(
  scenario: ScenarioConfiguration,
  before: { checks?: unknown[]; evaluations?: Record<string, EvaluationSetting>; documentReviews?: unknown[] },
): ScenarioConfiguration {
  return {
    ...scenario,
    checks: (before.checks ?? []) as ScenarioConfiguration["checks"],
    evaluations: before.evaluations ?? {},
    ...(before.documentReviews ? { documentReviews: before.documentReviews as ScenarioConfiguration["documentReviews"] } : {}),
  };
}

/** Run a scenario's current tests on a finished run's saved files. Nothing is generated. */
export async function retestRun(
  jobId: string,
  scenario: Pick<ScenarioConfiguration, "checks" | "evaluations">,
  fetchImpl: typeof fetch = fetch,
): Promise<GenerationJob> {
  const response = await fetchImpl(`/api/jobs/${encodeURIComponent(jobId)}/retest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ checks: scenario.checks ?? [], evaluations: scenario.evaluations ?? {} }),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => undefined) as { detail?: unknown } | undefined;
    throw new Error(typeof body?.detail === "string" ? body.detail : `Could not re-test this run. ${statusHint(response.status)}`);
  }
  return await response.json() as GenerationJob;
}

/** A failed must-pass metric in words; for checks, the checks' names. */
export function mustPassLabel(metric: { key: string; label: string; detail?: string }): string {
  const marker = " Must pass and failed: ";
  if ((metric.key === "declared_rules" || metric.key === "document_review") && metric.detail?.includes(marker)) {
    return `check ${metric.detail.split(marker)[1].replace(/\.$/, "")}`;
  }
  return metric.label;
}

// --- Building checks from plain choices: conditions, ranges, status changes, suggestions ---

export type Operator = "is" | "is_not" | "over" | "under" | "at_least" | "at_most" | "empty" | "filled";

export const OPERATORS: { value: Operator; label: string; needsValue: boolean }[] = [
  { value: "is", label: "is", needsValue: true },
  { value: "is_not", label: "is not", needsValue: true },
  { value: "over", label: "is over", needsValue: true },
  { value: "under", label: "is under", needsValue: true },
  { value: "at_least", label: "is at least", needsValue: true },
  { value: "at_most", label: "is at most", needsValue: true },
  { value: "empty", label: "is empty", needsValue: false },
  { value: "filled", label: "is filled in", needsValue: false },
];

export interface Condition { column: string; operator: Operator; value: string }

const isNumber = (text: string) => /^-?\d+(\.\d+)?$/.test(text.trim());
const literal = (text: string) => {
  const value = text.trim();
  if (isNumber(value)) return value;
  if (/^(true|false)$/i.test(value)) return value.toLowerCase() === "true" ? "True" : "False";
  return `'${value.replace(/\\/g, "\\\\").replace(/'/g, "\\'")}'`;
};

/** One condition as an expression the engine evaluates, e.g. status == 'paid'. */
export function conditionExpression({ column, operator, value }: Condition): string {
  switch (operator) {
    case "is": return `${column} == ${literal(value)}`;
    case "is_not": return `${column} != ${literal(value)}`;
    case "over": return `${column} > ${literal(value)}`;
    case "under": return `${column} < ${literal(value)}`;
    case "at_least": return `${column} >= ${literal(value)}`;
    case "at_most": return `${column} <= ${literal(value)}`;
    case "empty": return `${column} is None`;
    case "filled": return `${column} is not None`;
  }
}

export function conditionWords({ column, operator, value }: Condition): string {
  const words = OPERATORS.find((item) => item.value === operator)?.label ?? operator;
  return `${column.replaceAll("_", " ")} ${words}${OPERATORS.find((item) => item.value === operator)?.needsValue ? ` ${value.trim()}` : ""}`;
}

/** Conditions joined with and / or. */
export function conditionsExpression(conditions: Condition[], join: "and" | "or" = "and"): string {
  const parts = conditions.filter((item) => item.column).map(conditionExpression);
  return parts.length > 1 ? parts.map((part) => `(${part})`).join(` ${join} `) : parts[0] ?? "";
}

/** "A number stays in a range" as a check on one table. */
export function rangeCheck(table: string, column: string, min: string, max: string, others: ScenarioCheck[]): ScenarioCheck {
  const parts = [min.trim() && `${column} >= ${min.trim()}`, max.trim() && `${column} <= ${max.trim()}`].filter(Boolean);
  const check: ScenarioCheck = { name: "", kind: "custom_rule", table, expression: parts.join(" and ") };
  return { ...check, name: suggestCheckName({ ...check, expression: `${column} range` }, others) };
}

export function rangeWords(table: string, column: string, min: string, max: string): string {
  const name = `${table} ${column.replaceAll("_", " ")}`;
  if (min.trim() && max.trim()) return `${name} is between ${min.trim()} and ${max.trim()}`;
  return min.trim() ? `${name} is at least ${min.trim()}` : `${name} is at most ${max.trim()}`;
}

/** Status changes as rows: [["submitted", "approved"], ...] -> {submitted: ["approved"]}. */
export function transitionsFromRows(rows: [string, string][]): Record<string, string[]> {
  const transitions: Record<string, string[]> = {};
  for (const [from, to] of rows) {
    const start = from.trim();
    if (!start) continue;
    transitions[start] = transitions[start] ?? [];
    if (to.trim() && !transitions[start].includes(to.trim())) transitions[start].push(to.trim());
  }
  return transitions;
}

export function rowsFromTransitions(transitions?: Record<string, string[]> | null): [string, string][] {
  const rows = Object.entries(transitions ?? {}).flatMap(([from, to]) => to.length ? to.map((next) => [from, next] as [string, string]) : [[from, ""] as [string, string]]);
  return rows.length ? rows : [["", ""]];
}

type Field = string | { type?: string; constraints?: { enum?: unknown[] }; enum?: unknown[] };
const fieldType = (field: Field) => typeof field === "string" ? field : field?.type ?? "";
const fieldEnum = (field: Field) => typeof field === "string" ? undefined : (field?.enum ?? field?.constraints?.enum);

export function columnsOf(scenario: ScenarioConfiguration, table: string, types?: string[]): string[] {
  const schema = (scenario.schemas ?? {})[table] ?? {};
  return Object.entries(schema)
    .filter(([name, field]) => !name.startsWith("__") && (!types || types.includes(fieldType(field as Field))))
    .map(([name]) => name);
}

/** Values a column is known to take: its allowed values and the values paths set. */
export function knownValues(scenario: ScenarioConfiguration, table: string, column: string): string[] {
  const field = ((scenario.schemas ?? {})[table] ?? {})[column] as Field | undefined;
  const values = new Set((field ? fieldEnum(field) ?? [] : []).map(String));
  for (const path of scenario.paths ?? []) {
    const value = (path.overrides as Record<string, Record<string, unknown>> | undefined)?.[table]?.[column];
    for (const item of Array.isArray(value) ? value : [value]) if (item !== undefined && item !== null) values.add(String(item));
  }
  return [...values];
}

const NUMBERS = ["integer", "int", "float", "number", "decimal", "numeric"];
const WHOLE = ["integer", "int"];
const WORDS_OF_A_TOTAL = /^(total|amount|amt|sum|grand|overall|line|item|unit|number|of)$/;

/** The tables a table links to: its declared foreign keys. */
function parentsOf(scenario: ScenarioConfiguration, table: string): string[] {
  const schema = ((scenario.schemas ?? {})[table] ?? {}) as Record<string, unknown>;
  const declared = Object.values((schema.__foreign_keys__ ?? {}) as Record<string, unknown>);
  const inline = Object.values(schema).map((field) => (field as { references?: unknown } | null)?.references);
  const names = [...declared, ...inline].map((target) => Array.isArray(target) ? String(target[0])
    : typeof target === "string" ? target.split(".")[0]
      : target && typeof target === "object" ? String((target as { schema?: unknown }).schema ?? "") : "");
  return [...new Set(names)].filter((name) => name && name !== table && (scenario.schemas ?? {})[name]);
}

/**
 * What a total of a linked table could add up: a number column ("ClaimLine.billed_amount" for "Claim.total_billed"),
 * or a whole-number column times a decimal one ("OrderItem.quantity * OrderItem.unit_price") for rows without an amount.
 */
export function partsFor(scenario: ScenarioConfiguration, total: string): string[] {
  const [parent] = total.split(".");
  return Object.keys(scenario.schemas ?? {})
    .filter((table) => !((scenario.schemas ?? {})[table] as Record<string, unknown>)?.__template__ && parentsOf(scenario, table).includes(parent))
    .flatMap((table) => [
      ...numberColumns(scenario, table).map((column) => `${table}.${column}`),
      ...productsOf(scenario, table),
    ]);
}

/** "Table.count * Table.price" for each whole-number column and decimal column of a table. */
function productsOf(scenario: ScenarioConfiguration, table: string): string[] {
  const numbers = numberColumns(scenario, table);
  const whole = columnsOf(scenario, table, WHOLE).filter((column) => numbers.includes(column));
  const decimal = numbers.filter((column) => !whole.includes(column));
  return whole.flatMap((count) => decimal.map((price) => `${table}.${count} * ${table}.${price}`));
}

/** Number columns that aren't keys. */
export function numberColumns(scenario: ScenarioConfiguration, table: string): string[] {
  const links = Object.keys((((scenario.schemas ?? {})[table] ?? {}) as { __foreign_keys__?: object }).__foreign_keys__ ?? {});
  return columnsOf(scenario, table, NUMBERS).filter((column) => !/(^|_)id$/i.test(column) && !links.includes(column));
}

/** Totals a table's own name suggests: total_billed over ClaimLine.billed_amount, order total over item line_total. */
function suggestedSums(scenario: ScenarioConfiguration, parent: string): [string, string][] {
  const words = (column: string) => column.toLowerCase().split("_").filter((word) => !WORDS_OF_A_TOTAL.test(word));
  const details = (table: string) => new RegExp(`^${parent.replace(/s$/i, "")}s?_?(line|item|lineitem|line_item|detail|entry|entrie)s?$`, "i").test(table);
  return numberColumns(scenario, parent).filter((column) => /(^|_)(sub)?total(_|$)/i.test(column) && !/(count|qty|quantity)/i.test(column)).flatMap((column) => {
    const parts = partsFor(scenario, `${parent}.${column}`).filter((ref) => details(ref.split(".")[0]));
    const wanted = words(column);
    const match = parts.filter((ref) => {
      const name = ref.split(".")[1];
      const has = words(name);
      return /(amount|total|amt|billed|allowed|paid|charge)/i.test(name) && has.length === wanted.length && wanted.every((word) => has.includes(word));
    });
    if (match.length === 1) return [[`${parent}.${column}`, match[0]] as [string, string]];
    // Rows without an amount of their own: the one linked table with exactly one count times one price.
    if (match.length) return [];
    const linked = [...new Set(partsFor(scenario, `${parent}.${column}`).map((ref) => ref.split(".")[0]))]
      .map((table) => productsOf(scenario, table)).filter((products) => products.length === 1);
    return linked.length === 1 ? [[`${parent}.${column}`, linked[0][0]] as [string, string]] : [];
  });
}

const PAIRS: [RegExp, RegExp][] = [
  [/start/, /end/], [/from/, /to$/], [/admi(t|ssion)/, /discharge/], [/created/, /updated/],
  [/issue/, /due/], [/order/, /ship/], [/ship/, /deliver/], [/submit/, /(decision|approv|review)/], [/birth|dob/, /death/],
];

export interface Suggestion { check: ScenarioCheck; meaning: string }

/** A few checks the scenario's own tables suggest, without any AI. */
export function suggestChecks(scenario: ScenarioConfiguration, limit = 3): Suggestion[] {
  const checks = (scenario.checks ?? []) as ScenarioCheck[];
  const keyOf = (check: ScenarioCheck) => JSON.stringify([check.kind, check.table, check.field, check.before, check.after, check.total]);
  const taken = new Set(checks.map(keyOf));
  const suggestions: Suggestion[] = [];
  const add = (check: ScenarioCheck, meaning: string) => {
    const key = keyOf(check);
    if (taken.has(key)) return;
    taken.add(key);
    suggestions.push({ check: { ...check, name: suggestCheckName(check, [...checks, ...suggestions.map((item) => item.check)]) }, meaning });
  };
  for (const table of Object.keys(scenario.schemas ?? {})) {
    for (const [total, parts] of suggestedSums(scenario, table)) {
      add({ name: "", kind: "sum_matches", total, parts }, sumWords(total, parts));
    }
  }
  for (const table of Object.keys(scenario.schemas ?? {})) {
    if ((scenario.schemas?.[table] as Record<string, unknown>)?.__template__) continue;
    const dates = columnsOf(scenario, table, ["date", "datetime"]);
    for (const [first, second] of PAIRS) {
      const before = dates.find((column) => first.test(column));
      const after = dates.find((column) => second.test(column) && column !== before);
      if (before && after) add({ name: "", kind: "temporal_order", before: `${table}.${before}`, after: `${table}.${after}` },
        `${table} ${before.replaceAll("_", " ")} comes before ${after.replaceAll("_", " ")}`);
    }
    for (const column of columnsOf(scenario, table)) {
      const values = knownValues(scenario, table, column);
      const hasCheck = checks.some((check) => check.kind === "allowed_values" && check.table === table && check.field === column);
      const yesNo = values.every((value) => /^(true|false)$/i.test(value)) || ["boolean", "bool"].includes(fieldType(((scenario.schemas ?? {})[table] ?? {})[column] as Field));
      if (values.length >= 2 && values.length <= 8 && !hasCheck && !yesNo) {
        add({ name: "", kind: "allowed_values", table, field: column, values },
          `${table} ${column.replaceAll("_", " ")} is ${values.slice(0, -1).join(", ")} or ${values.at(-1)}`);
      }
    }
  }
  return suggestions.slice(0, limit);
}

/** "Claim total billed is the sum of its ClaimLine billed amount". */
/** "Account.balance - Account.opening" → ["Account.balance", "-", "Account.opening"]: a total that also counts another of the parent's columns. */
export function splitTotal(total: string): [string, "+" | "-", string] | undefined {
  const match = /^\s*([A-Za-z_]\w*)\.(\w+)\s*([+-])\s*([A-Za-z_]\w*)\.(\w+)\s*$/.exec(total);
  if (!match || match[1] !== match[4] || match[2] === match[5]) return undefined;
  return [`${match[1]}.${match[2]}`, match[3] as "+" | "-", `${match[1]}.${match[5]}`];
}

/** The total a check stores: a column, or that column plus or minus another column of the same row. */
export function rollupTotal(column: string, sign: "" | "+" | "-", other: string): string {
  return sign && other && other !== column && other.split(".")[0] === column.split(".")[0] ? `${column} ${sign} ${other}` : column;
}

export function sumWords(total: string, parts: string, check?: Pick<ScenarioCheck, "aggregate" | "where" | "compare" | "weight" | "empty">): string {
  const [table] = parts.split(".");
  const formula = /[\s*/+\-()]/.test(parts.trim());
  const shown = formula
    ? `${table} ${parts.replaceAll(`${table}.`, "").replaceAll("*", "×").replaceAll("_", " ")}`
    : parts.replace(".", " ").replaceAll("_", " ");
  const relation = check?.compare === "<=" ? "is at most" : check?.compare === ">=" ? "is at least" : "is";
  const where = check?.where ? ` where ${humanizeExpression(check.where.replaceAll(`${table}.`, ""))}` : "";
  const word = ({ count: "number", min: "lowest", max: "highest", avg: "average" } as Record<string, string>)[check?.aggregate ?? ""] ?? "sum";
  const weighted = check?.weight && check.aggregate === "avg" ? ` weighted by ${check.weight.replace(`${table}.`, "").replaceAll("_", " ")}` : "";
  const of = check?.aggregate === "count" ? `of its ${table} rows${where}` : `of its ${shown}${weighted}${where}`;
  const none = check?.empty != null ? ` (${check.empty} when there are none)` : "";
  const split = splitTotal(total);
  const named = split
    ? `${split[0].replace(".", " ").replaceAll("_", " ")} ${split[1] === "-" ? "minus" : "plus"} ${split[2].split(".")[1].replaceAll("_", " ")}`
    : total.replace(".", " ").replaceAll("_", " ");
  return `${named} ${relation} the ${word} ${of}${none}`;
}

/** Add a check with its meaning in words and its must-pass choice. */
export function addCheck(scenario: ScenarioConfiguration, check: ScenarioCheck, meaning: string, mustPass = false): ScenarioConfiguration {
  const checks = [...((scenario.checks ?? []) as ScenarioCheck[])];
  const index = checks.findIndex((item) => item.name === check.name);
  if (index >= 0) checks[index] = check; else checks.push(check);
  const setting = { ...(meaning.trim() && meaning.trim() !== describeCheck(check) ? { description: meaning.trim() } : {}), ...(mustPass ? { mustPass: true } : {}) };
  const evaluations = { ...scenario.evaluations };
  if (Object.keys(setting).length) evaluations[checkKey(check.name)] = setting; else delete evaluations[checkKey(check.name)];
  return { ...scenario, checks: checks as ScenarioConfiguration["checks"], evaluations };
}

/** A simple expression read aloud: "status == 'paid' and amount > 0" -> "status is paid and amount is over 0". */
export function humanizeExpression(expression: string): string {
  return expression
    .replace(/\s+is\s+not\s+None\b/gi, " is filled in")
    .replace(/\s+is\s+None\b/gi, " is empty")
    .replace(/\s*==\s*True\b/g, " is true").replace(/\s*==\s*False\b/g, " is false")
    .replace(/\s*!=\s*/g, " is not ").replace(/\s*==\s*/g, " is ")
    .replace(/\s*>=\s*/g, " is at least ").replace(/\s*<=\s*/g, " is at most ")
    .replace(/\s*>\s*/g, " is over ").replace(/\s*<\s*/g, " is under ")
    .replace(/'([^']*)'|"([^"]*)"/g, (_, single, double) => single ?? double)
    .replace(/\b([a-z]+)_([a-z_]+)\b/g, (word) => word.replaceAll("_", " "))
    .replace(/\s+/g, " ").trim();
}

/** The check as the engine reads it, for "Show as formula". */
export function checkFormula(check: ScenarioCheck): string {
  switch (check.kind) {
    case "allowed_values": return `${check.table}.${check.field} in [${(check.values ?? []).map((value) => JSON.stringify(value)).join(", ")}]`;
    case "temporal_order": return (check.chain?.length ? check.chain : [check.before, check.after]).join(check.strict ? " < " : " <= ");
    case "absence_by_value": return `if ${check.source} == ${JSON.stringify(check.value)}: no rows in ${check.absent_table}`;
    case "state_machine": case "state_transition":
      return `${check.table}.${check.field}: ${Object.entries(check.transitions ?? {}).map(([from, to]) => `${from} -> ${to.join(" | ") || "(final)"}`).join("; ")}`;
    case "semantic_invariant": return check.condition && check.assertion ? `${check.table}: if ${check.condition}: ${check.assertion}` : `${check.table}: ${check.expression}`;
    case "custom_rule": return `${check.table}: ${check.expression}`;
    case "sum_matches":
      return `${check.total} ${check.compare ?? "=="} ${check.aggregate ?? "sum"}(${check.parts}${check.weight ? `, weight=${check.weight}` : ""})${check.where ? ` where ${check.where}` : ""}`;
    default: return JSON.stringify(check);
  }
}
