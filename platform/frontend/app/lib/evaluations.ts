import type { EvaluationSetting, JobStats, ScenarioConfiguration } from "./studio-types";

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
  /** How it is evaluated, in one sentence. */
  summary: string;
  mustPassByDefault: boolean;
  /** Only runs when a reference sample is attached in the chat. */
  needsSample?: boolean;
}

/** The evaluations every run gets, in the order the editor lists them. Keys match the backend's. */
export const BUILT_IN_EVALUATIONS: BuiltInEvaluation[] = [
  { key: "referential_integrity", label: "Referential integrity", mustPassByDefault: true,
    summary: "Every link between tables points at a row that exists." },
  { key: "scenario_coverage", label: "Scenario coverage", mustPassByDefault: true,
    summary: "Each path gets its planned number of instances and rows." },
  { key: "semantic_correctness", label: "Semantic correctness", mustPassByDefault: false,
    summary: "Values follow each column's settings: required, unique, allowed values, min and max." },
  { key: "causal_consistency", label: "Causal consistency", mustPassByDefault: false,
    summary: "Dates happen in order and statuses change only in allowed ways, from your checks and the ones Syda works out from the workflow." },
  { key: "declared_rules", label: "Declared rule checks", mustPassByDefault: false,
    summary: "Runs every check listed under Your checks." },
  { key: "statistical_similarity", label: "Statistical similarity", mustPassByDefault: false, needsSample: true,
    summary: "Compares the spread of values with a reference sample attached in the chat." },
  { key: "privacy_leakage", label: "Privacy: copies of real rows", mustPassByDefault: false, needsSample: true,
    summary: "Flags generated rows that copy a row of a reference sample attached in the chat." },
];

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

export type CheckKind = "allowed_values" | "temporal_order" | "absence_by_value" | "state_machine" | "state_transition" | "semantic_invariant" | "custom_rule";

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
  [other: string]: unknown;
}

/** The kinds a person can add, in plain words. state_transition is shown as state_machine. */
export const CHECK_KINDS: { kind: CheckKind; label: string; hint: string }[] = [
  { kind: "allowed_values", label: "Allowed values", hint: "A column only holds the values you list." },
  { kind: "temporal_order", label: "Date order", hint: "One date or time comes before another." },
  { kind: "absence_by_value", label: "No row when…", hint: "A table has no row when a column has a given value." },
  { kind: "state_machine", label: "Status changes", hint: "A status only moves to the next statuses you allow." },
  { kind: "semantic_invariant", label: "If … then …", hint: "When a condition holds, something else must hold too." },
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
        ? `${check.table}: if ${check.condition} then ${check.assertion}`
        : `${check.table}: ${check.expression} always holds`;
    case "custom_rule":
      return `${check.table}: ${check.expression}`;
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
  if (previous && previous.name !== next?.name) {
    const setting = evaluations[checkKey(previous.name)];
    delete evaluations[checkKey(previous.name)];
    if (setting && next) evaluations[checkKey(next.name)] = setting;
  }
  return { ...scenario, checks, evaluations };
}

/** A readable, unique snake_case name for a new check. */
export function suggestCheckName(check: ScenarioCheck, others: ScenarioCheck[]): string {
  const words = describeCheck(check).toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  // Cut long names at a word, not mid-word.
  const base = (words.length <= 40 ? words : words.slice(0, 41).replace(/_[^_]*$/, "")) || "check";
  let name = base;
  for (let n = 2; others.some((other) => other.name === name); n += 1) name = `${base}_${n}`;
  return name;
}
