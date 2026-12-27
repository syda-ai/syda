import type { RowRange, ScenarioConfiguration } from "~/lib/studio-types";

/** "order_items" → "order items", "PolicyHolder" → "policy holder". */
function words(name: string) {
  return name.replace(/[_-]+/g, " ").replace(/([a-z0-9])([A-Z])/g, "$1 $2").trim().toLowerCase();
}

function plural(noun: string) {
  if (/s$/.test(noun)) return noun;
  if (/[^aeiou]y$/.test(noun)) return `${noun.slice(0, -1)}ies`;
  if (/(x|ch|sh)$/.test(noun)) return `${noun}es`;
  return `${noun}s`;
}

function singular(noun: string) {
  if (/ies$/.test(noun)) return `${noun.slice(0, -3)}y`;
  if (/(x|ch|sh)es$/.test(noun)) return noun.slice(0, -2);
  if (/[^s]s$/.test(noun)) return noun.slice(0, -1);
  return noun;
}

/**
 * What one scenario instance is, named after the workflow's first table:
 * a "customers → orders" scenario makes customers, each with its own linked rows.
 */
export function instanceNoun(scenario: Pick<ScenarioConfiguration, "workflow">) {
  const first = scenario.workflow?.[0]?.trim();
  if (!first) return { one: "instance", many: "instances" };
  const name = words(first);
  return { one: singular(name), many: plural(name) };
}

/** A table name for sentences: "order_items" → "order items". */
export function tableWords(table: string) {
  return words(table);
}

/** One row of a table, in words: "order_items" → "order item". */
export function rowNoun(table: string) {
  return singular(words(table));
}

type Schemas = NonNullable<ScenarioConfiguration["schemas"]>;
type Paths = NonNullable<ScenarioConfiguration["paths"]>;

function linkTarget(target: unknown): string | undefined {
  if (typeof target === "string" && target.includes(".")) return target.split(".")[0];
  if (Array.isArray(target) && target.length === 2) return String(target[0]);
  if (target && typeof target === "object") {
    const value = target as Record<string, unknown>;
    if ("schema" in value && "field" in value) return String(value.schema);
    if (value.references != null) return linkTarget(value.references);
  }
  return undefined;
}

/** Tables this table links to (its foreign keys). */
export function parentTables(schema: Schemas[string] | undefined): string[] {
  if (!schema) return [];
  const parents = new Set<string>();
  for (const target of Object.values((schema.__foreign_keys__ ?? {}) as Record<string, unknown>)) {
    const table = linkTarget(target);
    if (table) parents.add(table);
  }
  for (const [field, definition] of Object.entries(schema)) {
    if (field.startsWith("__") || !definition || typeof definition !== "object") continue;
    const table = linkTarget((definition as Record<string, unknown>).references);
    if (table) parents.add(table);
  }
  return [...parents];
}

/**
 * For each table without its own row range, the table it follows (one row per row of it),
 * or undefined for one row per instance. Mirrors how the backend builds the workflow steps.
 */
export function followedTables(scenario: Pick<ScenarioConfiguration, "workflow" | "schemas" | "rowsPerInstance" | "paths" | "sharedTables">): Record<string, string | undefined> {
  const schemas = scenario.schemas ?? {};
  const shared = scenario.sharedTables ?? {};
  const ordered = scenario.workflow.filter((table) => table in schemas && !(table in shared));
  ordered.push(...Object.keys(schemas).filter((table) => !ordered.includes(table) && !(table in shared)));
  const pathRepeating = new Set((scenario.paths ?? []).flatMap((path) =>
    Object.entries((path as { rowsPerInstance?: Record<string, { min: number; max?: number | null }> }).rowsPerInstance ?? {})
      .filter(([, range]) => Math.max(range.min, range.max ?? 0) > 1).map(([table]) => table)));
  const repeating = new Set<string>();
  const follows: Record<string, string | undefined> = {};
  ordered.forEach((table, index) => {
    const range = scenario.rowsPerInstance?.[table];
    if (range) {
      if (Math.max(range.min, range.max ?? 0) > 1) repeating.add(table);
      return;
    }
    if (pathRepeating.has(table)) { repeating.add(table); return; }
    const parents = new Set(parentTables(schemas[table]));
    const parent = ordered.slice(0, index).reverse().find((earlier) => parents.has(earlier) && repeating.has(earlier));
    follows[table] = parent;
    if (parent) repeating.add(table);
  });
  return follows;
}

/** Each path's share of instances in whole percent, adding up to 100 (largest remainders). */
export function pathShares(paths: Pick<Paths[number], "weight">[]): number[] {
  const total = paths.reduce((sum, path) => sum + (path.weight > 0 ? path.weight : 0), 0);
  if (!total) return paths.map(() => 0);
  const raw = paths.map((path) => (100 * Math.max(0, path.weight)) / total);
  const shares = raw.map(Math.floor);
  const order = raw.map((value, index) => [value - Math.floor(value), index] as const).sort((a, b) => b[0] - a[0]);
  for (let left = 100 - shares.reduce((sum, value) => sum + value, 0), at = 0; left > 0; left -= 1, at += 1) shares[order[at % order.length][1]] += 1;
  return shares;
}

/** Path overrides as short phrases: {"Claim": {"status": "denied"}} → ["Claim status is denied"]. */
export function overrideWords(overrides: Paths[number]["overrides"] | undefined): string[] {
  return Object.entries(overrides ?? {}).flatMap(([step, fields]) =>
    Object.entries(fields ?? {}).map(([field, value]) =>
      `${tableWords(step)} ${tableWords(field)} is ${value === null ? "empty" : Array.isArray(value) ? oneOf(value.map(String)) : typeof value === "object" ? JSON.stringify(value) : String(value)}`));
}

/** ["paid", "shipped", "delivered"] → "paid, shipped or delivered": a list override gives each row one of them. */
function oneOf(values: string[]): string {
  return values.length < 2 ? values.join("") : `${values.slice(0, -1).join(", ")} or ${values[values.length - 1]}`;
}

/** Rows a table gets when it is first made shared. */
export const DEFAULT_SHARED_ROWS = 100;

type SharedScenario = Pick<ScenarioConfiguration, "workflow" | "schemas" | "rowsPerInstance" | "paths" | "sharedTables">;

/** A step can become shared when it isn't the first step and links only to shared tables. */
export function canBeShared(scenario: SharedScenario, table: string): boolean {
  const shared = scenario.sharedTables ?? {};
  return scenario.workflow.indexOf(table) > 0
    && parentTables(scenario.schemas?.[table]).every((parent) => parent in shared);
}

/** Tables whose rows pick from this shared table, e.g. products → ["order_items"]. */
export function pickedBy(scenario: Pick<ScenarioConfiguration, "schemas">, table: string): string[] {
  return Object.entries(scenario.schemas ?? {})
    .filter(([name, schema]) => name !== table && parentTables(schema).includes(table))
    .map(([name]) => name);
}

/** Make a workflow step a shared table: out of the workflow, the paths and the row ranges. */
export function makeShared<T extends SharedScenario>(scenario: T, table: string, rows = DEFAULT_SHARED_ROWS): T {
  const ranges = { ...scenario.rowsPerInstance };
  delete ranges[table];
  const paths = scenario.paths?.map((path) => {
    const overrides = { ...path.overrides };
    delete overrides[table];
    const counted = (path as { rowsPerInstance?: Record<string, RowRange> }).rowsPerInstance;
    const pathRanges = counted ? { ...counted } : undefined;
    if (pathRanges) delete pathRanges[table];
    return { ...path, steps: path.steps.filter((step) => step !== table), overrides, ...(pathRanges ? { rowsPerInstance: pathRanges } : {}) };
  });
  return {
    ...scenario,
    workflow: scenario.workflow.filter((step) => step !== table),
    rowsPerInstance: ranges,
    ...(paths ? { paths } : {}),
    sharedTables: { ...scenario.sharedTables, [table]: rows },
  };
}

/** Make a shared table a workflow step again, just before the first step that links to it. */
export function makePerInstance<T extends SharedScenario>(scenario: T, table: string): T {
  const shared = { ...scenario.sharedTables };
  delete shared[table];
  const children = new Set(pickedBy(scenario, table));
  const at = scenario.workflow.findIndex((step, index) => index > 0 && children.has(step));
  const workflow = [...scenario.workflow];
  workflow.splice(at === -1 ? workflow.length : at, 0, table);
  const paths = scenario.paths?.map((path) => ({
    ...path,
    // Every path goes through it, in workflow order.
    steps: workflow.filter((step) => step === table || path.steps.includes(step)),
  }));
  return { ...scenario, workflow, ...(paths ? { paths } : {}), sharedTables: shared };
}
