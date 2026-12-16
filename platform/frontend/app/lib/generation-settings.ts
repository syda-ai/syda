import type { GenerationMethod, GenerationSettings, ScenarioConfiguration } from "./studio-types";

export const DEFAULT_THRESHOLD = 500;
export const DEFAULT_ROWS_PER_CALL = 50;

export const METHODS: { value: GenerationMethod; label: string; description: string }[] = [
  {
    value: "auto",
    label: "Automatic",
    description: "The AI writes the rows of small tables itself. For big tables it writes code once and the code makes the rows: faster and cheaper.",
  },
  {
    value: "direct",
    label: "AI writes every row",
    description: "Every row comes from the AI. Slowest and most expensive for big tables, but every value is written with its row in mind.",
  },
  {
    value: "codegen",
    label: "AI writes code",
    description: "For every table, the AI writes code that makes the rows. Codes, numbers and dates come from the code; free text such as notes is still written by the AI.",
  },
];

/** The scenario with these generation settings; settings back at their defaults are dropped. */
export function withGeneration(scenario: ScenarioConfiguration, patch: Partial<GenerationSettings>): ScenarioConfiguration {
  const merged: GenerationSettings = { ...scenario.generation, ...patch };
  const kept: GenerationSettings = {};
  if (merged.method && merged.method !== "auto") kept.method = merged.method;
  if (merged.codegenThreshold != null && merged.codegenThreshold !== DEFAULT_THRESHOLD) kept.codegenThreshold = merged.codegenThreshold;
  for (const key of ["rowsPerCall", "temperature", "topP", "topK", "maxTokens", "seed"] as const) {
    if (merged[key] != null) kept[key] = merged[key];
  }
  const next = { ...scenario };
  if (Object.keys(kept).length) next.generation = kept; else delete next.generation;
  return next;
}

/** A number typed into a settings field: empty means "default", otherwise clamped to [min, max]. */
export function parseSetting(text: string, min: number, max: number, integer = true): number | null {
  if (text.trim() === "") return null;
  const value = Number(text);
  if (!Number.isFinite(value)) return null;
  const clamped = Math.min(max, Math.max(min, value));
  return integer ? Math.round(clamped) : Math.round(clamped * 100) / 100;
}

/** One line saying what the chosen method will do for this scenario. */
export function methodSummary(scenario: ScenarioConfiguration): string {
  const method = scenario.generation?.method ?? "auto";
  const threshold = scenario.generation?.codegenThreshold ?? DEFAULT_THRESHOLD;
  if (method === "direct") return "The AI writes every row.";
  if (method === "codegen") return "AI-written code makes the rows of every table; free text is written by the AI.";
  return `Tables with more than ${threshold.toLocaleString()} rows use AI-written code; smaller ones are written row by row.`;
}

/** Which columns code wrote in a run, in words; empty when none. */
export function codeColumnsSummary(codeColumns?: Record<string, string[]>): string {
  const entries = Object.entries(codeColumns ?? {}).filter(([, columns]) => columns.length);
  if (!entries.length) return "";
  return `AI-written code made ${entries.map(([table, columns]) => `${columns.join(", ")} (${table})`).join("; ")}.`;
}
