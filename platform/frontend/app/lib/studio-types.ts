import type { UIMessage } from "ai";

// Frontend DTOs for backend/app/models/scenario.py, entities.py, and API previews.
// Table schemas intentionally allow extensible Syda field and metadata definitions.
export type SchemaTable = Record<string, unknown>;

export interface ScenarioConfiguration {
  /** Saved scenario format, set by the server; older scenarios are upgraded when loaded. */
  formatVersion?: number;
  title: string;
  description: string;
  recordCount: number;
  secondaryMetric: { label: string; value: string };
  workflow: string[];
  rules: string[];
  schemas?: Record<string, SchemaTable> | null;
  paths?: { name: string; steps: string[]; weight: number; overrides: Record<string, Record<string, unknown>> }[];
  checks?: Record<string, unknown>[];
  /** Rows per lifecycle instance for repeating tables; unlisted tables get one (or one per parent row). */
  rowsPerInstance?: Record<string, RowRange>;
  /** Shared tables (catalogs) with their total rows, made once; rows that link to one pick from it. */
  sharedTables?: Record<string, number>;
  /** Per-evaluation choices keyed by evaluation key, or "check:<name>" for one check; unlisted ones keep their defaults. */
  evaluations?: Record<string, EvaluationSetting>;
  /** Rules about what documents say, read by the AI model on a sample of each run's documents. */
  documentReviews?: DocumentReview[];
  /** Generate rows that break a check again (up to twice). On unless false. */
  autoFix?: boolean;
  /** How rows are made and model settings for this scenario; unset fields keep Studio's defaults. */
  generation?: GenerationSettings;
}

export type GenerationMethod = "auto" | "direct" | "codegen";

export interface GenerationSettings {
  /** auto: AI-written code for tables over codegenThreshold rows; direct: the AI writes every row; codegen: code for every table. */
  method?: GenerationMethod;
  codegenThreshold?: number;
  /** Rows the AI writes per request (default up to 50, fewer for wide tables). */
  rowsPerCall?: number | null;
  temperature?: number | null;
  topP?: number | null;
  topK?: number | null;
  maxTokens?: number | null;
  seed?: number | null;
}

export interface DocumentReview { name: string; table: string; rule: string; sample?: number }

export interface EvaluationSetting {
  enabled?: boolean;
  mustPass?: boolean | null;
  /** Statistical similarity only: the score a field needs, 0.5 to 0.99. */
  threshold?: number | null;
  /** A check only (key check:<name>): what it means in plain words. */
  description?: string | null;
}

export interface RowRange {
  min: number;
  max?: number | null;
}

export interface CostEstimate {
  provider: string;
  model: string;
  estimatedInputTokens: number;
  estimatedOutputTokens: number;
  estimatedCostUsd: number | null;
  note: string;
  /** Rows each table will get, worked out from the plan without generating anything. */
  tableRowCounts?: Record<string, number>;
}

/** Something to fix before a run, tied to the editor tab where it is fixed. */
export interface ScenarioProblem {
  tab: "overview" | "schema" | "workflow" | "rules" | "evaluations";
  severity: "error" | "warning";
  message: string;
}

export interface ViolationRecord {
  table: string;
  row: string | number;
  rule: string;
  error: string;
}

export interface JobStats {
  causalIntegrity: string;
  referentialIntegrity: string;
  compliance: string;
  recordsGenerated: number;
  flaggedRecords: number;
  durationSeconds: number;
  tableRowCounts: Record<string, number>;
  pathCounts: Record<string, number>;
  pathCoverage?: { path: string; expectedInstances: number; actualInstances: number; status: "pass" | "fail"; detail: string }[];
  evaluationResult: "pass" | "fail" | "partial";
  /** A failed metric with mustPass marks the run Failed; other failures mark it Needs review. */
  evaluationMetrics: { key: string; label: string; status: "pass" | "fail" | "not_evaluated"; value: string; detail: string; violations: number; omittedViolations?: number; mustPass?: boolean }[];
  violations?: ViolationRecord[];
  /** True when the run saved its files. Runs from before it withheld them on a must-pass failure. */
  filesKept?: boolean;
  /** Auto-fix totals: rows generated again (each try counted), fixed, and still breaking a check. */
  autoFix?: { retried: number; fixed: number; stillFailing: number } | null;
  /** Per table, the columns written by AI-written code instead of row by row. */
  codeColumns?: Record<string, string[]>;
  /** When the evaluations were last run again on the saved files. */
  retestedAt?: string | null;
  /** Columns that look like a ready-made field (city, ZIP, name...) but repeat a few values. */
  varietyWarnings?: VarietyWarning[];
}

export interface VarietyWarning { table: string; column: string; distinct: number; rows: number; generator: string; label: string }

/** A ready-made generator a field can name: { "type": "text", "generator": "us_address.city" }. */
export interface ReadyMadeGroup {
  group: string;
  label: string;
  description: string;
  fields: { name: string; field: string; type: string; description: string; hints: string[] }[];
}

export interface GenerationJob {
  jobId: string;
  scenarioId?: string | null;
  /** The chat the run was started from, when there is one. */
  chat?: ChatReference | null;
  status: string;
  progress: number;
  currentStage: string;
  scenario?: ScenarioConfiguration;
  stats?: JobStats;
  downloadUrl?: string | null;
  filesAvailable?: boolean;
  /** A small sample made from the scenario editor; not listed in history. */
  preview?: boolean;
  createdAt?: string | null;
  updatedAt?: string | null;
}

export interface DatasetPreview {
  jobId: string;
  tables: Record<string, { columns: string[]; rows: Record<string, unknown>[]; rowCount: number }>;
  documents?: { table: string; name: string; url: string }[];
}

export interface SavedScenario {
  id: string;
  title: string;
  description: string;
  recordCount: number;
  secondaryMetric: ScenarioConfiguration["secondaryMetric"] | null;
  workflow: string[];
  rules: string[];
  configuration: ScenarioConfiguration;
  /** In the Scenarios list: the chat it was designed in, when that chat still exists. */
  chat?: ChatReference | null;
  /** In the Scenarios list: its runs, previews left out. */
  runCount?: number;
  lastRun?: Pick<GenerationJob, "jobId" | "status" | "progress" | "stats" | "createdAt"> | null;
  createdAt: string;
  updatedAt: string;
}

export interface ChatRunReference {
  messageId: string;
  jobId: string;
  scenarioId: string;
  scenario: ScenarioConfiguration;
  /** Which of the chat's scenarios the run is for; runs from before several scenarios have none. */
  draftId?: string;
}

/** One idea in a brainstormed shortlist; nothing is created until the user picks it. */
export interface ScenarioIdea {
  title: string;
  description?: string;
  outcomes?: string[];
  tables?: string[];
}

export interface ChatReference {
  id: string;
  title: string;
  /** When it was started; set only when another chat has the same name. */
  startedAt?: string | null;
}

export interface SavedConversationSummary extends ChatReference {
  createdAt: string | null;
  updatedAt: string | null;
  messageCount: number;
}

export interface SavedConversation extends SavedConversationSummary {
  messages: UIMessage<unknown, { scenario: ScenarioConfiguration }>[];
  runs: ChatRunReference[];
  scenarioDraft?: ScenarioConfiguration | null;
  /** Every scenario in the chat, most recently changed last. */
  scenarioDrafts?: { draftId: string; scenarioId?: string | null; scenario: ScenarioConfiguration }[];
  draftVersion: number;
  /** The saved scenario this chat designs. */
  scenarioId?: string | null;
  /** Database tables attached in the chat box (structure and metadata; example values only when the connection allows it). */
  schemaSource?: { name: string; schemas: Record<string, SchemaTable> } | null;
  /** Whether the server is still writing a reply to the last message; false after a restart lost it. */
  answering?: boolean;
}

export type ReferenceData = Record<string, Record<string, unknown>[]>;
export type ReferenceAttachment = {
  data: ReferenceData;
  fileName: string;
  schemaSummary: string;
};

/** A document type from GET /api/document-templates. */
export interface DocumentTypeInfo {
  key: string;
  label: string;
  description: string;
  defaultName: string;
  ownFields: { name: string; type: string; label: string }[];
}

/** A field a document can show: from the attached table or a table it links to. */
export interface DocumentCandidate {
  source: string;
  table: string;
  field: string;
  type: string;
  depth: number;
  primaryKey: boolean;
  role: string | null;
  checked: boolean;
}

/** POST /api/document-templates/build */
export interface DocumentBuild {
  table: string;
  parent: string;
  schema: SchemaTable;
  workflow: string[];
  paths: NonNullable<ScenarioConfiguration["paths"]>;
  candidates: DocumentCandidate[];
  previewHtml: string;
}

/** A document table built from an uploaded sample (POST /api/document-templates/import). */
export interface DocumentImport {
  kind: "pdf" | "form" | "image" | "docx" | "html";
  title: string;
  table: string;
  schema: SchemaTable;
  schemas: Record<string, SchemaTable>;
  newTables: string[];
  workflow: string[];
  paths: NonNullable<ScenarioConfiguration["paths"]>;
  rowsPerInstance: Record<string, RowRange>;
  notes: string[];
  previewHtml: string | null;
  /** Base64 PDF: a fillable form filled with sample values. */
  previewPdf: string | null;
}
