import { onChatRenamed, renameChat } from "~/lib/chats";
import type { SchemaSource } from "~/components/studio/live-connections";
import { SchemaExplorer } from "~/components/studio/schema-explorer";
import { DatabaseMenu } from "~/components/studio/database-menu";
import { RunQualitySummary } from "~/components/studio/run-quality-summary";
import { createChatFetch } from "~/lib/chat-fetch";
import { saveScenario } from "~/lib/save-scenario";
import { applySavedDrafts, draftIdOf, latestScenarios, MAIN_DRAFT, newestCards, shortlistRequest, withUndoneChanges, type EvaluationChanges } from "~/lib/chat-drafts";
import { EvaluationChangeList, RetestButton, ScenarioTests } from "~/components/studio/chat-evaluations";
import { undoEvaluationChanges } from "~/lib/evaluations";
import {
  Fragment,
  lazy,
  useCallback,
  Suspense,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { DefaultChatTransport, type UIMessage } from "ai";
import { useChat } from "@ai-sdk/react";
import { Link, useLocation, useNavigate, useParams } from "react-router";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  ArrowUp02Icon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";

import type { Route } from "./+types/home";
import { Button, buttonVariants } from "~/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "~/components/ui/card";
import { Alert, AlertDescription, AlertTitle } from "~/components/ui/alert";
import { Badge } from "~/components/ui/badge";
import {
  Bubble,
  BubbleContent,
} from "~/components/ui/bubble";
import {
  Message,
  MessageAvatar,
  MessageContent,
} from "~/components/ui/message";
import {
  MessageScroller,
  MessageScrollerButton,
  MessageScrollerContent,
  MessageScrollerItem,
  MessageScrollerProvider,
  MessageScrollerViewport,
} from "~/components/ui/message-scroller";
import { Spinner } from "~/components/ui/spinner";
import { Textarea } from "~/components/ui/textarea";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "~/components/ui/dialog";
import { Progress, ProgressLabel, ProgressValue } from "~/components/ui/progress";
import { AppShell } from "~/components/studio/app-shell";
import { ModelMenu } from "~/components/studio/model-menu";
import { JobStatusBadge, RunMark, StatusMessage, SydaMark } from "~/components/studio/status";
import { CleanMessageText } from "~/components/studio/clean-message-text";
import { DataPreview } from "~/components/studio/data-preview";
import { DocumentViewer, documentTables } from "~/components/studio/document-viewer";
import { databasePrompts, type PromptSuggestion } from "~/lib/database-prompts";
import { instanceNoun } from "~/lib/scenario-words";
import type { ChatRunReference, CostEstimate, GenerationJob, ReferenceAttachment, ReferenceData, SavedConversation, ScenarioConfiguration, ScenarioIdea } from "~/lib/studio-types";
import { statusHint } from "~/lib/http-errors";
import { ExportToDatabase } from "~/components/studio/export-to-database";

export function meta({}: Route.MetaArgs) {
  return [
    { title: "Syda — Synthetic data, shaped by you" },
    {
      name: "description",
      content: "Design, generate, and evaluate trustworthy synthetic data.",
    },
  ];
}

const promptSuggestions: PromptSuggestion[] = [
  {
    label: "Insurance claims",
    prompt:
      "Design a synthetic data scenario for 100 insurance claims where 15% are denied, with realistic diagnoses, providers, and payment timelines.",
  },
  {
    label: "Patient journeys",
    prompt:
      "Design a scenario for 100 longitudinal patient journeys with diagnoses, treatments, follow-ups, and realistic care gaps.",
  },
  {
    label: "E-commerce orders",
    prompt:
      "Plan an e-commerce dataset for 100 customers with their orders, products, refunds, and seasonal purchasing patterns.",
  },
];

// metadata.scenarioId links a chat scenario card to its one saved scenario (persisted with the conversation).
// The Flower hops above its box, so don't clip it to the avatar circle.
const AGENT_AVATAR_CLASS = "self-start overflow-visible rounded-none bg-transparent";
// ponytail: bot-avatars is ~130 KB; load it after the chat renders, not in the route chunk.
const BotAvatar = lazy(() => import("bot-avatars").then((m) => ({ default: m.BotAvatar })));

function AgentAvatar({ working = false, paused = false }: { working?: boolean; paused?: boolean }) {
  return (
    <Suspense fallback={<span className="block size-8" />}>
      <BotAvatar type="flower" size={32} state={working ? "working" : "default"} paused={paused} aria-hidden />
    </Suspense>
  );
}

type SydaMessage = UIMessage<{ scenarioId?: string; scenarioIds?: Record<string, string> }, { scenario: ScenarioConfiguration; status: { message: string }; shortlist: { ideas: ScenarioIdea[] }; "evaluation-changes": EvaluationChanges }>;

type ChatRun = ChatRunReference;

function parseReferenceData(text: string): ReferenceData {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error("Reference JSON is not valid JSON.");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Reference JSON must be an object whose keys are table names.");
  }

  const entries = Object.entries(parsed as Record<string, unknown>);
  if (!entries.length) throw new Error("Reference JSON must contain at least one table.");

  const referenceData: ReferenceData = {};
  for (const [table, value] of entries) {
    if (!table.trim() || !Array.isArray(value) || !value.length) {
      throw new Error(`Reference table ${table || "(unnamed)"} must contain at least one row.`);
    }
    referenceData[table] = value.map((row, index) => {
      if (!row || typeof row !== "object" || Array.isArray(row) || !Object.keys(row).length) {
        throw new Error(`Reference table ${table} row ${index + 1} must be a non-empty object.`);
      }
      return row as Record<string, unknown>;
    });
  }
  return referenceData;
}

function parseCsvReferenceData(text: string, fileName: string): ReferenceData {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  const input = text.replace(/^\uFEFF/, "");

  for (let index = 0; index < input.length; index += 1) {
    const character = input[index];
    if (character === '"') {
      if (quoted && input[index + 1] === '"') {
        field += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (character === "," && !quoted) {
      row.push(field.trim());
      field = "";
    } else if ((character === "\n" || character === "\r") && !quoted) {
      row.push(field.trim());
      if (row.some((value) => value.length > 0)) rows.push(row);
      row = [];
      field = "";
      if (character === "\r" && input[index + 1] === "\n") index += 1;
    } else {
      field += character;
    }
  }
  if (quoted) throw new Error("Reference CSV contains an unclosed quoted value.");
  row.push(field.trim());
  if (row.some((value) => value.length > 0)) rows.push(row);

  if (rows.length < 2) {
    throw new Error("Reference CSV must contain a header and at least one data row.");
  }
  const headers = rows[0];
  if (headers.some((header) => !header)) {
    throw new Error("Reference CSV headers cannot be empty.");
  }
  if (new Set(headers).size !== headers.length) {
    throw new Error("Reference CSV headers must be unique.");
  }

  const table = fileName.replace(/\.csv$/i, "").trim();
  if (!table) throw new Error("Reference CSV filename must identify its table.");
  const referenceRows = rows.slice(1).map((values, index) => {
    if (values.length !== headers.length) {
      throw new Error(`Reference CSV row ${index + 2} must contain ${headers.length} values.`);
    }
    return Object.fromEntries(headers.map((header, column) => [header, values[column] || null]));
  });
  return { [table]: referenceRows };
}

function referenceSchemaSummary(referenceData: ReferenceData) {
  return Object.entries(referenceData).map(([table, rows]) => {
    const fields = [...new Set(rows.flatMap((row) => Object.keys(row)))];
    return `${table}(${fields.join(", ")})`;
  }).join("; ");
}

const UNTITLED = "New conversation";

function titleForPrompt(prompt: string) {
  const normalized = prompt.replace(/\s+/g, " ").trim();
  if (/^(hi|hello|hey|thanks|thank you|ok|okay|test)\W*$/i.test(normalized)) return UNTITLED;
  return normalized.length > 72 ? `${normalized.slice(0, 69).trimEnd()}…` : normalized || UNTITLED;
}

/** What the person typed in a message, without the context Studio appends to it. */
function typedText(message: SydaMessage | undefined) {
  const text = message?.parts.filter((part) => part.type === "text").map((part) => part.text).join(" ") ?? "";
  return text.split("\n\nDatabase schema context (")[0].split("\n\nAttached reference schema (")[0];
}

function firstUserPrompt(messages: SydaMessage[]) {
  const firstUser = messages.find((message) => message.role === "user");
  return firstUser?.parts
    .filter((part) => part.type === "text")
    .map((part) => part.text)
    .join(" ") ?? UNTITLED;
}

let legacyChatMigration: Promise<SavedConversation> | undefined;

function createMigratedConversation(title: string) {
  legacyChatMigration ??= fetch("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  }).then(async (response) => {
    if (!response.ok) throw new Error(`Could not save the previous chat. ${statusHint(response.status)}`);
    return await response.json() as SavedConversation;
  }).finally(() => { legacyChatMigration = undefined; });
  return legacyChatMigration;
}

// Tables picked for a chat that has no messages yet; kept for the tab so a reload or a visit
// to another page doesn't drop them. Saved chats keep theirs on the server (schemaSource).
const NEW_CHAT_SCHEMA_KEY = "syda:new-chat-schema";
function readNewChatSchema(): SchemaSource | null {
  try {
    const stored = JSON.parse(sessionStorage.getItem(NEW_CHAT_SCHEMA_KEY) ?? "null");
    return stored && typeof stored.name === "string" && stored.schemas && typeof stored.schemas === "object" ? stored as SchemaSource : null;
  } catch {
    return null;
  }
}
function writeNewChatSchema(source: SchemaSource | null) {
  try {
    if (source) sessionStorage.setItem(NEW_CHAT_SCHEMA_KEY, JSON.stringify(source));
    else sessionStorage.removeItem(NEW_CHAT_SCHEMA_KEY);
  } catch {
    // Storage can be full or blocked; the tables then last until the page is left.
  }
}

/** A document template attached to the next message; the chat's AI can turn it into a document table. */
type TemplateAttachment = { id: string; filename: string; url: string; mediaType: string };
const TEMPLATE_FILE = /\.(pdf|docx|png|jpe?g|html?)$/i;
const TEMPLATE_MAX_BYTES = 8 * 1024 * 1024;

async function uploadTemplate(file: File): Promise<TemplateAttachment> {
  const body = new FormData();
  body.append("file", file);
  const response = await fetch("/api/agent/uploads", { method: "POST", body });
  const payload = await response.json().catch(() => undefined) as { id?: string; filename?: string; url?: string; detail?: unknown } | undefined;
  if (!response.ok || !payload?.id || !payload.url) {
    throw new Error(typeof payload?.detail === "string" ? payload.detail
      : response.status === 429 ? "Too many requests. Wait a minute and try again."
      : `Could not attach ${file.name}. ${statusHint(response.status)}`);
  }
  return { id: payload.id, filename: payload.filename ?? file.name, url: payload.url, mediaType: file.type || "application/octet-stream" };
}

function PromptComposer({
  value,
  onChange,
  onReferenceAttachment,
  templates = [],
  onTemplate,
  onRemoveTemplate,
  onSubmit,
  onStop,
  referenceFileName,
  schemaSourceLabel,
  onClearSchemaSource,
  onSchemaSource,
  compact = false,
  disabled = false,
  isLoading = false,
}: {
  value: string;
  onChange: (value: string) => void;
  onReferenceAttachment: (attachment: ReferenceAttachment) => void;
  templates?: TemplateAttachment[];
  onTemplate?: (template: TemplateAttachment) => void;
  onRemoveTemplate?: (id: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  referenceFileName?: string;
  /** A database schema sent with each message, e.g. "Pasted PostgreSQL schema · 2 tables". */
  schemaSourceLabel?: string;
  onClearSchemaSource?: () => void;
  /** Called with the tables of a saved database connection picked in the composer. */
  onSchemaSource?: (source: SchemaSource) => void;
  compact?: boolean;
  disabled?: boolean;
  isLoading?: boolean;
}) {
  const [attachmentError, setAttachmentError] = useState("");
  const [uploading, setUploading] = useState("");
  const [modelError, setModelError] = useState("");
  const [databaseError, setDatabaseError] = useState("");
  // The server renders this box before the page's scripts load. Keep anything
  // typed in that window instead of resetting it to the empty initial state.
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  useLayoutEffect(() => {
    const typed = textareaRef.current?.value;
    if (typed && typed !== value) onChange(typed);
    // Only the first commit after hydration can hold pre-hydration input.
  }, []);
  const handleAttachment = async (file: File) => {
    setAttachmentError("");
    if (onTemplate && TEMPLATE_FILE.test(file.name)) {
      if (file.size > TEMPLATE_MAX_BYTES) {
        setAttachmentError("A document template can be up to 8 MB.");
        return;
      }
      setUploading(file.name);
      try {
        onTemplate(await uploadTemplate(file));
      } catch (error) {
        setAttachmentError(error instanceof Error ? error.message : "Could not attach this file. Please retry.");
      } finally {
        setUploading("");
      }
      return;
    }
    if (file.size > 100000 || !/\.(csv|json|txt)$/i.test(file.name)) {
      setAttachmentError(onTemplate
        ? "Attach a CSV, JSON or TXT file under 100 KB, or a document template: PDF, Word, JPEG, PNG or HTML up to 8 MB."
        : "Choose a CSV, JSON, or TXT file under 100 KB.");
      return;
    }
    try {
      const text = await file.text();
      if (/\.(csv|json)$/i.test(file.name)) {
        const data = /\.json$/i.test(file.name)
          ? parseReferenceData(text)
          : parseCsvReferenceData(text, file.name);
        onReferenceAttachment({
          data,
          fileName: file.name,
          schemaSummary: referenceSchemaSummary(data),
        });
        return;
      }
      onChange(value + `\n\nAttached context (${file.name}):\n${text}`);
    } catch (error) {
      setAttachmentError(error instanceof Error ? error.message : "Could not read this file. Please retry.");
    }
  };
  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !disabled && !isLoading && !uploading) {
      event.preventDefault();
      onSubmit();
    }
  };

  return (
    <form
      className="w-full"
      onSubmit={(event: FormEvent) => {
        event.preventDefault();
        if (!disabled && !isLoading && !uploading) {
          onSubmit();
        }
      }}
    >
      <div className="relative overflow-hidden rounded-3xl border bg-card shadow-[0_14px_44px_-28px_oklch(0.2_0.02_260/0.45)] focus-within:border-ring focus-within:ring-1 focus-within:ring-ring/30">
        <Textarea
          aria-label="Describe your synthetic data scenario"
          autoFocus={!compact}
          className={compact ? "min-h-20 resize-none rounded-none border-0 shadow-none focus-visible:ring-0" : "min-h-28 resize-none rounded-none border-0 shadow-none focus-visible:ring-0"}
          disabled={disabled || isLoading}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={handleKeyDown}
          ref={textareaRef}
          placeholder={isLoading ? "Syda Agent is analyzing and compiling your scenario…" : "Describe the data you want to generate…"}
          value={value}
        />
        <div className="flex flex-wrap items-center gap-2 border-t px-3 py-3">
          <label className="inline-flex min-h-9 shrink-0 cursor-pointer items-center justify-center rounded-lg border-[1.5px] border-foreground bg-card px-3 text-sm font-semibold hover:bg-secondary focus-within:ring-3 focus-within:ring-ring/40">
            {uploading ? "Attaching…" : "Attach"}<input className="sr-only" aria-label={onTemplate ? "Attach a schema, sample or document template" : "Attach schema or sample"} disabled={disabled || isLoading || Boolean(uploading)} type="file" accept={onTemplate ? ".csv,.json,.txt,.pdf,.docx,.png,.jpg,.jpeg,.html,.htm" : ".csv,.json,.txt"} onChange={e => { const file = e.target.files?.[0]; e.target.value = ""; if (file) void handleAttachment(file); }} />
          </label>
          {templates.map((template) => (
            <span key={template.id} className="inline-flex min-h-9 min-w-0 max-w-full items-center gap-1 rounded-lg bg-secondary pl-3 pr-1 text-xs font-medium" title="Document template: ask the chat to add it as a document, e.g. one per claim">
              <span className="truncate">Template: {template.filename}</span>
              {onRemoveTemplate && <Button aria-label={`Remove ${template.filename}`} className="size-7 shrink-0" disabled={isLoading} onClick={() => onRemoveTemplate(template.id)} size="icon" type="button" variant="ghost">×</Button>}
            </span>
          ))}
          {onSchemaSource && !schemaSourceLabel && <DatabaseMenu disabled={disabled || isLoading} onError={setDatabaseError} onSchema={onSchemaSource} />}
          {schemaSourceLabel && (
            <span className="inline-flex min-h-9 min-w-0 max-w-full items-center gap-1 rounded-lg bg-secondary pl-3 pr-1 text-xs font-medium" title="Sent with your messages: table structure, comments and approximate sizes">
              <span className="truncate">Schema: {schemaSourceLabel}</span>
              {onClearSchemaSource && <Button aria-label="Remove attached schema" className="size-7 shrink-0" disabled={isLoading} onClick={onClearSchemaSource} size="icon" type="button" variant="ghost">×</Button>}
            </span>
          )}
          <ModelMenu disabled={isLoading} onError={(message) => setModelError(message)} />
          <Button aria-label={isLoading ? "Stop response" : "Send prompt"} title={isLoading ? "Stop response" : "Send prompt"} className="ml-auto shrink-0" disabled={!isLoading && ((!value.trim() && !templates.length) || disabled || Boolean(uploading))} size="icon" type={isLoading ? "button" : "submit"} onClick={isLoading ? onStop : undefined}>
          {isLoading ? (
            <span aria-hidden="true" className="size-3 rounded-[2px] bg-current" />
          ) : (
            <HugeiconsIcon icon={ArrowUp02Icon} strokeWidth={2} />
          )}
        </Button>
        </div>
      </div>
      {attachmentError && <StatusMessage tone="destructive" className="mt-2">{attachmentError}</StatusMessage>}
      {modelError && <StatusMessage tone="destructive" className="mt-2">{modelError}</StatusMessage>}
      {databaseError && <StatusMessage tone="destructive" className="mt-2">{databaseError}</StatusMessage>}
      {referenceFileName && !attachmentError && <p role="status" className="mt-2 text-xs text-muted-foreground">Reference ready: {referenceFileName}</p>}
      {!compact && (
        <p className="mt-3 text-center text-xs text-muted-foreground">
          Syda can make mistakes. Review rules and evaluations before using generated data.
        </p>
      )}
    </form>
  );
}

function ScenarioCard({
  scenario,
  onEdit,
  onGenerate,
  messageId,
  sourceName,
  superseded = false,
  savedId,
  onAddCheck,
}: {
  scenario: ScenarioConfiguration;
  onEdit: (scenario: ScenarioConfiguration, messageId: string) => Promise<void>;
  /** Starts a chat message asking for a new check. */
  onAddCheck?: () => void;
  onGenerate: (scenario: ScenarioConfiguration) => Promise<void>;
  messageId: string;
  sourceName: string;
  /** A later reply changed this scenario: this card is history and can't be edited or generated. */
  superseded?: boolean;
  /** Its saved scenario, once the server has saved it. */
  savedId?: string;
}) {
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string>();
  const [reviewOpen, setReviewOpen] = useState(false);
  const [estimate, setEstimate] = useState<CostEstimate>();
  const [estimateLoading, setEstimateLoading] = useState(false);
  const [estimateError, setEstimateError] = useState<string>();
  const [generationError, setGenerationError] = useState<string>();

  const openEditor = async () => {
    setSaving(true);
    setSaveError(undefined);
    try {
      await onEdit(scenario, messageId);
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : "Could not save the scenario.");
    } finally {
      setSaving(false);
    }
  };

  const openReview = async () => {
    setReviewOpen(true);
    setEstimate(undefined);
    setEstimateError(undefined);
    setGenerationError(undefined);
    setEstimateLoading(true);
    try {
      const response = await fetch("/api/estimate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario }),
      });
      if (!response.ok) {
        const body = await response.json().catch(() => undefined) as { detail?: string } | undefined;
        throw new Error(typeof body?.detail === "string" ? body.detail : `Could not estimate this run. ${statusHint(response.status)}`);
      }
      setEstimate(await response.json() as CostEstimate);
    } catch (error) {
      setEstimateError(error instanceof Error ? error.message : "Could not estimate this run.");
    } finally {
      setEstimateLoading(false);
    }
  };

  const startGeneration = async () => {
    setSaving(true);
    setGenerationError(undefined);
    try {
      await onGenerate(scenario);
      setReviewOpen(false);
    } catch (error) {
      setGenerationError(error instanceof Error ? error.message : "Could not start dataset generation.");
    } finally {
      setSaving(false);
    }
  };

  const tableEntries = Object.entries(scenario.schemas ?? {});
  const totalPathWeight = scenario.paths?.reduce((total, path) => total + path.weight, 0) ?? 0;

  return (
    <div className="flex flex-col gap-4">
      <Card className="shadow-none">
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle>{scenario.title}</CardTitle>
              <CardDescription>{scenario.description}</CardDescription>
              {savedId && !superseded && <p className="mt-2 text-xs text-muted-foreground">Saved in <Link className="text-link underline underline-offset-3" to="/scenarios">Scenarios</Link>. Changes you ask for here update it.</p>}
            </div>
            <div className="flex flex-wrap gap-2">
              <Badge variant="secondary">Draft plan</Badge>
              <Badge variant="outline">{scenario.recordCount.toLocaleString()} {instanceNoun(scenario).many}</Badge>
              <Badge variant="outline">{Object.keys(scenario.schemas ?? {}).length} tables</Badge>
            </div>
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {!!scenario.workflow.length && <section className="flex flex-col gap-2" aria-labelledby="scenario-workflow">
            <h3 className="text-xs font-medium" id="scenario-workflow">Workflow</h3>
            <div className="flex flex-wrap gap-1.5">
              {scenario.workflow.map((step, index) => (
                <Badge key={`${step}-${index}`} variant="secondary">{index + 1}. {step}</Badge>
              ))}
            </div>
          </section>}
          {!!scenario.paths?.length && (
            <section className="flex flex-col gap-2" aria-labelledby="scenario-paths">
              <h3 className="text-xs font-medium" id="scenario-paths">Scenario paths</h3>
              <div className="flex flex-wrap gap-1.5">
                {scenario.paths.map((path) => (
                  <Badge key={path.name} variant="outline">
                    {path.name} · {Math.round((path.weight / totalPathWeight) * 100)}%
                  </Badge>
                ))}
              </div>
            </section>
          )}
          {!!tableEntries.length && <section className="flex flex-col gap-2" aria-labelledby="scenario-schema">
            <h3 className="text-xs font-medium" id="scenario-schema">Schema preview</h3>
            <details><summary className="cursor-pointer text-xs">Browse {tableEntries.length} tables and columns</summary><div className="mt-3"><SchemaExplorer schemas={scenario.schemas ?? {}} /></div></details>
          </section>}
          {!!scenario.rules.length && <section className="flex flex-col gap-2" aria-labelledby="scenario-rules">
            <h3 className="text-xs font-medium" id="scenario-rules">Rules</h3>
            <ul className="list-disc pl-4 text-xs text-muted-foreground">
              {scenario.rules.map((rule, index) => <li key={`${rule}-${index}`}>{rule}</li>)}
            </ul>

          </section>}
          <ScenarioTests
            onAddCheck={superseded ? undefined : onAddCheck}
            onOpenEditor={superseded ? undefined : () => void openEditor()}
            scenario={scenario}
          />
        </CardContent>
        {superseded ? (
          <CardFooter>
            <p className="text-xs text-muted-foreground">Earlier version. This scenario was changed further down the chat; edit or generate it there.</p>
          </CardFooter>
        ) : (
          <CardFooter className="flex-wrap justify-between gap-2">
            <Button disabled={saving} onClick={() => void openEditor()} type="button" variant="outline">
              {saving ? <Spinner data-icon="inline-start" /> : null}{saving ? "Opening editor…" : "Edit full scenario"}
            </Button>
            <Button onClick={() => void openReview()} type="button">
              <HugeiconsIcon data-icon="inline-start" icon={SparklesIcon} strokeWidth={2} /> Review plan
            </Button>
          </CardFooter>
        )}
      </Card>

      {saveError && <Alert variant="destructive"><AlertTitle>Could not open editor</AlertTitle><AlertDescription>{saveError}</AlertDescription></Alert>}

      <Dialog onOpenChange={setReviewOpen} open={reviewOpen}>
        <DialogContent className="max-h-[calc(100svh-2rem)] max-w-lg overflow-y-auto">
          <DialogHeader>
            <DialogTitle>Review before generating</DialogTitle>
            <DialogDescription>{scenario.title}</DialogDescription>
          </DialogHeader>
          <div className="space-y-5">
            <dl className="grid grid-cols-2 gap-3 rounded-2xl border bg-muted/30 p-4 text-xs">
              <div><dt className="text-muted-foreground first-letter:uppercase">{instanceNoun(scenario).many}</dt><dd className="mt-1 font-medium tabular-nums">{scenario.recordCount.toLocaleString()}</dd></div>
              <div><dt className="text-muted-foreground">Connected tables</dt><dd className="mt-1 font-medium tabular-nums">{tableEntries.length || scenario.workflow.length}</dd></div>
              <div><dt className="text-muted-foreground">Workflow steps</dt><dd className="mt-1 font-medium tabular-nums">{scenario.workflow.length}</dd></div>
              <div><dt className="text-muted-foreground">Rules</dt><dd className="mt-1 font-medium tabular-nums">{scenario.rules.length}</dd></div>
            </dl>
            <section className="rounded-2xl border p-4 text-xs space-y-2"><h3 className="font-medium">Source and destination</h3><p>Source: {sourceName}</p><p>Destination: downloadable CSV files</p></section>
            <section className="rounded-2xl border p-4">
              <div className="flex items-start justify-between gap-3">
                <div><h3 className="text-xs font-medium">Generation estimate</h3><p className="mt-1 text-[10px] text-muted-foreground">{estimate ? `${estimate.provider} · ${estimate.model}` : "Checking configured provider…"}</p></div>
                <p className="text-sm font-semibold tabular-nums">{estimateLoading ? "…" : estimate?.estimatedCostUsd === 0 ? "No model cost" : estimate?.estimatedCostUsd == null ? "Unavailable" : `~$${estimate.estimatedCostUsd.toFixed(4)}`}</p>
              </div>
              {(estimate?.note || estimateError) && <p className="mt-2 text-[10px] leading-4 text-muted-foreground">{estimateError ?? estimate?.note}</p>}
            </section>
            {generationError && <Alert variant="destructive"><AlertTitle>Could not start generation</AlertTitle><AlertDescription>{generationError}</AlertDescription></Alert>}
          </div>
          <DialogFooter className="sm:justify-between">
            <Button disabled={saving} onClick={() => void openEditor()} type="button" variant="outline">Edit full scenario</Button>
            <Button disabled={saving} onClick={() => void startGeneration()} type="button">
              {saving ? <Spinner data-icon="inline-start" /> : null}{saving ? "Starting dataset…" : "Generate dataset"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

    </div>
  );
}

/** Brainstormed scenario ideas: tick the ones to create, and the agent builds one scenario each. */
function ScenarioShortlist({ ideas, disabled, onCreate }: {
  ideas: ScenarioIdea[];
  disabled: boolean;
  onCreate: (picked: ScenarioIdea[]) => void;
}) {
  const [picked, setPicked] = useState<number[]>([]);
  const toggle = (index: number) => setPicked((current) => current.includes(index) ? current.filter((item) => item !== index) : [...current, index].sort((a, b) => a - b));
  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle>Scenario ideas</CardTitle>
        <CardDescription>Tick the ones to create. Each becomes its own scenario in this chat, with its own Edit and Generate.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-2">
        {ideas.map((idea, index) => (
          <label className="flex cursor-pointer items-start gap-3 rounded-xl border p-3 has-checked:border-ring has-checked:bg-selected has-disabled:cursor-default" key={`${index}-${idea.title}`}>
            <input checked={picked.includes(index)} className="mt-1 size-4 shrink-0 accent-[var(--link)]" disabled={disabled} onChange={() => toggle(index)} type="checkbox" />
            <span className="flex min-w-0 flex-col gap-1">
              <span className="text-sm font-semibold">{idea.title}</span>
              {idea.description && <span className="text-xs text-muted-foreground">{idea.description}</span>}
              {(idea.outcomes?.length || idea.tables?.length) ? (
                <span className="flex flex-wrap gap-1">
                  {idea.outcomes?.map((outcome) => <Badge key={`o-${outcome}`} variant="secondary">{outcome}</Badge>)}
                  {idea.tables?.map((table) => <Badge className="font-mono" key={`t-${table}`} variant="outline">{table}</Badge>)}
                </span>
              ) : null}
            </span>
          </label>
        ))}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
          <p className="text-xs text-muted-foreground">{disabled ? "Ask in the chat to change or create more." : "You can also reply in the chat, e.g. \u201ccreate 1 and 3\u201d."}</p>
          <Button disabled={disabled || picked.length === 0} onClick={() => onCreate(picked.map((index) => ideas[index]))} size="sm" type="button">
            {picked.length > 1 ? `Create ${picked.length} scenarios` : "Create scenario"}
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

/** With a database attached, export only the run tables it has (helper tables stay out). */
function exportTables(schemas: Record<string, unknown> | null | undefined, database?: SchemaSource | null) {
  const defaultProfileId = database?.profileId;
  if (!database || !schemas) return { defaultProfileId };
  const inDatabase = new Set(Object.keys(database.schemas).map((name) => name.toLowerCase()));
  const runTables = Object.keys(schemas);
  const tables = runTables.filter((name) => inDatabase.has(name.toLowerCase()));
  if (!tables.length) return { defaultProfileId };
  return { defaultProfileId, tables, leftOut: runTables.filter((name) => !inDatabase.has(name.toLowerCase())) };
}

function GenerationRunCard({ run, currentScenario, database }: { run: ChatRun; /** The scenario's newest version in the chat. */ currentScenario?: ScenarioConfiguration; /** The chat's attached database, preselected for export. */ database?: SchemaSource | null }) {
  const [job, setJob] = useState<GenerationJob>();
  const [error, setError] = useState<string>();

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const refresh = async () => {
      try {
        const response = await fetch(`/api/jobs/${run.jobId}`);
        if (!response.ok) throw new Error(`Could not load run status. ${statusHint(response.status)}`);
        const nextJob = await response.json() as GenerationJob;
        if (cancelled) return;
        setJob(nextJob);
        setError(undefined);
        if (!(["complete", "failed"].includes(nextJob.status))) {
          timer = window.setTimeout(() => void refresh(), 3000);
        }
      } catch (fetchError) {
        if (!cancelled) {
          setError(fetchError instanceof Error ? fetchError.message : "Run status is unavailable.");
          timer = window.setTimeout(() => void refresh(), 5000);
        }
      }
    };
    void refresh();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [run.jobId]);

  const status = job?.status ?? "queued";
  const complete = status === "complete";
  const failed = status === "failed";

  return (
    <Card className="shadow-none">
      <CardHeader>
        <div className="flex items-center gap-3">
          <RunMark job={job ?? { status, progress: 0 }} />
          <CardTitle className="flex-1">{complete ? "Dataset ready" : failed ? "Generation failed" : "Generating dataset"}</CardTitle>
          <JobStatusBadge job={job ?? { status, progress: 0 }} />
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        {!complete && !failed && <Progress value={job?.progress ?? 10}><ProgressLabel>{job?.currentStage ?? "Starting generation worker…"}</ProgressLabel><ProgressValue>{(value) => value}</ProgressValue></Progress>}
        {(error || (failed && job?.currentStage)) && <StatusMessage tone="destructive">{error ?? job?.currentStage}</StatusMessage>}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="font-mono text-[11px] text-muted-foreground">Run {run.jobId}</p>
          <div className="flex flex-wrap gap-2">
            {complete && (job?.downloadUrl || job?.filesAvailable) && <a className={buttonVariants({ size: "sm" })} href={job?.downloadUrl ?? `/api/download/${run.jobId}`}>Download dataset</a>}
            <Link className={buttonVariants({ size: "sm", variant: "outline" })} to={`/runs/${run.jobId}?tab=data`}>Browse full dataset</Link>
            {complete && job?.filesAvailable && <ExportToDatabase jobId={run.jobId} {...exportTables(run.scenario.schemas, database)} />}
          </div>
        </div>
        {(complete || failed) && job?.stats && <RunQualitySummary stats={job.stats} scenario={run.scenario} />}
        {complete && job?.filesAvailable && currentScenario && (
          <RetestButton getScenario={() => currentScenario} jobId={run.jobId} onDone={setJob} retestedAt={job.stats?.retestedAt} />
        )}
        {failed && <Link className={buttonVariants({ size: "sm", variant: "outline" })} to={`/scenarios/${run.scenarioId}`}>Review scenario and retry</Link>}
        {complete && job?.filesAvailable && documentTables(run.scenario.schemas).length > 0 && <DocumentViewer compact jobId={run.jobId} schemas={run.scenario.schemas} />}
        {complete && job?.filesAvailable && <DataPreview compact complete jobId={run.jobId} showDownloads={false} />}
      </CardContent>
    </Card>
  );
}

export default function Home() {
  const navigate = useNavigate();
  const location = useLocation();
  const { conversationId } = useParams();
  const conversationIdRef = useRef<string | undefined>(conversationId);
  conversationIdRef.current = conversationId;
  const [prompt, setPrompt] = useState("");
  const [source, setSource] = useState<SchemaSource | null>(null);
  // Tables attached in an ongoing chat get suggestions until the next message is sent.
  const [justAttached, setJustAttached] = useState(false);
  const [databaseError, setDatabaseError] = useState("");
  // Attach or detach tables. A chat without an id yet keeps them in the tab; a saved chat saves them with its history.
  const attachSource = useCallback((next: SchemaSource | null) => {
    setSource(next);
    setJustAttached(next !== null);
    setDatabaseError("");
    if (!conversationIdRef.current) writeNewChatSchema(next);
  }, []);
  const [referenceAttachment, setReferenceAttachment] = useState<ReferenceAttachment>();
  const [templates, setTemplates] = useState<TemplateAttachment[]>([]);
  // Attachments belong to the chat they were added in.
  useEffect(() => setTemplates([]), [conversationId]);
  const [chatRuns, setChatRuns] = useState<ChatRun[]>([]);
  const [conversationTitle, setConversationTitle] = useState("");
  const [loadedConversationId, setLoadedConversationId] = useState<string>();
  const [conversationLoading, setConversationLoading] = useState(false);
  const [conversationError, setConversationError] = useState<string>();
  const [linkedScenarioId, setLinkedScenarioId] = useState<string>();
  // The saved scenario of each of the chat's drafts, by draft id.
  const [draftLinks, setDraftLinks] = useState<Record<string, string>>({});
  const skipConversationLoadRef = useRef<string | undefined>(undefined);
  const editorReturnRef = useRef<{
    editedScenario?: ScenarioConfiguration;
    scenarioId?: string;
    messageId: string;
    draftId?: string;
    generatedRun?: ChatRun;
    referenceAttachment?: ReferenceAttachment;
  } | undefined>(undefined);
  const persistedSnapshotRef = useRef("");
  const saveQueueRef = useRef<Promise<void>>(Promise.resolve());
  const chatTransport = useMemo(() => new DefaultChatTransport<SydaMessage>({
    api: "/api/agent/chat",
    fetch: createChatFetch(),
    prepareSendMessagesRequest: ({ body, id, messages, trigger, messageId }) => ({
      body: {
        ...body,
        id,
        messages,
        trigger,
        messageId,
        // The message names its chat: on a chat's first message the ref can still be behind the new URL.
        conversationId: (body as { conversationId?: string } | undefined)?.conversationId ?? conversationIdRef.current,
      },
    }),
  }), []);
  // Live tool progress ("Drafting the scenario…"); transient, never saved to the transcript.
  const [agentStatus, setAgentStatus] = useState<string>();
  const { clearError, error, messages, sendMessage, setMessages, status, stop } = useChat<SydaMessage>({
    transport: chatTransport,
    onData: (part) => {
      if (part.type === "data-status") setAgentStatus(part.data.message);
    },
    // The connection dropped mid-reply (TypeError: "network error"); the server keeps answering
    // and saves the reply, so wait for it as for a reopened chat.
    onError: (chatError) => {
      if (chatError instanceof TypeError && conversationIdRef.current) setIsAwaitingResponse(true);
    },
  });
  const [isAwaitingResponse, setIsAwaitingResponse] = useState(false);
  // The last message was saved but the server is no longer answering it (for example it restarted).
  const [unanswered, setUnanswered] = useState(false);
  const isThinking = status === "submitted" || status === "streaming" || isAwaitingResponse;
  const newestCardMessage = newestCards(messages);
  const lastUserIndex = messages.map((message) => message.role).lastIndexOf("user");
  const latestDraft = latestScenarios(messages);

  useEffect(() => {
    const returnState = location.state as {
      schemaSource?: SchemaSource;
      editedScenario?: ScenarioConfiguration;
      scenarioId?: string;
      messageId?: string;
      draftId?: string;
      generatedRun?: ChatRun;
      referenceAttachment?: ReferenceAttachment;
    } | null;
    if (returnState?.schemaSource) {
      attachSource(returnState.schemaSource);
      navigate(`${location.pathname}${location.search}`, { replace: true, state: null });
      return;
    }
    if (!returnState?.messageId || (!returnState.editedScenario && !returnState.generatedRun)) return;
    editorReturnRef.current = { ...returnState, messageId: returnState.messageId };
    navigate(`${location.pathname}${location.search}`, { replace: true, state: null });
  }, [attachSource, location.key, location.pathname, location.search, location.state, navigate]);

  useEffect(() => {
    const returnState = editorReturnRef.current;
    if (!returnState || (conversationId && loadedConversationId !== conversationId)) return;
    const savedId = returnState.scenarioId ?? returnState.generatedRun?.scenarioId;
    // Only the card the editor was opened from changes; a reply can hold several scenarios.
    const draftId = returnState.draftId;
    const isEditedCard = (partId?: string) => !draftId || draftIdOf(partId) === draftId;
    if (savedId && draftId) setDraftLinks((links) => ({ ...links, [draftId]: savedId }));
    setMessages((currentMessages) => currentMessages.map((message) => message.id === returnState.messageId
      ? {
          ...message,
          metadata: savedId
            ? draftId && draftId !== MAIN_DRAFT
              ? { ...message.metadata, scenarioIds: { ...message.metadata?.scenarioIds, [draftId]: savedId } }
              : { ...message.metadata, scenarioId: savedId }
            : message.metadata,
          parts: returnState.editedScenario
            ? message.parts.map((part) => part.type === "data-scenario" && isEditedCard(part.id) ? { ...part, data: returnState.editedScenario! } : part)
            : message.parts,
        }
      : message));
    if (returnState.generatedRun) {
      setChatRuns((runs) => runs.some((run) => run.jobId === returnState.generatedRun!.jobId)
        ? runs
        : [...runs, returnState.generatedRun!]);
    }
    if (returnState.referenceAttachment) setReferenceAttachment(returnState.referenceAttachment);
    editorReturnRef.current = undefined;
  }, [conversationId, loadedConversationId, setMessages]);

  const latestScenario = messages
    .flatMap((message) => message.parts)
    .filter((part) => part.type === "data-scenario")
    .at(-1)?.data;

  useEffect(() => {
    let active = true;
    if (conversationId && skipConversationLoadRef.current === conversationId) {
      skipConversationLoadRef.current = undefined;
      return () => { active = false; };
    }

    setReferenceAttachment(undefined);
    setTemplates([]);
    stop();
    setIsAwaitingResponse(false);
    setUnanswered(false);
    setConversationError(undefined);
    if (!conversationId) {
      setConversationLoading(false);
      setConversationTitle("");
      setLoadedConversationId(undefined);
      setLinkedScenarioId(undefined);
      setDraftLinks({});
      conversationIdRef.current = undefined;
      persistedSnapshotRef.current = "";
      setSource(readNewChatSchema());

      // Bring forward the last tab-local transcript once so the new durable
      // history feature does not discard an in-progress pre-history chat.
      let legacyMessages: SydaMessage[] = [];
      let legacyRuns: ChatRun[] = [];
      try {
        const parsedMessages = JSON.parse(sessionStorage.getItem("syda:chat-messages") ?? "[]");
        const parsedRuns = JSON.parse(sessionStorage.getItem("syda:chat-runs") ?? "[]");
        if (Array.isArray(parsedMessages)) legacyMessages = parsedMessages as SydaMessage[];
        if (Array.isArray(parsedRuns)) legacyRuns = parsedRuns as ChatRun[];
      } catch {
        sessionStorage.removeItem("syda:chat-messages");
        sessionStorage.removeItem("syda:chat-runs");
      }

      if (legacyMessages.length && !sessionStorage.getItem("syda:legacy-chat-migrated")) {
        const title = titleForPrompt(firstUserPrompt(legacyMessages));
        void createMigratedConversation(title).then((conversation) => {
          if (!active) return;
          skipConversationLoadRef.current = conversation.id;
          setConversationTitle(conversation.title);
          setChatRuns(legacyRuns);
          setMessages(legacyMessages);
          setLoadedConversationId(conversation.id);
          conversationIdRef.current = conversation.id;
          persistedSnapshotRef.current = JSON.stringify({ messages: [], runs: [], scenarioDraft: undefined, schemaSource: null });
          sessionStorage.setItem("syda:legacy-chat-migrated", "true");
          sessionStorage.removeItem("syda:chat-messages");
          sessionStorage.removeItem("syda:chat-runs");
          window.dispatchEvent(new Event("syda:conversations-changed"));
          navigate(`/app/${conversation.id}`, { replace: true });
        }).catch((migrationError) => {
          if (active) setConversationError(migrationError instanceof Error ? migrationError.message : "Could not migrate the previous chat.");
        });
      } else {
        setMessages([]);
        setChatRuns([]);
      }
      return () => { active = false; };
    }

    setConversationLoading(true);
    setLoadedConversationId(undefined);
    setLinkedScenarioId(undefined);
    setSource(null);
    void fetch(`/api/conversations/${conversationId}`)
      .then(async (response) => {
        if (!response.ok) throw new Error(response.status === 404 ? "Chat not found." : `Could not load chat. ${statusHint(response.status)}`);
        return await response.json() as SavedConversation;
      })
      .then((conversation) => {
        if (!active) return;
        let restoredMessages = [...conversation.messages] as SydaMessage[];
        const lastMsg = restoredMessages.length > 0 ? restoredMessages[restoredMessages.length - 1] : null;
        setIsAwaitingResponse(lastMsg?.role === "user" && conversation.answering !== false);
        setUnanswered(lastMsg?.role === "user" && conversation.answering === false);
        restoredMessages = applySavedDrafts(restoredMessages, conversation);
        const restoredRuns = conversation.runs ?? [];
        setLinkedScenarioId(conversation.scenarioId ?? undefined);
        setDraftLinks(Object.fromEntries((conversation.scenarioDrafts ?? []).filter((draft) => draft.scenarioId).map((draft) => [draft.draftId, draft.scenarioId as string])));
        setSource(conversation.schemaSource ?? null);
        setConversationTitle(conversation.title);
        setMessages(restoredMessages);
        setChatRuns(restoredRuns);
        setLoadedConversationId(conversation.id);
        conversationIdRef.current = conversation.id;
        persistedSnapshotRef.current = JSON.stringify({
          messages: restoredMessages,
          runs: restoredRuns,
          scenarioDraft: conversation.scenarioDraft ?? undefined,
          schemaSource: conversation.schemaSource ?? null,
        });
      })
      .catch((loadError) => {
        if (active) setConversationError(loadError instanceof Error ? loadError.message : "Could not load chat history.");
      })
      .finally(() => { if (active) setConversationLoading(false); });
    return () => { active = false; };
  }, [conversationId, navigate, setMessages, stop]);

  useEffect(() => onChatRenamed(({ id, title }) => {
    if (id === conversationIdRef.current) setConversationTitle(title);
  }), []);

  useEffect(() => {
    if (!conversationId || !isAwaitingResponse) return;
    let active = true;
    const interval = setInterval(() => {
      fetch(`/api/conversations/${conversationId}`)
        .then(async (response) => {
          if (!response.ok) return;
          const conversation = await response.json() as SavedConversation;
          if (!active) return;
          let restoredMessages = [...conversation.messages] as SydaMessage[];
          const lastMsg = restoredMessages.length > 0 ? restoredMessages[restoredMessages.length - 1] : null;
          if (lastMsg?.role === "user" && conversation.answering === false) {
            setIsAwaitingResponse(false);
            setUnanswered(true);
            clearError();
          } else if (lastMsg?.role === "assistant") {
            setIsAwaitingResponse(false);
            clearError();
            restoredMessages = applySavedDrafts(restoredMessages, conversation);
            setMessages(restoredMessages);
            setChatRuns(conversation.runs ?? []);
            persistedSnapshotRef.current = JSON.stringify({
              messages: restoredMessages,
              runs: conversation.runs ?? [],
              scenarioDraft: conversation.scenarioDraft ?? undefined,
              schemaSource: conversation.schemaSource ?? null,
            });
            window.dispatchEvent(new Event("syda:conversations-changed"));
          }
        })
        .catch(() => {});
    }, 2000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, [clearError, conversationId, isAwaitingResponse, setMessages]);

  useEffect(() => {
    if (!conversationId || loadedConversationId !== conversationId || status === "streaming") return;
    // Not the name: a chat open in another tab would put its old one back after a rename.
    const payload = { messages, runs: chatRuns, scenarioDraft: latestScenario, schemaSource: source };
    const snapshot = JSON.stringify(payload);
    if (snapshot === persistedSnapshotRef.current) return;
    saveQueueRef.current = saveQueueRef.current
      .catch(() => {})
      .then(async () => {
        const response = await fetch(`/api/conversations/${conversationId}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: snapshot,
        });
        if (!response.ok) throw new Error(`Could not save chat history. ${statusHint(response.status)}`);
        persistedSnapshotRef.current = snapshot;
        setConversationError(undefined);
        window.dispatchEvent(new Event("syda:conversations-changed"));
      })
      .catch((saveError) => {
        setConversationError(saveError instanceof Error ? saveError.message : "Could not save chat history.");
      });
  }, [chatRuns, conversationId, latestScenario, loadedConversationId, messages, source, status]);

  useEffect(() => () => {
    stop();
  }, [stop]);

  const submitPrompt = async (promptOverride?: string) => {
    const typed = (typeof promptOverride === "string" ? promptOverride : prompt).trim();
    const attached = typeof promptOverride === "string" ? [] : templates;
    const text = typed || (attached.length ? "Add this template as a document." : "");
    if (!text || isThinking || conversationLoading || (conversationId && loadedConversationId !== conversationId)) return;

    setConversationError(undefined);
    setAgentStatus(undefined);
    let chatId = conversationId;
    if (!conversationId) {
      try {
        const response = await fetch("/api/conversations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: titleForPrompt(text) }),
        });
        if (!response.ok) throw new Error(`Could not save this chat. ${statusHint(response.status)}`);
        const conversation = await response.json() as SavedConversation;
        skipConversationLoadRef.current = conversation.id;
        conversationIdRef.current = conversation.id;
        chatId = conversation.id;
        setConversationTitle(conversation.title);
        setChatRuns([]);
        setLoadedConversationId(conversation.id);
        persistedSnapshotRef.current = JSON.stringify({ messages: [], runs: [], scenarioDraft: undefined, schemaSource: null });
        // The chat now saves its tables on the server.
        writeNewChatSchema(null);
        window.dispatchEvent(new Event("syda:conversations-changed"));
        navigate(`/app/${conversation.id}`, { replace: true });
      } catch (createError) {
        setConversationError(createError instanceof Error ? createError.message : "Could not save this chat.");
        return;
      }
    }

    // A chat that began with "hi" takes its name from the first real request; one you named keeps it.
    if (conversationId && (!conversationTitle || conversationTitle === UNTITLED) && titleForPrompt(text) !== UNTITLED) {
      await renameChat(conversationId, titleForPrompt(text)).catch(() => {});
    }

    const referenceContext = referenceAttachment
      ? `\n\nAttached reference schema (${referenceAttachment.fileName}): ${referenceAttachment.schemaSummary}. Reference rows will be supplied separately during generation.`
      : "";
    setPrompt("");
    setTemplates((current) => current.filter((template) => !attached.includes(template)));
    setJustAttached(false);
    clearError();
    const promptWithReference = `${text}${referenceContext}`;
    const files = attached.map((template) => ({ type: "file" as const, mediaType: template.mediaType, filename: template.filename, url: template.url }));
    await sendMessage({ text: source ? `${promptWithReference}\n\nDatabase schema context (${source.name}; read from the database: structure, comments, approximate row counts and, when the connection allows it, example values; output CSV):\n${JSON.stringify(source.schemas)}` : promptWithReference, ...(files.length ? { files } : {}) }, { body: { conversationId: chatId } });
  };

  const startNewScenario = () => {
    setSource(null);
    writeNewChatSchema(null);
    setReferenceAttachment(undefined);
    stop();
    setIsAwaitingResponse(false);
    setPrompt("");
    setMessages([]);
    setChatRuns([]);
    setConversationTitle("");
    setLoadedConversationId(undefined);
    setLinkedScenarioId(undefined);
    setDraftLinks({});
    setConversationError(undefined);
    conversationIdRef.current = undefined;
    persistedSnapshotRef.current = "";
    navigate("/app");
  };

  /** The saved copy of one of the chat's scenarios, when there is one. Never borrows another draft's. */
  const savedScenarioId = (messageId: string, draftId: string): string | undefined =>
    draftLinks[draftId]
      ?? messages.map((message) => message.metadata?.scenarioIds?.[draftId]).filter(Boolean).at(-1)
      ?? (draftId === MAIN_DRAFT
        ? messages.find((message) => message.id === messageId)?.metadata?.scenarioId
          ?? linkedScenarioId
          ?? messages.map((message) => message.metadata?.scenarioId).filter(Boolean).at(-1)
        : undefined);

  const saveMessageScenario = async (scenario: ScenarioConfiguration, messageId: string, draftId: string = MAIN_DRAFT) => {
    // Later replies about the same scenario update the copy it already saved instead of making another.
    const savedId = savedScenarioId(messageId, draftId);
    const id = await saveScenario(scenario, savedId, fetch, conversationIdRef.current, draftId);
    setDraftLinks((links) => ({ ...links, [draftId]: id }));
    if (draftId === MAIN_DRAFT) setLinkedScenarioId(id);
    window.dispatchEvent(new Event("syda:scenarios-changed"));
    if (id !== savedId) {
      setMessages((currentMessages) => currentMessages.map((message) => message.id === messageId
        ? {
            ...message,
            metadata: draftId === MAIN_DRAFT
              ? { ...message.metadata, scenarioId: id }
              : { ...message.metadata, scenarioIds: { ...message.metadata?.scenarioIds, [draftId]: id } },
          }
        : message));
    }
    return id;
  };

  /** Put back the checks and evaluation settings a reply changed, on the server and on the card. */
  const undoTestChanges = async (messageId: string, draftId: string, scenario: ScenarioConfiguration, before: EvaluationChanges["before"]) => {
    const restored = undoEvaluationChanges(scenario, before as Parameters<typeof undoEvaluationChanges>[1]);
    const id = conversationIdRef.current;
    if (id) {
      const response = await fetch(`/api/conversations/${encodeURIComponent(id)}/drafts/${encodeURIComponent(draftId)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(restored),
      });
      if (!response.ok) throw new Error(`Could not undo the changes. ${statusHint(response.status)}`);
    }
    setMessages((current) => withUndoneChanges(current, messageId, draftId, restored));
  };

  const openEditor = async (scenario: ScenarioConfiguration, messageId: string, draftId: string = MAIN_DRAFT) => {
    // ponytail: the editor hands scenarioId back on return; leaving it with browser Back loses that link for a first save.
    const id = await saveMessageScenario(scenario, messageId, draftId);
    const returnTo = conversationId ? `/app/${conversationId}` : "/app";
    navigate(`/scenarios/${id}?returnTo=${encodeURIComponent(returnTo)}&messageId=${encodeURIComponent(messageId)}&draftId=${encodeURIComponent(draftId)}`, {
      state: { referenceAttachment },
    });
  };

  const startGeneration = async (scenario: ScenarioConfiguration, messageId: string, draftId: string = MAIN_DRAFT) => {
    const validationResponse = await fetch("/api/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario }),
    });
    if (!validationResponse.ok) throw new Error(`Could not validate this scenario (${validationResponse.status}).`);
    const validation = await validationResponse.json() as { valid: boolean; schema_errors?: string[] };
    if (!validation.valid) throw new Error(validation.schema_errors?.join(" ") || "Fix the scenario before generating.");

    const scenarioId = await saveMessageScenario(scenario, messageId, draftId);

    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario,
          scenarioId,
          ...(referenceAttachment ? { referenceData: referenceAttachment.data } : {}),
        }),
      });
      if (!response.ok) {
        const body = await response.json().catch(() => undefined) as { detail?: string } | undefined;
        throw new Error(body?.detail ?? `Could not start generation. ${statusHint(response.status)}`);
      }
      const job = await response.json() as { jobId: string };
      setChatRuns((runs) => [...runs, { messageId, jobId: job.jobId, scenarioId, scenario, draftId }]);
    } catch (error) {
      throw new Error(`The scenario was saved, but generation could not start. ${error instanceof Error ? error.message : "Try again from the scenario editor."}`);
    }
  };

  return (
    <AppShell title={conversationTitle || latestScenario?.title || "New scenario"} onNewScenario={startNewScenario}>

        {conversationError && <div className="mx-auto mt-4 w-full max-w-3xl px-5"><Alert variant="destructive"><AlertTitle>Chat history issue</AlertTitle><AlertDescription>{conversationError}</AlertDescription></Alert></div>}

        {conversationLoading ? (
          <main className="flex min-h-0 flex-1 items-center justify-center gap-2 text-sm text-muted-foreground"><Spinner /> Loading chat history…</main>
        ) : !messages.length ? (
          <main className="relative flex min-h-0 flex-1 items-center justify-center overflow-y-auto px-5 py-12">
            <div aria-hidden="true" className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_38%,oklch(0.96_0.025_265),transparent_38%)] dark:bg-[radial-gradient(circle_at_50%_38%,oklch(0.24_0.03_265),transparent_42%)]" />
            <div className="relative flex w-full max-w-2xl flex-col items-center">
              <SydaMark className="mb-5 size-10 text-link" />
              <h1 className="max-w-lg text-center text-3xl font-semibold tracking-[-0.035em] sm:text-4xl">What should we generate?</h1>
              <p className="mb-8 mt-3 max-w-md text-center text-sm leading-6 text-muted-foreground">
                Describe the entities, relationships, constraints, and edge cases. Syda will turn them into a testable scenario.
              </p>
              <PromptComposer disabled={isThinking || conversationLoading || (!!conversationId && loadedConversationId !== conversationId)} isLoading={isThinking} onChange={setPrompt} onReferenceAttachment={setReferenceAttachment} templates={templates} onTemplate={(template) => setTemplates((current) => [...current, template])} onRemoveTemplate={(id) => setTemplates((current) => current.filter((template) => template.id !== id))} onSubmit={submitPrompt} onStop={() => { stop(); setIsAwaitingResponse(false); }} referenceFileName={referenceAttachment?.fileName} schemaSourceLabel={source ? `${source.name} · ${Object.keys(source.schemas).length} ${Object.keys(source.schemas).length === 1 ? "table" : "tables"}` : undefined} onClearSchemaSource={() => attachSource(null)} onSchemaSource={attachSource} value={prompt} />
              <div aria-label="Suggested prompts" className="mt-5 flex flex-wrap justify-center gap-2" role="group">
                {(source ? databasePrompts(Object.keys(source.schemas)) : promptSuggestions).map((suggestion) => (
                  <Button key={suggestion.label} onClick={() => setPrompt(suggestion.prompt)} size="sm" type="button" variant="outline">
                    {suggestion.label}
                  </Button>
                ))}
                {!source && <DatabaseMenu disabled={isThinking || conversationLoading} label="Start from my database" onError={setDatabaseError} onSchema={attachSource} side="bottom" />}
              </div>
              {databaseError && <StatusMessage tone="destructive" className="mt-3">{databaseError}</StatusMessage>}
            </div>
          </main>
        ) : (
          <main className="flex min-h-0 flex-1 flex-col">
            <MessageScrollerProvider autoScroll>
              <MessageScroller className="flex-1">
                <MessageScrollerViewport>
                  <MessageScrollerContent className="mx-auto w-full max-w-3xl px-5 py-8 sm:px-8 sm:py-10">
                    {messages.map((message, index) => {
                      const text = message.parts
                        .filter((part) => part.type === "text")
                        .map((part) => part.text)
                        .join("");
                      // A reply can hold several scenarios (one card each) and a brainstormed shortlist.
                      const scenarioCards = message.parts.flatMap((part) => part.type === "data-scenario"
                        && part.data?.workflow?.length >= 2
                        && part.data.rules?.length > 0
                        && Object.keys(part.data.schemas ?? {}).length > 0
                        ? [{ draftId: draftIdOf(part.id), scenario: part.data }]
                        : []);
                      const scenario = scenarioCards[0]?.scenario;
                      const shortlist = message.parts.find((part) => part.type === "data-shortlist")?.data.ideas;
                      const runsFor = (draftId?: string) => chatRuns.filter((run) => run.messageId === message.id
                        && (draftId === undefined || (run.draftId ?? scenarioCards[0]?.draftId) === draftId));
                      const sourceName = messages.slice(0, index).reverse().find(item => item.role === "user")?.parts.filter(part => part.type === "text").map(part => part.text).join(" ").match(/Database schema context \(([^;]*); [^)]*output CSV\):/)?.[1] ?? "Chat instructions";
                      const isStreamingThis = status === "streaming" && index === messages.length - 1 && message.role === "assistant";

                      return (
                        <MessageScrollerItem
                          key={message.id}
                          messageId={message.id}
                          // Only the newest message you sent anchors the view: when a reply replaces "Thinking…",
                          // the scroller otherwise jumps to the oldest user message it hasn't shown yet.
                          scrollAnchor={message.role === "user" && index === lastUserIndex}
                        >
                          <Message align={message.role === "user" ? "end" : "start"}>
                            {message.role === "assistant" && (
                              <MessageAvatar className={AGENT_AVATAR_CLASS}>
                                {/* ponytail: only the newest reply animates; a long chat doesn't run a canvas per message. */}
                                <AgentAvatar paused={index !== messages.length - 1} />
                              </MessageAvatar>
                            )}
                            <MessageContent>
                              <Bubble align={message.role === "user" ? "end" : "start"} className={scenario || shortlist ? "w-full" : undefined} variant={message.role === "user" ? "secondary" : "ghost"}>
                                <BubbleContent className={scenario || shortlist ? "w-full" : undefined}>
                                  {message.role === "user" && message.parts.some((part) => part.type === "file") && (
                                    <ul aria-label="Attached templates" className="mb-2 flex flex-wrap justify-end gap-1.5">
                                      {message.parts.flatMap((part, partIndex) => part.type === "file" ? [
                                        <li key={partIndex} className="max-w-full truncate rounded-md border bg-card px-2 py-1 text-xs font-medium">Template: {part.filename ?? "document"}</li>,
                                      ] : [])}
                                    </ul>
                                  )}
                                  <CleanMessageText
                                    text={text}
                                    isStreaming={isStreamingThis}
                                    isUser={message.role === "user"}
                                    hasScenario={Boolean(scenario)}
                                  />
                                  <div className="flex flex-col gap-6">
                                    {scenarioCards.map((card) => (
                                      <Fragment key={card.draftId}>
                                        <ScenarioCard
                                          sourceName={sourceName}
                                          messageId={message.id}
                                          onEdit={(nextScenario, messageId) => openEditor(nextScenario, messageId, card.draftId)}
                                          onGenerate={(nextScenario) => startGeneration(nextScenario, message.id, card.draftId)}
                                          scenario={card.scenario}
                                          savedId={savedScenarioId(message.id, card.draftId)}
                                          superseded={newestCardMessage[card.draftId] !== message.id}
                                          onAddCheck={() => setPrompt("Add a check that ")}
                                        />
                                        {message.parts.map((part) => part.type === "data-evaluation-changes" && part.data?.draftId === card.draftId ? (
                                          <EvaluationChangeList
                                            canUndo={newestCardMessage[card.draftId] === message.id}
                                            changes={part.data}
                                            key={part.id ?? card.draftId}
                                            onUndo={() => undoTestChanges(message.id, card.draftId, card.scenario, part.data.before)}
                                          />
                                        ) : null)}
                                        {runsFor(card.draftId).map((run) => <GenerationRunCard currentScenario={latestDraft[card.draftId]} key={run.jobId} database={source} run={run} />)}
                                      </Fragment>
                                    ))}
                                    {scenarioCards.length === 0 && runsFor().map((run) => <GenerationRunCard key={run.jobId} database={source} run={run} />)}
                                    {shortlist && shortlist.length > 0 && (
                                      <ScenarioShortlist
                                        disabled={index !== messages.length - 1 || isThinking}
                                        ideas={shortlist}
                                        onCreate={(picked) => void submitPrompt(shortlistRequest(picked))}
                                      />
                                    )}
                                  </div>
                                </BubbleContent>
                              </Bubble>
                            </MessageContent>
                          </Message>
                        </MessageScrollerItem>
                      );
                    })}
                    {unanswered && status === "ready" && !isAwaitingResponse && messages.at(-1)?.role === "user" && (
                      <MessageScrollerItem messageId="unanswered-note" scrollAnchor>
                        <StatusMessage tone="warning">
                          This message didn’t get a reply; the server may have restarted while answering.{" "}
                          <button className="font-semibold text-link underline decoration-[1.5px] underline-offset-3" onClick={() => setPrompt(typedText(messages.at(-1)))} type="button">Put it back in the message box</button> to send it again.
                        </StatusMessage>
                      </MessageScrollerItem>
                    )}
                    {(status === "submitted" || isAwaitingResponse) && (
                      <MessageScrollerItem messageId="thinking-indicator" scrollAnchor>
                          <Message align="start">
                          <MessageAvatar className={AGENT_AVATAR_CLASS}>
                            <AgentAvatar working />
                          </MessageAvatar>
                          <MessageContent>
                            <Bubble align="start" className="w-full" variant="ghost">
                              <BubbleContent className="w-full">
                                <div className="flex items-center gap-2 py-1 text-xs text-muted-foreground">
                                  <span className="shimmer" aria-live="polite">{agentStatus ?? "Thinking…"}</span>
                                </div>
                              </BubbleContent>
                            </Bubble>
                          </MessageContent>
                        </Message>
                      </MessageScrollerItem>
                    )}
                  </MessageScrollerContent>
                </MessageScrollerViewport>
                <MessageScrollerButton />
              </MessageScroller>
            </MessageScrollerProvider>
            <div className="shrink-0 border-t bg-background px-5 py-4">
              <div className="mx-auto w-full max-w-3xl">
                {source && justAttached && !prompt.trim() && !isThinking && (
                  <div aria-label={`Suggested prompts for ${source.name}`} className="mb-3 flex flex-wrap gap-2" role="group">
                    {databasePrompts(Object.keys(source.schemas)).map((suggestion) => (
                      <Button key={suggestion.label} onClick={() => setPrompt(suggestion.prompt)} size="sm" type="button" variant="outline">
                        {suggestion.label}
                      </Button>
                    ))}
                  </div>
                )}
                <div className="flex items-end gap-2">
                  <PromptComposer compact disabled={isThinking || conversationLoading || (!!conversationId && loadedConversationId !== conversationId)} isLoading={isThinking} onChange={setPrompt} onReferenceAttachment={setReferenceAttachment} templates={templates} onTemplate={(template) => setTemplates((current) => [...current, template])} onRemoveTemplate={(id) => setTemplates((current) => current.filter((template) => template.id !== id))} onSubmit={submitPrompt} onStop={() => { stop(); setIsAwaitingResponse(false); }} referenceFileName={referenceAttachment?.fileName} schemaSourceLabel={source ? `${source.name} · ${Object.keys(source.schemas).length} ${Object.keys(source.schemas).length === 1 ? "table" : "tables"}` : undefined} onClearSchemaSource={() => attachSource(null)} onSchemaSource={attachSource} value={prompt} />
                </div>
                {error && !isAwaitingResponse && <p className="mt-2 text-xs text-destructive">{error.message}</p>}
              </div>
            </div>
          </main>
        )}
    </AppShell>
  );
}
