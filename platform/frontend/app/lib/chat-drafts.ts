import type { ScenarioConfiguration, ScenarioIdea } from "./studio-types";

/** A chat can hold several scenarios. Each scenario card's part id says which: "scenario-<draftId>". */
export const MAIN_DRAFT = "main";
const PREFIX = "scenario-";

/** Chats from before several scenarios used the part id "scenario": their one draft is "main". */
export function draftIdOf(partId: string | undefined): string {
  return partId && partId.startsWith(PREFIX) && partId.length > PREFIX.length ? partId.slice(PREFIX.length) : MAIN_DRAFT;
}

type Part = { type: string; id?: string; data?: unknown };
type ChatMessage = { id: string; role: string; parts: Part[] };
export type SavedDraft = { draftId: string; scenarioId?: string | null; scenario: ScenarioConfiguration };

/**
 * Show each draft's saved version (e.g. edits from the scenario editor) on its newest card.
 * Older chats keep one draft, which goes on the newest reply.
 */
export function applySavedDrafts<M extends ChatMessage>(
  messages: M[],
  saved: { scenarioDrafts?: SavedDraft[] | null; scenarioDraft?: ScenarioConfiguration | null },
  newId: () => string = () => crypto.randomUUID(),
): M[] {
  const result = [...messages];
  if (saved.scenarioDrafts?.length) {
    for (const draft of saved.scenarioDrafts) {
      for (let index = result.length - 1; index >= 0; index -= 1) {
        const parts = result[index].parts;
        const at = parts.findIndex((part) => part.type === "data-scenario" && draftIdOf(part.id) === draft.draftId);
        if (at < 0) continue;
        result[index] = { ...result[index], parts: parts.map((part, i) => i === at ? { ...part, data: draft.scenario } : part) };
        break;
      }
    }
    return result;
  }
  if (!saved.scenarioDraft) return result;
  let assistantIndex = -1;
  for (let index = result.length - 1; index >= 0; index -= 1) {
    if (result[index].role === "assistant") { assistantIndex = index; break; }
  }
  const assistant = assistantIndex >= 0 ? result[assistantIndex] : ({ id: newId(), role: "assistant", parts: [] } as unknown as M);
  const parts = assistant.parts.filter((part) => part.type !== "data-scenario");
  parts.push({ type: "data-scenario", id: "scenario", data: saved.scenarioDraft });
  const restored = { ...assistant, parts };
  if (assistantIndex >= 0) result[assistantIndex] = restored;
  else result.push(restored);
  return result;
}

/**
 * The message holding each draft's newest card. Only that card can be edited or generated:
 * an older card shows an earlier version, and saving it would undo the later changes.
 */
export function newestCards(messages: ChatMessage[]): Record<string, string> {
  const newest: Record<string, string> = {};
  for (const message of messages) {
    for (const part of message.parts) {
      if (part.type === "data-scenario") newest[draftIdOf(part.id)] = message.id;
    }
  }
  return newest;
}

/** The message sent when the user picks ideas from a brainstormed shortlist. */
export function shortlistRequest(ideas: ScenarioIdea[]): string {
  const lines = ideas.map((idea, index) => `${index + 1}. ${idea.title}${idea.description ? ` — ${idea.description}` : ""}`);
  return `Create ${ideas.length === 1 ? "this scenario" : `these ${ideas.length} scenarios`}, one for each:\n${lines.join("\n")}`;
}

/** What a reply changed in a scenario's evaluations ("data-evaluation-changes"), and how to undo it. */
export type EvaluationChange = { action: "added" | "changed" | "removed" | "setting"; label: string; mode?: string };
export type EvaluationChanges = {
  draftId: string;
  changes: EvaluationChange[];
  before: { checks?: unknown[]; evaluations?: Record<string, unknown>; documentReviews?: unknown[] };
  /** Checks that now can't all pass, in plain words. */
  conflicts?: string[];
  undone?: boolean;
};

/** After Undo: the reply's card shows the restored scenario and its change list is marked undone. */
export function withUndoneChanges<M extends ChatMessage>(
  messages: M[], messageId: string, draftId: string, restored: ScenarioConfiguration,
): M[] {
  return messages.map((message) => message.id !== messageId ? message : {
    ...message,
    parts: message.parts.map((part) => {
      if (part.type === "data-scenario" && draftIdOf(part.id) === draftId) return { ...part, data: restored };
      if (part.type === "data-evaluation-changes" && (part.data as EvaluationChanges | undefined)?.draftId === draftId) {
        return { ...part, data: { ...(part.data as EvaluationChanges), undone: true } };
      }
      return part;
    }),
  });
}

/** Each draft's newest version in the chat, e.g. to re-test an earlier run with the scenario's current tests. */
export function latestScenarios(messages: ChatMessage[]): Record<string, ScenarioConfiguration> {
  const latest: Record<string, ScenarioConfiguration> = {};
  for (const message of messages) {
    for (const part of message.parts) {
      if (part.type === "data-scenario" && part.data) latest[draftIdOf(part.id)] = part.data as ScenarioConfiguration;
    }
  }
  return latest;
}
