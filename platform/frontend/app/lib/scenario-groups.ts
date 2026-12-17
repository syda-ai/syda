import type { SavedScenario } from "./studio-types";

export interface ScenarioGroup {
  /** The chat these were designed in, when it holds two or more of the listed scenarios. */
  chat?: { id: string; title: string };
  scenarios: SavedScenario[];
}

/**
 * Scenarios in the order given (newest first), with the ones designed in the same chat kept together
 * at the place of the newest. Neighbours that share no chat form one group without a heading.
 */
export function groupScenarios(scenarios: SavedScenario[]): ScenarioGroup[] {
  const perChat = new Map<string, number>();
  for (const { chat } of scenarios) if (chat) perChat.set(chat.id, (perChat.get(chat.id) ?? 0) + 1);
  const groups: ScenarioGroup[] = [];
  for (const scenario of scenarios) {
    const chat = scenario.chat && (perChat.get(scenario.chat.id) ?? 0) > 1 ? scenario.chat : undefined;
    const group = chat ? groups.find((item) => item.chat?.id === chat.id) : groups.at(-1)?.chat ? undefined : groups.at(-1);
    if (group) group.scenarios.push(scenario);
    else groups.push({ chat, scenarios: [scenario] });
  }
  return groups;
}
