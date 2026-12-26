import type { ScenarioConfiguration } from "./studio-types";
import { statusHint } from "./http-errors.ts";

/**
 * Create the saved scenario on first save, then update that same record. Returns its id.
 * With a conversationId the chat is linked to the scenario, so editor changes flow back into it;
 * draftId says which of the chat's scenarios it is.
 */
export async function saveScenario(
  scenario: ScenarioConfiguration,
  savedId?: string,
  fetchImpl: typeof fetch = fetch,
  conversationId?: string,
  draftId?: string,
): Promise<string> {
  const init = { headers: { "Content-Type": "application/json" }, body: JSON.stringify(scenario) };
  const query = conversationId
    ? `?conversationId=${encodeURIComponent(conversationId)}${draftId ? `&draftId=${encodeURIComponent(draftId)}` : ""}`
    : "";
  let response = savedId ? await fetchImpl(`/api/scenarios/${encodeURIComponent(savedId)}${query}`, { ...init, method: "PUT" }) : undefined;
  // The saved copy may have been deleted from the Scenarios list; recreate it instead of failing.
  if (!response || response.status === 404) response = await fetchImpl(`/api/scenarios${query}`, { ...init, method: "POST" });
  if (!response.ok) throw new Error(`Could not save scenario. ${statusHint(response.status)}`);
  return (await response.json() as { id: string }).id;
}
