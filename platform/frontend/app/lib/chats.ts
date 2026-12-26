import { statusHint } from "./http-errors.ts";
/** The server caps chat names at this length. */
export const CHAT_NAME_MAX = 160;

const CHANGED = "syda:conversations-changed";

/** Rename a chat, then let every open list and the chat itself pick the new name up. */
export async function renameChat(id: string, title: string) {
  const response = await fetch(`/api/conversations/${id}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!response.ok) throw new Error(response.status === 404 ? "This chat no longer exists." : `Could not rename chat. ${statusHint(response.status)}`);
  window.dispatchEvent(new CustomEvent(CHANGED, { detail: { id, title } }));
}

/** Runs when a chat is renamed in this tab. Returns the cleanup for an effect. */
export function onChatRenamed(listener: (chat: { id: string; title: string }) => void) {
  const handle = (event: Event) => {
    const detail = (event as CustomEvent<{ id: string; title: string } | null>).detail;
    if (detail?.title) listener(detail);
  };
  window.addEventListener(CHANGED, handle);
  return () => window.removeEventListener(CHANGED, handle);
}

/** "Dec 16, 7:24 PM" for a chat that shares its name with another one, with the year when it isn't this one. */
export function chatStarted(startedAt: string) {
  const date = new Date(startedAt);
  const year = date.getFullYear() === new Date().getFullYear() ? undefined : "numeric";
  return date.toLocaleString(undefined, { year, month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}
