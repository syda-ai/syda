/**
 * Strips raw markdown syntax tokens (###, **, *, `, etc.) so assistant responses
 * render as crisp, clean plain text without visual clutter.
 */
export function cleanMarkdown(raw: string): string {
  if (!raw) return "";
  let text = raw;
  // Replace markdown header lines (e.g. "### Key Scenario Configurations:") with clean headers
  text = text.replace(/^#{1,6}\s*(.+?):?\s*$/gm, "$1:");
  text = text.replace(/\s*#{1,6}\s+/g, "\n\n");
  // Remove bold and italics: **text**, *text*, __text__, _text_
  text = text.replace(/\*\*([^*]+)\*\*/g, "$1");
  text = text.replace(/\*([^*]+)\*/g, "$1");
  // Only markers outside a word, so snake_case names like claim_id survive.
  text = text.replace(/(?<!\w)__([^_\n]+)__(?!\w)/g, "$1");
  text = text.replace(/(?<!\w)_([^_\n]+)_(?!\w)/g, "$1");
  // Remove code backticks: `code` -> code
  text = text.replace(/`([^`]+)`/g, "$1");
  // Clean markdown bullet prefixes (* item or - item) to clean bullets
  text = text.replace(/^(\s*)[-*]\s+/gm, "$1• ");
  // Strip blockquote markers
  text = text.replace(/^>\s*/gm, "");
  // Normalize excess consecutive newlines
  text = text.replace(/\n{3,}/g, "\n\n");
  return text.trim();
}
