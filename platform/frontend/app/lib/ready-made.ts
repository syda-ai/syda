import type { ReadyMadeGroup } from "./studio-types";

const US_TO_ANY_COUNTRY: Record<string, string> = {
  state: "region", state_name: "region", zip: "postcode",
};

/**
 * The ready-made generator a field name usually wants ("zip_code" → us_address.zip).
 * In a table with a country column (or one already on address.*), place fields
 * get the any-country address instead ("zip_code" → address.postcode).
 */
export function suggestedGenerator(groups: ReadyMadeGroup[], fieldName: string, tableFields: Record<string, unknown> = {}): string | undefined {
  const name = fieldName.toLowerCase();
  let found: string | undefined;
  for (const group of groups) {
    for (const field of group.fields) if (field.hints.includes(name)) { found = field.name; break; }
    if (found) break;
  }
  if (!found?.startsWith("us_address.")) return found;
  const anyCountry = Object.entries(tableFields).some(([key, definition]) => {
    const generator = definition && typeof definition === "object" ? (definition as { generator?: unknown }).generator : undefined;
    return key.toLowerCase() === "country" || (typeof generator === "string" && generator.startsWith("address."));
  });
  if (!anyCountry) return found;
  const part = found.slice("us_address.".length);
  const target = `address.${US_TO_ANY_COUNTRY[part] ?? part}`;
  return groups.some((g) => g.fields.some((f) => f.name === target)) ? target : found;
}

/** A field definition with `generator` set (or removed), keeping its type, description and constraints. */
export function withGenerator(definition: unknown, generator: string | undefined, type?: string): unknown {
  const base: Record<string, unknown> = definition && typeof definition === "object"
    ? { ...(definition as Record<string, unknown>) }
    : { type: typeof definition === "string" ? definition : "text" };
  if (generator) {
    base.generator = generator;
    if (type) base.type = type;
  } else {
    delete base.generator;
  }
  const keys = Object.keys(base);
  return keys.length === 1 && keys[0] === "type" ? base.type : base;
}
