import type { ReadyMadeGroup } from "./studio-types";

/** The ready-made generator a field name usually wants ("zip_code" → us_address.zip). */
export function suggestedGenerator(groups: ReadyMadeGroup[], fieldName: string): string | undefined {
  const name = fieldName.toLowerCase();
  for (const group of groups) for (const field of group.fields) if (field.hints.includes(name)) return field.name;
  return undefined;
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
