import type { ScenarioConfiguration } from "~/lib/studio-types";

/** "order_items" → "order items", "PolicyHolder" → "policy holder". */
function words(name: string) {
  return name.replace(/[_-]+/g, " ").replace(/([a-z0-9])([A-Z])/g, "$1 $2").trim().toLowerCase();
}

function plural(noun: string) {
  if (/s$/.test(noun)) return noun;
  if (/[^aeiou]y$/.test(noun)) return `${noun.slice(0, -1)}ies`;
  if (/(x|ch|sh)$/.test(noun)) return `${noun}es`;
  return `${noun}s`;
}

function singular(noun: string) {
  if (/ies$/.test(noun)) return `${noun.slice(0, -3)}y`;
  if (/(x|ch|sh)es$/.test(noun)) return noun.slice(0, -2);
  if (/[^s]s$/.test(noun)) return noun.slice(0, -1);
  return noun;
}

/**
 * What one scenario instance is, named after the workflow's first table:
 * a "customers → orders" scenario makes customers, each with its own linked rows.
 */
export function instanceNoun(scenario: Pick<ScenarioConfiguration, "workflow">) {
  const first = scenario.workflow?.[0]?.trim();
  if (!first) return { one: "instance", many: "instances" };
  const name = words(first);
  return { one: singular(name), many: plural(name) };
}
