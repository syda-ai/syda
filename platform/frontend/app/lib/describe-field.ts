/** A schema field definition in plain words, e.g. "integer · primary key" or "foreign key → Customer.id · required". */
export function describeField(definition: unknown): string {
  if (typeof definition === "string") return definition;
  if (!definition || typeof definition !== "object") return String(definition ?? "");
  const field = definition as Record<string, unknown>;
  const rules = { ...field, ...(typeof field.constraints === "object" && field.constraints ? field.constraints as Record<string, unknown> : {}) };
  const references = field.references as { schema?: string; field?: string } | undefined;
  const parts = [references?.schema ? `foreign key → ${references.schema}.${references.field ?? "id"}` : String(field.type ?? "text")];
  if (rules.primary_key) parts.push("primary key");
  else if (rules.not_null || rules.nullable === false) parts.push("required");
  if (rules.unique && !rules.primary_key) parts.push("unique");
  if (Array.isArray(rules.enum)) parts.push(`one of ${rules.enum.join(", ")}`);
  if (rules.min !== undefined && rules.max !== undefined) parts.push(`${rules.min} to ${rules.max}`);
  else if (rules.min !== undefined) parts.push(`at least ${rules.min}`);
  else if (rules.max !== undefined) parts.push(`at most ${rules.max}`);
  if (rules.decimals !== undefined) parts.push(`${rules.decimals} decimals`);
  if (typeof field.generator === "string" && field.generator) parts.push(`ready-made ${field.generator}`);
  if (typeof field.description === "string" && field.description) parts.push(field.description);
  return parts.join(" · ");
}
