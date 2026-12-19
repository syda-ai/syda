export interface PromptSuggestion { label: string; prompt: string }

/** "the customers table", "the customers, orders and payments tables", "the 9 tables (customers, orders, payments and 6 more)". */
export function describeTables(tables: string[]): string {
  if (tables.length === 0) return "these tables";
  if (tables.length === 1) return `the ${tables[0]} table`;
  if (tables.length <= 4) return `the ${tables.slice(0, -1).join(", ")} and ${tables[tables.length - 1]} tables`;
  return `the ${tables.length} tables (${tables.slice(0, 3).join(", ")} and ${tables.length - 3} more)`;
}

/** What to ask once a database's tables are attached to a chat. Each only fills the message box. */
export function databasePrompts(tables: string[]): PromptSuggestion[] {
  const these = describeTables(tables);
  const they = tables.length === 1 ? "it allows" : "they allow";
  return [
    {
      label: "Fill these tables",
      prompt: `Fill ${these} with realistic test data. Keep the proportions between tables that the database already has, and use the codes and statuses it already uses.`,
    },
    {
      label: "Suggest scenarios",
      prompt: `Look at ${these} and suggest scenarios worth testing.`,
    },
    {
      label: "Test edge cases",
      prompt: `Make data for ${these} that tests the edge cases ${they}: values at their limits, empty optional fields and rare statuses.`,
    },
  ];
}
