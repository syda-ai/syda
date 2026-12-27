export type ExportResult = { tablesExported: string[]; totalRows: number; dryRun?: boolean; notTested?: string[] };

/** One line on what an export (or a test write, rolled back) did. */
export function exportSummary(result: ExportResult): string {
  const rows = `${result.totalRows.toLocaleString("en-US")} rows to ${result.tablesExported.join(", ")}`;
  if (!result.dryRun) return `Exported ${rows}.`;
  const untested = result.notTested?.length ? ` Not tested: ${result.notTested.join(", ")} (new tables this database can't create in a test).` : "";
  return `Test passed: ${rows} fit this database. Nothing was written.${untested}`;
}
