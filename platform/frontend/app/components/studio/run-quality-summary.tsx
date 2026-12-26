import { AlertCircleIcon, CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { StatusBadge } from "~/components/studio/status";
import { failedMustPass, mustPassLabel, withheldBy as filesWithheldBy } from "~/lib/evaluations";
import type { JobStats, ScenarioConfiguration } from "~/lib/studio-types";
import { codeColumnsSummary } from "~/lib/generation-settings";

type RunQualitySummaryProps = {
  stats?: JobStats;
  scenario: ScenarioConfiguration;
  presentation?: "default" | "run-detail";
};

export function RunQualitySummary({
  stats,
  scenario,
  presentation = "default",
}: RunQualitySummaryProps) {
  if (!stats) return <p className="text-xs text-muted-foreground">Row counts and validation results are not available yet.</p>;

  if (presentation === "run-detail") {
    return (
      <section className="rounded-xl border p-4" aria-label="Generation results summary">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="text-sm font-medium">Data generation complete</h3>
            <p className="mt-1 text-xs text-muted-foreground">
              {scenario.recordCount.toLocaleString()} requested scenario instances generated {stats.recordsGenerated.toLocaleString()} rows across {Object.keys(stats.tableRowCounts).length.toLocaleString()} tables.
            </p>
            {codeColumnsSummary(stats.codeColumns) && <p className="mt-1 text-xs text-muted-foreground">{codeColumnsSummary(stats.codeColumns)}</p>}
          </div>
          <dl className="grid shrink-0 grid-cols-2 gap-x-8 gap-y-3 text-xs">
            <div>
              <dt className="text-muted-foreground">Generated rows</dt>
              <dd className="mt-1 text-lg font-semibold tabular-nums">{stats.recordsGenerated.toLocaleString()}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Scenario instances</dt>
              <dd className="mt-1 text-lg font-semibold tabular-nums">{scenario.recordCount.toLocaleString()}</dd>
            </div>
          </dl>
        </div>
      </section>
    );
  }

  const failures = stats.evaluationMetrics.filter(m => m.status === "fail");
  const unchecked = stats.evaluationMetrics.filter(m => m.status === "not_evaluated");
  const withheldBy = filesWithheldBy(stats);
  const mustPassFailed = failedMustPass(stats);
  const integrityPassed = stats.referentialIntegrity === "100%" || stats.referentialIntegrity === "100.0%";
  const evaluationLabel = stats.evaluationResult === "partial" ? "Partial evaluation" : `Evaluation ${stats.evaluationResult}`;

  return <section className="space-y-3 rounded-xl border p-3" aria-label="Generation results summary">
    <h3 className="text-sm font-medium">Generation results</h3>
    <dl className="grid grid-cols-2 gap-3 text-xs"><div><dt className="text-muted-foreground">Requested scenario instances</dt><dd className="mt-1 font-medium">{scenario.recordCount.toLocaleString()}</dd></div><div><dt className="text-muted-foreground">Generated rows across tables</dt><dd className="mt-1 font-medium">{stats.recordsGenerated.toLocaleString()}</dd></div></dl>
    <p className="text-xs text-muted-foreground">One scenario instance can create rows in several tables; conditional workflow paths can produce different table counts.</p>
    <div className="max-h-52 overflow-auto"><table className="w-full text-left text-xs [&_th]:p-2 [&_td]:p-2 [&_td]:border-t"><thead><tr><th>Table</th><th>Generated rows</th></tr></thead><tbody>{Object.entries(stats.tableRowCounts).map(([name, count]) => <tr key={name}><td className="break-all">{name}</td><td>{count.toLocaleString()}</td></tr>)}</tbody></table></div>
    <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3 text-xs">
      <span className={`inline-flex items-center gap-1.5 font-medium ${integrityPassed ? "text-foreground" : "text-destructive"}`}>
        <HugeiconsIcon
          className={integrityPassed ? "text-success" : "text-destructive"}
          icon={integrityPassed ? CheckmarkCircle02Icon : AlertCircleIcon}
          size={18}
          strokeWidth={2}
        />
        Relationship integrity {stats.referentialIntegrity}
      </span>
      <StatusBadge tone={stats.evaluationResult === "fail" ? "destructive" : stats.evaluationResult === "pass" ? "success" : "warning"}>
        {evaluationLabel}
      </StatusBadge>
    </div>

    {failures.length > 0 && (
      <div className={`text-xs ${withheldBy.length || mustPassFailed.length ? "text-destructive" : "text-warning"}`} role="alert">
        <span className="font-medium">
          {withheldBy.length
            ? `Files withheld: ${withheldBy.map((metric) => metric.label).join(", ")} must pass. `
            : mustPassFailed.length
              ? `Failed: ${mustPassFailed.map(mustPassLabel).join(", ")} must pass. Files kept; review them before use. `
              : "Needs review, files kept: "}
        </span>
        {failures.map((metric) => `${metric.label} (${metric.value})`).join(" · ")}
      </div>
    )}
    {stats.autoFix && stats.autoFix.retried > 0 && (
      <p className="text-xs text-muted-foreground">
        Auto-fix generated {stats.autoFix.retried.toLocaleString()} {stats.autoFix.retried === 1 ? "row" : "rows"} again: {stats.autoFix.fixed.toLocaleString()} now pass
        {stats.autoFix.stillFailing ? `, ${stats.autoFix.stillFailing.toLocaleString()} still break a check` : ""}.
      </p>
    )}
    {codeColumnsSummary(stats.codeColumns) && <p className="text-xs text-muted-foreground">{codeColumnsSummary(stats.codeColumns)}</p>}
    {unchecked.length > 0 && <p className="text-xs text-muted-foreground">Not evaluated: {unchecked.map(m => m.label).join(" · ")}</p>}
  </section>;
}
