import { useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  AlertCircleIcon,
  ArrowUpRight01Icon,
  CheckmarkCircle02Icon,
  Download01Icon,
  InformationCircleIcon,
  MinusSignCircleIcon,
  SecurityCheckIcon,
} from "@hugeicons/core-free-icons";

import { Badge } from "~/components/ui/badge";
import { StatusBadge } from "~/components/studio/status";
import { Button } from "~/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "~/components/ui/card";
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "~/components/ui/empty";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "~/components/ui/table";
import { failedMustPass, mustPassLabel, withheldBy as filesWithheldBy } from "~/lib/evaluations";
import type { JobStats } from "~/lib/studio-types";
import { useTheme } from "~/lib/theme-provider";

type EvaluationMetric = JobStats["evaluationMetrics"][number];
type DisplayStatus = EvaluationMetric["status"] | "not_applicable";

const statusPresentation = {
  pass: {
    tone: "success",
    sign: "done",
    icon: CheckmarkCircle02Icon,
    label: "Pass",
  },
  fail: {
    tone: "destructive",
    sign: "failed",
    icon: AlertCircleIcon,
    label: "Fail",
  },
  not_evaluated: {
    tone: "neutral",
    sign: "waiting",
    icon: MinusSignCircleIcon,
    label: "Not evaluated",
  },
  not_applicable: {
    tone: "neutral",
    sign: "waiting",
    icon: InformationCircleIcon,
    label: "Not applicable",
  },
} as const satisfies Record<string, { tone: "success" | "destructive" | "warning" | "neutral"; sign: "done" | "failed" | "waiting"; icon: unknown; label: string }>;

function displayStatus(metric: EvaluationMetric): DisplayStatus {
  if (metric.key === "referential_integrity" && metric.value.toLowerCase() === "not applicable") {
    return "not_applicable";
  }
  return metric.status;
}

// A run can flag thousands of rows; drawing them all at once froze the page.
const VIOLATIONS_PAGE = 200;

export function EvaluationReport({ stats, jobId }: { stats?: JobStats; jobId?: string }) {
  const { resolvedTheme } = useTheme();
  const [shownViolations, setShownViolations] = useState(VIOLATIONS_PAGE);

  if (!stats || !jobId) {
    return (
      <Card>
        <CardContent>
          <Empty>
            <EmptyHeader>
              <EmptyMedia variant="icon"><HugeiconsIcon icon={SecurityCheckIcon} strokeWidth={2} /></EmptyMedia>
              <EmptyTitle>No evaluation report yet</EmptyTitle>
              <EmptyDescription>Evaluation runs automatically after generation and produces a quality-gate report.</EmptyDescription>
            </EmptyHeader>
          </Empty>
        </CardContent>
      </Card>
    );
  }

  const failed = stats.evaluationMetrics.filter((metric) => metric.status === "fail");
  const withheldBy = filesWithheldBy(stats);
  const mustPassFailed = failedMustPass(stats);
  const serious = withheldBy.length > 0 || mustPassFailed.length > 0;
  const reportPassed = stats.evaluationResult === "pass";
  const reportFailed = stats.evaluationResult === "fail";

  return (
    <Card>
      <CardHeader>
        <div className="flex items-start justify-between gap-3">
          <div>
            <CardTitle>Evaluation report</CardTitle>
            <CardDescription>{stats.recordsGenerated.toLocaleString()} rows generated and checked in {stats.durationSeconds}s.</CardDescription>
          </div>
          <StatusBadge tone={reportFailed ? "destructive" : reportPassed ? "success" : "warning"}>
            {stats.evaluationResult === "partial" ? "Partial evaluation" : reportPassed ? "Passed" : reportFailed ? "Failed" : stats.evaluationResult}
          </StatusBadge>
        </div>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {failed.length > 0 && (
          <section
            className={serious ? "rounded-xl border border-destructive/40 bg-destructive/5 p-4" : "rounded-xl border border-warning/40 bg-warning/5 p-4"}
            role="alert"
          >
            <div className="flex items-start gap-3">
              <HugeiconsIcon className={serious ? "mt-0.5 shrink-0 text-destructive" : "mt-0.5 shrink-0 text-warning"} icon={AlertCircleIcon} strokeWidth={2} />
              <div className="min-w-0">
                <h3 className="font-semibold">
                  {withheldBy.length
                    ? `Files withheld: ${withheldBy.map((metric) => metric.label).join(", ")} must pass`
                    : mustPassFailed.length
                      ? `Failed: ${mustPassFailed.map(mustPassLabel).join(", ")} must pass`
                      : `${failed.length} evaluation${failed.length === 1 ? "" : "s"} failed. The files were kept`}
                </h3>
                <p className="mt-1 text-sm text-muted-foreground">
                  {withheldBy.length
                    ? "A must-pass evaluation failed, so this older run did not save the data. Fix the scenario or turn off Must pass for it, then generate again."
                    : mustPassFailed.length
                      ? "The files were kept so you can see what went wrong, but a must-pass evaluation failed: check the failures below before using this data."
                      : "None of the failed evaluations must pass, so you can download the data and review the failures below."}
                </p>
                <ul className="mt-2 flex flex-col gap-1 text-sm">
                  {failed.map((metric) => (
                    <li key={metric.key}><span className="font-medium">{metric.label}</span>: {metric.value}</li>
                  ))}
                </ul>
              </div>
            </div>
          </section>
        )}

        {!!Object.keys(stats.pathCounts).length && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium">Scenario paths</span>
            {Object.entries(stats.pathCounts).map(([path, count]) => (
              <Badge key={path} variant="outline">{path} · {count.toLocaleString()}</Badge>
            ))}
          </div>
        )}
        {!!stats.pathCoverage?.length && (
          <div className="flex flex-col gap-2">
            <h3 className="text-sm font-semibold">Scenario path coverage</h3>
            <Table>
              <TableHeader><TableRow><TableHead>Path</TableHead><TableHead>Expected</TableHead><TableHead>Actual</TableHead><TableHead>Status</TableHead><TableHead>Detail</TableHead></TableRow></TableHeader>
              <TableBody>
                {stats.pathCoverage.map((path) => (
                  <TableRow key={path.path}>
                    <TableCell className="font-medium">{path.path}</TableCell>
                    <TableCell className="tabular-nums">{path.expectedInstances.toLocaleString()}</TableCell>
                    <TableCell className="tabular-nums">{path.actualInstances.toLocaleString()}</TableCell>
                    <TableCell><StatusBadge sign={statusPresentation[path.status].sign} tone={statusPresentation[path.status].tone}>{statusPresentation[path.status].label}</StatusBadge></TableCell>
                    <TableCell className="max-w-xs whitespace-normal text-muted-foreground">{path.detail}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
        <dl className="grid gap-3 sm:grid-cols-3">
          <div className="border-l pl-3"><dt className="text-xs text-muted-foreground">Causal consistency</dt><dd className="mt-1 text-lg font-semibold tabular-nums">{stats.causalIntegrity}</dd></div>
          <div className="border-l pl-3"><dt className="text-xs text-muted-foreground">Referential integrity</dt><dd className="mt-1 text-lg font-semibold tabular-nums">{stats.referentialIntegrity}</dd></div>
          <div className="border-l pl-3"><dt className="text-xs text-muted-foreground">Total violations</dt><dd className="mt-1 text-lg font-semibold tabular-nums">{stats.flaggedRecords}</dd></div>
        </dl>
        {!!stats.varietyWarnings?.length && (
          <div className="flex flex-col gap-1 rounded-xl border border-dashed p-3" role="note">
            <h3 className="text-sm font-medium">Few different values</h3>
            <ul className="flex list-disc flex-col gap-1 pl-4 text-xs text-muted-foreground">
              {stats.varietyWarnings.map((warning) => (
                <li key={`${warning.table}.${warning.column}`}>
                  {warning.table}.{warning.column}: {warning.distinct.toLocaleString()} different values in {warning.rows.toLocaleString()} rows.
                  {" "}Choose the ready-made “{warning.label}” for it in Schema.
                </li>
              ))}
            </ul>
          </div>
        )}
        <div className="flex items-center justify-between gap-3">
          <h3 className="text-sm font-medium">Evaluations</h3>
          <span className="text-xs text-muted-foreground">A failed must-pass evaluation marks the run Failed</span>
        </div>
        <Table>
          <TableHeader>
            <TableRow><TableHead>Metric</TableHead><TableHead>Status</TableHead><TableHead>Value</TableHead><TableHead>Violations</TableHead><TableHead>Detail</TableHead></TableRow>
          </TableHeader>
          <TableBody>
            {stats.evaluationMetrics.map((metric) => {
              const status = displayStatus(metric);
              const presentation = statusPresentation[status];
              return (
                <TableRow className={metric.status === "not_evaluated" ? "bg-muted/20" : undefined} key={metric.key}>
                  <TableCell className="font-medium">
                    {metric.label}
                    {metric.mustPass && <Badge className="ml-2" variant="outline">Must pass</Badge>}
                  </TableCell>
                  <TableCell>
                    <StatusBadge sign={presentation.sign} tone={presentation.tone}>
                      {presentation.label}
                    </StatusBadge>
                  </TableCell>
                  <TableCell className="tabular-nums">{metric.value}</TableCell>
                  <TableCell className="tabular-nums">{metric.violations}</TableCell>
                  <TableCell className="max-w-xs whitespace-normal text-muted-foreground">{metric.detail}</TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
        {stats.violations && stats.violations.length > 0 && (
          <div className="flex flex-col gap-2 pt-2 border-t">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-destructive">
                Evaluation violations ({stats.violations.length})
              </span>
            </div>
            <div className="rounded-md border overflow-x-auto max-h-60 overflow-y-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Table</TableHead>
                    <TableHead>Row / Instance</TableHead>
                    <TableHead>Rule</TableHead>
                    <TableHead>Error</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {stats.violations.slice(0, shownViolations).map((v, i) => (
                    <TableRow key={i}>
                      <TableCell className="font-mono text-xs">{v.table}</TableCell>
                      <TableCell className="font-mono text-xs">{String(v.row)}</TableCell>
                      <TableCell className="font-medium text-xs">{v.rule}</TableCell>
                      <TableCell className="text-xs text-muted-foreground whitespace-normal">{v.error}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
            {stats.violations.length > shownViolations && (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs text-muted-foreground">Showing {shownViolations.toLocaleString()} of {stats.violations.length.toLocaleString()}. Download JSON for all of them.</span>
                <Button onClick={() => setShownViolations((count) => count + 1000)} size="sm" type="button" variant="outline">
                  Show {Math.min(1000, stats.violations.length - shownViolations).toLocaleString()} more
                </Button>
              </div>
            )}
          </div>
        )}
      </CardContent>
      <CardFooter className="flex-wrap justify-end gap-2">
        <Button onClick={() => window.open(`/api/evaluation/${jobId}/report?format=json`, "_blank")} type="button" variant="outline">
          <HugeiconsIcon data-icon="inline-start" icon={Download01Icon} strokeWidth={2} />Download JSON
        </Button>
        <Button onClick={() => window.open(`/api/evaluation/${jobId}/report?format=html`, "_blank")} type="button" variant="outline">
          <HugeiconsIcon data-icon="inline-start" icon={Download01Icon} strokeWidth={2} />Download HTML
        </Button>
        <Button onClick={() => window.open(`/api/jobs/${jobId}/evaluation-report?theme=${resolvedTheme}`, "_blank")} type="button">
          <HugeiconsIcon data-icon="inline-start" icon={ArrowUpRight01Icon} strokeWidth={2} />View Evaluation Report
        </Button>
      </CardFooter>
    </Card>
  );
}
