import type { JobStats } from "./studio-types";

/** Runs from before must-pass evaluations withheld their files on any failed evaluation. */
export function beforeMustPass(stats: Pick<JobStats, "evaluationMetrics">): boolean {
  return stats.evaluationMetrics.every((metric) => metric.mustPass === undefined);
}
