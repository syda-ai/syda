import type { ReactNode } from "react";
import { cn } from "cn";

import { Badge } from "~/components/ui/badge";
import type { GenerationJob } from "~/lib/studio-types";

/* Linked status language. Every status is the Syda mark's tilted capsule plus a plain word:
   filled = done, broken = failed, half = needs review, hollow = waiting, dashed = needs setup,
   pulsing = working. The word is always shown, so colour and shape are never the only signal. */

export type Tone = "success" | "destructive" | "warning" | "neutral";
export type SignKind = "done" | "failed" | "review" | "waiting" | "needed" | "working";

const capsule = "M4.7 5.2h6.6a2.8 2.8 0 0 1 0 5.6H4.7a2.8 2.8 0 0 1 0-5.6z";

export function CapsuleSign({ kind, className }: { kind: SignKind; className?: string }) {
  const common = { className: cn("size-4 shrink-0", kind === "working" && "syda-pulse", className), viewBox: "0 0 16 16", "aria-hidden": true as const };
  if (kind === "failed") {
    return <svg {...common}><g transform="rotate(-40 8 8)" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M6.6 4.1H4.3a2.8 2.8 0 0 0 0 5.6h2.3" /><path d="M9.4 6.3h2.3a2.8 2.8 0 0 1 0 5.6H9.4" /></g></svg>;
  }
  return <svg {...common}><g transform="rotate(-40 8 8)">
    {kind === "done" ? <path d={capsule} fill="currentColor" /> : <path d={capsule} fill="none" stroke="currentColor" strokeWidth="1.8" strokeDasharray={kind === "needed" ? "2.6 2.1" : undefined} />}
    {kind === "review" && <path d="M4.7 5.2H8v5.6H4.7a2.8 2.8 0 0 1 0-5.6z" fill="currentColor" />}
  </g></svg>;
}

const signForTone: Record<Tone, SignKind> = { success: "done", destructive: "failed", warning: "review", neutral: "waiting" };

export function StatusBadge({ tone, sign, children, className }: { tone: Tone; sign?: SignKind; children: ReactNode; className?: string }) {
  return <Badge className={cn("pl-2", className)} variant={tone}><CapsuleSign kind={sign ?? signForTone[tone]} />{children}</Badge>;
}

export type StepState = "done" | "live" | "todo" | "failed" | "review";
export interface JobStatus { tone: Tone; sign: SignKind; label: string; steps: [StepState, StepState, StepState] }

/** Plain-language status for a generation run, plus the state of its three steps: design, generate, check. */
export function jobStatus(job: Pick<GenerationJob, "status" | "progress" | "stats">): JobStatus {
  const progress = Math.round(job.progress ?? 0);
  switch (job.status) {
    case "queued": return { tone: "neutral", sign: "waiting", label: "Queued", steps: ["todo", "todo", "todo"] };
    case "generating": return { tone: "neutral", sign: "working", label: `Generating ${progress}%`, steps: ["done", "live", "todo"] };
    case "validating":
    case "evaluating": return { tone: "neutral", sign: "working", label: `Checking ${progress}%`, steps: ["done", "done", "live"] };
    // "partial" means some checks had nothing to compare (no reference sample, or a check switched off), not that one failed.
    case "complete": return job.stats?.evaluationMetrics?.some((metric) => metric.mustPass && metric.status === "fail")
      ? { tone: "destructive", sign: "failed", label: "Failed", steps: ["done", "done", "failed"] }
      : job.stats?.evaluationResult === "fail"
      ? { tone: "warning", sign: "review", label: "Needs review", steps: ["done", "done", "review"] }
      : { tone: "success", sign: "done", label: "Complete", steps: ["done", "done", "done"] };
    case "failed": return progress >= 70
      ? { tone: "destructive", sign: "failed", label: "Failed", steps: ["done", "done", "failed"] }
      : { tone: "destructive", sign: "failed", label: "Failed", steps: ["done", "failed", "todo"] };
    case "cancelled": return { tone: "neutral", sign: "waiting", label: "Cancelled", steps: ["done", "todo", "todo"] };
    default: return { tone: "neutral", sign: "working", label: job.status.replaceAll("_", " "), steps: ["done", "live", "todo"] };
  }
}

export function JobStatusBadge({ job, className }: { job: Pick<GenerationJob, "status" | "progress" | "stats">; className?: string }) {
  const status = jobStatus(job);
  return <StatusBadge className={className} sign={status.sign} tone={status.tone}>{status.label}</StatusBadge>;
}

const stepClass: Record<StepState, string> = {
  done: "fill-success-fill stroke-success-fill",
  review: "fill-warning-fill stroke-warning-fill",
  failed: "fill-none stroke-destructive-fill [stroke-dasharray:8_5]",
  live: "fill-none stroke-foreground [stroke-dasharray:5_4] syda-march",
  todo: "fill-none stroke-input",
};
const stepNames = ["Design", "Generate", "Check"];

/** The Syda mark as a progress indicator: one capsule per step. */
export function RunMark({ job, className }: { job: Pick<GenerationJob, "status" | "progress" | "stats">; className?: string }) {
  const { steps } = jobStatus(job);
  const rects = [[1.5, 1.5, 8.5, 4.5], [11.5, 10.5, 18.5, 13.5], [1.5, 19.5, 8.5, 22.5]];
  return <svg aria-label={steps.map((step, index) => `${stepNames[index]}: ${step === "live" ? "in progress" : step === "todo" ? "not started" : step}`).join(", ")} className={cn("size-7 shrink-0", className)} role="img" viewBox="0 0 27 27">
    {rects.map(([x, y, cx, cy], index) => <rect className={stepClass[steps[index]]} height="6" key={index} rx="3" strokeWidth="3" transform={`rotate(-40 ${cx} ${cy})`} width="14" x={x} y={y} />)}
  </svg>;
}

/** The Syda mark. */
export function SydaMark({ className }: { className?: string }) {
  return <svg aria-hidden className={cn("size-6 shrink-0", className)} viewBox="0 0 27 27"><g fill="none" stroke="currentColor" strokeWidth="3.2">
    <rect height="6" rx="3" transform="rotate(-40 8.5 4.5)" width="14" x="1.5" y="1.5" />
    <rect height="6" rx="3" transform="rotate(-40 18.5 13.5)" width="14" x="11.5" y="10.5" />
    <rect height="6" rx="3" transform="rotate(-40 8.5 22.5)" width="14" x="1.5" y="19.5" />
  </g></svg>;
}

/** An inline message about something that just happened: an error, a success, a warning. */
export function StatusMessage({ tone, children, className, id }: { tone: Tone; children: ReactNode; className?: string; id?: string }) {
  const toneClass = { success: "bg-success-soft text-success", destructive: "bg-destructive-soft text-destructive", warning: "bg-warning-soft text-warning", neutral: "bg-neutral-soft text-neutral" }[tone];
  return <p className={cn("flex w-full items-start gap-2 rounded-lg px-3 py-2 text-sm font-medium", toneClass, className)} id={id} role={tone === "destructive" ? "alert" : "status"}>
    <CapsuleSign className="mt-0.5" kind={signForTone[tone]} /><span className="min-w-0 [overflow-wrap:anywhere]">{children}</span>
  </p>;
}
