import { useState } from "react";

import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Spinner } from "~/components/ui/spinner";
import type { EvaluationChanges } from "~/lib/chat-drafts";
import { retestRun, scenarioTests, type EvaluationMode, type TestItem } from "~/lib/evaluations";
import type { GenerationJob, ScenarioConfiguration } from "~/lib/studio-types";

const GROUPS: { mode: EvaluationMode; title: string; note: string }[] = [
  { mode: "must_pass", title: "Must pass", note: "the run is marked Failed if one fails" },
  { mode: "report", title: "Report only", note: "a failure is reported, the run needs review" },
  { mode: "off", title: "Off", note: "not tested" },
];

/** What a scenario tests on every run, on its chat card. Changes are made by asking in the chat or in the editor. */
export function ScenarioTests({ scenario, onAddCheck, onOpenEditor }: {
  scenario: ScenarioConfiguration;
  /** Missing on an earlier version of the scenario, which can't be changed. */
  onAddCheck?: () => void;
  onOpenEditor?: () => void;
}) {
  const tests = scenarioTests(scenario);
  return (
    <section aria-label="Tests">
      <details className="group rounded-xl border">
        <summary className="flex min-h-11 cursor-pointer list-none items-center gap-2 px-3 py-2 text-xs">
          <span className="font-medium">Tests</span>
          <span className="text-muted-foreground">
            {tests.checkCount} {tests.checkCount === 1 ? "check" : "checks"} + {tests.builtInCount} built-in · {tests.mustPassCount} must pass
            {tests.offCount ? ` · ${tests.offCount} off` : ""}
            {scenario.autoFix === false ? " · Auto-fix off" : " · Auto-fix on"}
          </span>
          <span aria-hidden className="ml-auto text-muted-foreground transition-transform group-open:rotate-180">▾</span>
        </summary>
        <div className="flex flex-col gap-3 border-t px-3 py-3">
          {GROUPS.map((group) => {
            const items = tests.items.filter((item) => item.mode === group.mode);
            if (!items.length) return null;
            return (
              <div className="flex flex-col gap-1" key={group.mode}>
                <h4 className="text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
                  {group.title} <span className="font-normal normal-case tracking-normal">· {group.note}</span>
                </h4>
                <ul className="flex flex-col gap-1 text-xs">
                  {items.map((item) => <TestLine item={item} key={item.key} />)}
                </ul>
              </div>
            );
          })}
          {(onAddCheck || onOpenEditor) && (
            <>
              <div className="flex flex-wrap gap-2">
                {onAddCheck && <Button onClick={onAddCheck} size="sm" type="button" variant="outline">Add a check</Button>}
                {onOpenEditor && <Button onClick={onOpenEditor} size="sm" type="button" variant="outline">Change in editor</Button>}
              </div>
              <p className="text-[11px] text-muted-foreground">Or just ask, e.g. "make the date check must pass" or "turn off the privacy test".</p>
            </>
          )}
        </div>
      </details>
    </section>
  );
}

function TestLine({ item }: { item: TestItem }) {
  return (
    <li className="flex items-start gap-2">
      <span aria-hidden className={`mt-1.5 size-2 shrink-0 rounded-full ${item.mode === "must_pass" ? "bg-foreground" : item.mode === "report" ? "border border-input" : "bg-muted"}`} />
      <span>
        {item.label}
        {item.builtIn && <span className="text-muted-foreground"> (built-in{item.needsSample ? ", only with real data attached" : ""})</span>}
      </span>
    </li>
  );
}

const ACTION_WORDS: Record<string, string> = { added: "Added", changed: "Changed", removed: "Removed" };

/** What a reply changed in a scenario's tests, with Undo while it is still the newest version. */
export function EvaluationChangeList({ changes, canUndo, onUndo }: {
  changes: EvaluationChanges;
  canUndo: boolean;
  onUndo: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const undo = async () => {
    setBusy(true);
    setError(undefined);
    try {
      await onUndo();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not undo the changes.");
    } finally {
      setBusy(false);
    }
  };
  return (
    <section aria-label="Changed tests" className="flex flex-col gap-2 rounded-xl border p-3 text-xs">
      <h4 className="font-medium">{changes.undone ? "Test changes undone" : "Changed tests"}</h4>
      <ul className={`flex flex-col gap-1.5 ${changes.undone ? "text-muted-foreground line-through" : ""}`}>
        {changes.changes.map((change, index) => (
          <li className="flex items-start gap-2" key={`${index}-${change.label}`}>
            {ACTION_WORDS[change.action] && <Badge variant={change.action === "removed" ? "outline" : "secondary"}>{ACTION_WORDS[change.action]}</Badge>}
            <span className="min-w-0 flex-1">{change.label}</span>
            {change.mode && <Badge variant={change.mode === "Must pass" ? "default" : "outline"}>{change.mode}</Badge>}
          </li>
        ))}
      </ul>
      {!changes.undone && !!changes.conflicts?.length && (
        <div className="rounded-lg border border-warning/40 bg-warning/5 p-2" role="status">
          <p className="font-medium text-warning">Can't all pass</p>
          <ul className="mt-1 flex list-disc flex-col gap-1 pl-4">
            {changes.conflicts.map((message) => <li key={message}>{message}</li>)}
          </ul>
        </div>
      )}
      {!changes.undone && canUndo && (
        <div>
          <Button disabled={busy} onClick={() => void undo()} size="sm" type="button" variant="outline">
            {busy ? <Spinner data-icon="inline-start" /> : null}Undo
          </Button>
        </div>
      )}
      {error && <p className="text-destructive" role="alert">{error}</p>}
    </section>
  );
}

/** Run the scenario's current tests on a finished run's files, e.g. after adding a check. Nothing is generated. */
export function RetestButton({ jobId, getScenario, onDone, retestedAt }: {
  jobId: string;
  getScenario: () => ScenarioConfiguration | Promise<ScenarioConfiguration>;
  onDone: (job: GenerationJob) => void;
  retestedAt?: string | null;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const retest = async () => {
    setBusy(true);
    setError(undefined);
    try {
      onDone(await retestRun(jobId, await getScenario()));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not re-test this run.");
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap items-center gap-2">
        <Button disabled={busy} onClick={() => void retest()} size="sm" type="button" variant="outline">
          {busy ? <Spinner data-icon="inline-start" /> : null}{busy ? "Re-testing…" : "Re-test with current tests"}
        </Button>
        <span className="text-[11px] text-muted-foreground">
          {retestedAt ? `Re-tested ${new Date(retestedAt).toLocaleString()}. ` : ""}Runs the scenario's current tests on these files; nothing is generated.
        </span>
      </div>
      {error && <p className="text-xs text-destructive" role="alert">{error}</p>}
    </div>
  );
}
