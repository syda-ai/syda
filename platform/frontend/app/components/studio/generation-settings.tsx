import { useEffect, useState } from "react";

import { Field, FieldDescription, FieldLabel } from "~/components/ui/field";
import { Input } from "~/components/ui/input";
import { DEFAULT_ROWS_PER_CALL, DEFAULT_THRESHOLD, METHODS, methodSummary, parseSetting, withGeneration } from "~/lib/generation-settings";
import type { GenerationSettings, ScenarioConfiguration } from "~/lib/studio-types";

type NumberKey = "codegenThreshold" | "rowsPerCall" | "temperature" | "topP" | "topK" | "maxTokens" | "seed";

/** A number setting typed freely and saved (clamped) when the field loses focus. Empty means the default. */
function NumberSetting({ id, label, help, placeholder, min, max, integer = true, value, onCommit }: {
  id: string; label: string; help: string; placeholder: string; min: number; max: number; integer?: boolean;
  value?: number | null; onCommit: (next: number | null) => void;
}) {
  const [text, setText] = useState(value == null ? "" : String(value));
  useEffect(() => setText(value == null ? "" : String(value)), [value]);
  const commit = () => {
    const next = parseSetting(text, min, max, integer);
    setText(next == null ? "" : String(next));
    if (next !== (value ?? null)) onCommit(next);
  };
  return <Field>
    <FieldLabel htmlFor={id}>{label}</FieldLabel>
    <Input
      id={id}
      inputMode={integer ? "numeric" : "decimal"}
      onBlur={commit}
      onChange={(event) => setText(event.target.value)}
      onKeyDown={(event) => { if (event.key === "Enter") commit(); }}
      placeholder={placeholder}
      step={integer ? 1 : 0.05}
      type="number"
      value={text}
    />
    <FieldDescription>{help}</FieldDescription>
  </Field>;
}

/** How rows are made (AI-written rows or AI-written code) and model settings, for one scenario. */
export function GenerationSettingsEditor({ scenario, onChange }: { scenario: ScenarioConfiguration; onChange: (next: ScenarioConfiguration) => void }) {
  const settings: GenerationSettings = scenario.generation ?? {};
  const method = settings.method ?? "auto";
  const set = (patch: Partial<GenerationSettings>) => onChange(withGeneration(scenario, patch));
  const number = (key: NumberKey) => (next: number | null) => set({ [key]: next } as Partial<GenerationSettings>);
  // Saved scenarios list every setting (empty ones as null); count only those that differ from the defaults.
  const changed = Object.keys(withGeneration(scenario, {}).generation ?? {}).length;

  return <details className="group rounded-xl border" open={changed > 0 || undefined}>
    <summary className="flex cursor-pointer list-none items-center justify-between gap-2 p-3 text-sm font-medium">
      <span>Advanced generation{changed > 0 && <span className="ml-2 text-xs font-normal text-muted-foreground">{changed} changed</span>}</span>
      <span aria-hidden className="text-muted-foreground transition-transform group-open:rotate-90">›</span>
    </summary>
    <div className="flex flex-col gap-5 border-t p-3">
      <fieldset className="flex flex-col gap-2">
        <legend className="mb-1 text-sm font-medium">How rows are made</legend>
        {METHODS.map((option) => <label
          className="flex cursor-pointer items-start gap-2.5 rounded-lg border p-2.5 has-[:checked]:border-primary has-[:checked]:bg-primary/5"
          key={option.value}
        >
          <input
            checked={method === option.value}
            className="mt-1"
            name="generation-method"
            onChange={() => set({ method: option.value })}
            type="radio"
            value={option.value}
          />
          <span className="flex flex-col gap-0.5">
            <span className="text-sm font-medium">{option.label}</span>
            <span className="text-xs text-muted-foreground">{option.description}</span>
          </span>
        </label>)}
        <p className="text-xs text-muted-foreground">{methodSummary(scenario)} Code runs in an isolated sandbox. The run's report says which columns code made.</p>
      </fieldset>

      <div className="grid gap-4 sm:grid-cols-2">
        {method === "auto" && <NumberSetting
          help="A table with more rows than this uses AI-written code."
          id="codegen-threshold" label="Use code above (rows)" max={1_000_000} min={1}
          onCommit={number("codegenThreshold")} placeholder={String(DEFAULT_THRESHOLD)} value={settings.codegenThreshold}
        />}
        {method !== "codegen" && <NumberSetting
          help="Rows the AI writes per request. Fewer is slower but can be more careful. Empty: up to 50, fewer for tables with many columns."
          id="rows-per-call" label="Rows per AI request" max={100} min={1}
          onCommit={number("rowsPerCall")} placeholder={String(DEFAULT_ROWS_PER_CALL)} value={settings.rowsPerCall}
        />}
      </div>

      <fieldset className="flex flex-col gap-3">
        <legend className="mb-1 text-sm font-medium">Model settings</legend>
        <p className="text-xs text-muted-foreground">Leave empty to use the AI provider's settings from Connections. Some models, such as Claude Sonnet 5.5, ignore temperature, top-p and top-k.</p>
        <div className="grid gap-4 sm:grid-cols-2">
          <NumberSetting help="0 gives the most predictable values, 1 the most varied." id="gen-temperature" integer={false} label="Temperature" max={1} min={0} onCommit={number("temperature")} placeholder="From connection" value={settings.temperature} />
          <NumberSetting help="Only the likeliest words that add up to this share are used (0 to 1)." id="gen-top-p" integer={false} label="Top-p" max={1} min={0} onCommit={number("topP")} placeholder="From connection" value={settings.topP} />
          <NumberSetting help="Only the k likeliest words are used. Anthropic and Gemini." id="gen-top-k" label="Top-k" max={500} min={1} onCommit={number("topK")} placeholder="Provider default" value={settings.topK} />
          <NumberSetting help="Longest answer per AI request. The server's own limit still applies." id="gen-max-tokens" label="Max output tokens" max={200_000} min={256} onCommit={number("maxTokens")} placeholder="Server limit" value={settings.maxTokens} />
          <NumberSetting help="The same seed tends to give the same answers. OpenAI only." id="gen-seed" label="Seed" max={2_147_483_647} min={0} onCommit={number("seed")} placeholder="None" value={settings.seed} />
        </div>
      </fieldset>
    </div>
  </details>;
}
