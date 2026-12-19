import assert from "node:assert/strict";
import test from "node:test";
import { codeColumnsSummary, methodSummary, parseSetting, withGeneration } from "../app/lib/generation-settings.ts";

const base = { title: "Claims", description: "", recordCount: 1000, secondaryMetric: { label: "", value: "" }, workflow: ["Patient", "Claim"], rules: [] };

test("defaults are not saved", () => {
  assert.equal("generation" in withGeneration(base, { method: "auto", codegenThreshold: 500 }), false);
  const chosen = withGeneration(base, { method: "codegen", rowsPerCall: 20 });
  assert.deepEqual(chosen.generation, { method: "codegen", rowsPerCall: 20 });
  assert.equal("generation" in withGeneration(chosen, { method: "auto", rowsPerCall: null }), false);
});

test("typed numbers are clamped, and empty means default", () => {
  assert.equal(parseSetting("", 1, 100), null);
  assert.equal(parseSetting("500", 1, 100), 100);
  assert.equal(parseSetting("0.456", 0, 1, false), 0.46);
  assert.equal(parseSetting("abc", 1, 100), null);
});

test("summaries in words", () => {
  assert.match(methodSummary(base), /more than 500 rows use AI-written code/);
  assert.match(methodSummary(withGeneration(base, { method: "direct" })), /writes every row/);
  assert.equal(codeColumnsSummary({}), "");
  assert.equal(codeColumnsSummary({ Claim: ["amount"], Patient: ["age"] }), "AI-written code made amount (Claim); age (Patient).");
});

test("a saved scenario's empty settings don't count as changed", () => {
  const saved = { ...base, generation: { method: "codegen", codegenThreshold: 500, rowsPerCall: null, temperature: 0.3, topP: null, topK: null, maxTokens: null, seed: null } };
  assert.deepEqual(withGeneration(saved, {}).generation, { method: "codegen", temperature: 0.3 });
});
