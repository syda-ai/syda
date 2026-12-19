import assert from "node:assert/strict";
import test from "node:test";
import {
  beforeMustPass, checkKey, checkMeaning, failedMustPass, hasDocuments, humanizeExpression, retestRun, scenarioTests, undoEvaluationChanges, withheldBy, checkProblem, describeCheck, evaluationScope, evaluationSetting,
  formatTransitions, parseTransitions, replaceCheck, suggestCheckName, withEvaluation,
} from "../app/lib/evaluations.ts";

const scenario = (extra = {}) => ({
  title: "Claims", description: "", recordCount: 10, secondaryMetric: { label: "", value: "" },
  workflow: ["Member", "Claim"], rules: [],
  schemas: { Member: { member_id: "integer" }, Claim: { claim_id: "integer", member_id: "integer", __foreign_keys__: { member_id: "Member.member_id" } } },
  ...extra,
});

test("defaults: links and coverage must pass, everything is on", () => {
  assert.deepEqual(evaluationSetting(scenario(), "referential_integrity"), { enabled: true, mustPass: true, threshold: 0.8 });
  assert.equal(evaluationSetting(scenario(), "privacy_leakage").mustPass, false);
  assert.equal(evaluationSetting(scenario(), checkKey("adult")).mustPass, false);
});

test("settings back at their defaults are dropped", () => {
  let next = withEvaluation(scenario(), "referential_integrity", { mustPass: false });
  assert.deepEqual(next.evaluations, { referential_integrity: { mustPass: false } });
  next = withEvaluation(next, "referential_integrity", { mustPass: true });
  assert.deepEqual(next.evaluations, {});
  next = withEvaluation(next, "statistical_similarity", { enabled: false, threshold: 0.9 });
  assert.deepEqual(next.evaluations, { statistical_similarity: { enabled: false, threshold: 0.9 } });
});

test("scope names the scenario's own links and paths", () => {
  assert.equal(evaluationScope(scenario(), "referential_integrity"), "1 link: Claim.member_id → Member");
  assert.equal(evaluationScope(scenario({ paths: [{ name: "paid", weight: 3 }, { name: "denied", weight: 1 }] }), "scenario_coverage"), "paid 75%, denied 25%");
  assert.equal(evaluationScope(scenario(), "privacy_leakage"), undefined);
});

test("checks read as sentences", () => {
  assert.equal(describeCheck({ name: "a", kind: "allowed_values", table: "Claim", field: "status", values: ["paid", "denied"] }), "Claim.status is one of: paid, denied");
  assert.equal(describeCheck({ name: "b", kind: "temporal_order", before: "Claim.submitted_on", after: "Payment.paid_on" }), "Claim.submitted_on comes before Payment.paid_on");
  assert.equal(describeCheck({ name: "c", kind: "absence_by_value", source: "Claim.status", value: "denied", absent_table: "Payment" }), "No Payment row when Claim.status is denied");
  assert.equal(describeCheck({ name: "d", kind: "state_machine", table: "Claim", field: "status", transitions: { submitted: ["paid", "denied"], paid: [] } }), "Claim.status changes only: submitted → paid or denied; paid → (final)");
  assert.equal(describeCheck({ name: "e", kind: "semantic_invariant", table: "Payment", condition: "status == 'paid'", assertion: "amount > 0" }), "In Payment, if status is paid, then amount is over 0");
});

test("a check needs its kind's fields and a unique name", () => {
  assert.match(checkProblem({ name: "x", kind: "allowed_values", table: "Claim", field: "status", values: [] }), /at least one value/);
  assert.match(checkProblem({ name: "x", kind: "temporal_order", before: "Claim", after: "Payment.paid_on" }), /earlier and the later/);
  assert.equal(checkProblem({ name: "x", kind: "custom_rule", table: "Claim", expression: "amount > 0" }), undefined);
  assert.match(checkProblem({ name: "x", kind: "custom_rule", table: "Claim", expression: "a" }, [{ name: "x", kind: "custom_rule" }]), /already has this name/);
});

test("transitions round-trip through text", () => {
  const transitions = parseTransitions("submitted -> approved, denied\napproved → paid\ndenied ->\n");
  assert.deepEqual(transitions, { submitted: ["approved", "denied"], approved: ["paid"], denied: [] });
  assert.deepEqual(parseTransitions(formatTransitions(transitions)), transitions);
});

test("renaming or deleting a check carries its must-pass setting", () => {
  const check = { name: "adult", kind: "custom_rule", table: "Member", expression: "age >= 18" };
  let next = withEvaluation(scenario({ checks: [check] }), checkKey("adult"), { mustPass: true });
  next = replaceCheck(next, 0, { ...check, name: "is_adult" });
  assert.deepEqual(next.evaluations, { "check:is_adult": { mustPass: true } });
  next = replaceCheck(next, 0, null);
  assert.deepEqual(next.checks, []);
  assert.deepEqual(next.evaluations, {});
  assert.equal(replaceCheck(next, null, check).checks.length, 1);
});

test("suggested names are readable and unique", () => {
  const check = { name: "", kind: "custom_rule", table: "Claim", expression: "amount > 0" };
  assert.equal(suggestCheckName(check, []), "amount_is_over_0");
  assert.equal(suggestCheckName(check, [{ name: "amount_is_over_0" }]), "amount_is_over_0_2");
  const long = { name: "", kind: "temporal_order", before: "Member.dob", after: "Enrollment.coverage_start" };
  assert.equal(suggestCheckName(long, []), "member_dob_comes_before_enrollment");
});

test("runs from before must-pass treated every failure as withholding", () => {
  assert.equal(beforeMustPass({ evaluationMetrics: [{ key: "a" }] }), true);
  assert.equal(beforeMustPass({ evaluationMetrics: [{ key: "a", mustPass: false }] }), false);
});

test("runs keep their files now; only older runs show them as withheld", () => {
  const metrics = [
    { key: "referential_integrity", status: "fail", mustPass: true },
    { key: "semantic_correctness", status: "fail", mustPass: false },
  ];
  assert.deepEqual(withheldBy({ evaluationMetrics: metrics, filesKept: true }), []);
  assert.deepEqual(failedMustPass({ evaluationMetrics: metrics }).map((m) => m.key), ["referential_integrity"]);
  assert.deepEqual(withheldBy({ evaluationMetrics: metrics }).map((m) => m.key), ["referential_integrity"]);
  assert.deepEqual(withheldBy({ evaluationMetrics: [{ key: "a", status: "fail" }] }).map((m) => m.key), ["a"]);
});

test("the chat card lists what a scenario tests, by mode, with each check's meaning", () => {
  const check = { name: "adult", kind: "custom_rule", table: "Member", expression: "age >= 18" };
  const s = scenario({
    checks: [check, { name: "ids", kind: "allowed_values", table: "Claim", field: "member_id", values: [1, 2] }],
    evaluations: { "check:adult": { description: "Members are adults", mustPass: true }, privacy_leakage: { enabled: false } },
  });
  assert.equal(checkMeaning(s, check), "Members are adults");
  const tests = scenarioTests(s);
  assert.equal(tests.checkCount, 2);
  assert.equal(tests.builtInCount, 6);
  assert.equal(tests.mustPassCount, 3); // the adult check, links, scenario mix
  assert.equal(tests.offCount, 1);
  assert.deepEqual(tests.items.slice(0, 2).map((item) => [item.label, item.mode]), [
    ["Members are adults", "must_pass"], ["Claim.member_id is one of: 1, 2", "report"],
  ]);
  const checksOff = scenarioTests(scenario({ checks: [check], evaluations: { declared_rules: { enabled: false } } }));
  assert.equal(checksOff.items[0].mode, "off");
});

test("a check's meaning survives a must-pass change; undo puts back checks and settings", () => {
  let s = scenario({ checks: [], evaluations: { "check:adult": { description: "Members are adults" } } });
  s = withEvaluation(s, "check:adult", { mustPass: true });
  assert.deepEqual(s.evaluations["check:adult"], { mustPass: true, description: "Members are adults" });
  const undone = undoEvaluationChanges({ ...s, title: "Kept" }, { checks: [{ name: "x" }], evaluations: {} });
  assert.deepEqual([undone.title, undone.checks, undone.evaluations], ["Kept", [{ name: "x" }], {}]);
});

test("editing a check's fields drops its old meaning; renaming keeps it", () => {
  const check = { name: "adult", kind: "custom_rule", table: "Member", expression: "age >= 18" };
  const s = scenario({ checks: [check], evaluations: { "check:adult": { description: "Members are adults", mustPass: true } } });
  const renamed = replaceCheck(s, 0, { ...check, name: "grown_up" });
  assert.deepEqual(renamed.evaluations, { "check:grown_up": { description: "Members are adults", mustPass: true } });
  const changed = replaceCheck(s, 0, { ...check, expression: "age >= 21" });
  assert.deepEqual(changed.evaluations, { "check:adult": { mustPass: true } });
});

test("re-test sends only the scenario's checks and settings, and explains failures", async () => {
  let sent;
  const ok = async (url, init) => { sent = [url, JSON.parse(init.body)]; return new Response(JSON.stringify({ jobId: "j1" }), { status: 200 }); };
  assert.deepEqual(await retestRun("j1", scenario({ checks: [{ name: "a" }], evaluations: { x: { enabled: false } } }), ok), { jobId: "j1" });
  assert.deepEqual(sent, ["/api/jobs/j1/retest", { checks: [{ name: "a" }], evaluations: { x: { enabled: false } } }]);
  const refused = async () => new Response(JSON.stringify({ detail: "Only a finished run with its files can be re-tested" }), { status: 409 });
  await assert.rejects(retestRun("j1", scenario(), refused), /Only a finished run/);
});

test("document evaluations only show for scenarios with documents", () => {
  assert.equal(scenarioTests(scenario()).builtInCount, 6);
  const withDocs = scenario({ schemas: { ...scenario().schemas, Letter: { __template__: true, name: "text" } } });
  assert.equal(hasDocuments(withDocs), true);
  assert.equal(scenarioTests(withDocs).builtInCount, 8);
  assert.ok(scenarioTests(withDocs).items.some((item) => item.label === "Documents show their data"));
});

test("rules the AI reads in documents show on the card and come back on undo", () => {
  const withDocs = scenario({
    schemas: { ...scenario().schemas, Note: { __template__: true, text: "text" } },
    documentReviews: [{ name: "mentions_diagnosis", table: "Note", rule: "Each note mentions the diagnosis", sample: 5 }],
    evaluations: { "check:mentions_diagnosis": { mustPass: true } },
  });
  const tests = scenarioTests(withDocs);
  assert.equal(tests.checkCount, 1);
  assert.deepEqual(tests.items[0], { key: "check:mentions_diagnosis", builtIn: false, mode: "must_pass", label: "Read by AI: Each note mentions the diagnosis (5 Note documents per run)" });
  assert.equal(tests.builtInCount, 8);
  const undone = undoEvaluationChanges(withDocs, { checks: [], evaluations: {}, documentReviews: [] });
  assert.deepEqual(undone.documentReviews, []);
});

test("if/then and formula checks read as words", () => {
  assert.equal(humanizeExpression("status == 'accepted' and coverage_end is not None"), "status is accepted and coverage end is filled in");
  assert.equal(describeCheck({ name: "a", kind: "semantic_invariant", table: "Claim", condition: "status == 'accepted'", assertion: "coverage_active == True" }),
    "In Claim, if status is accepted, then coverage active is true");
  assert.equal(describeCheck({ name: "b", kind: "custom_rule", table: "Plan", expression: "premium >= 50 and premium <= 2000" }), "In Plan, premium is at least 50 and premium is at most 2000");
});
