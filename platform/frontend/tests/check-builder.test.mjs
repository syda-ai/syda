import assert from "node:assert/strict";
import test from "node:test";
import {
  addCheck, checkFormula, checkProblem, conditionExpression, conditionsExpression, conditionWords, describeCheck, knownValues, partsFor, rangeCheck, rangeWords,
  rowsFromTransitions, suggestChecks, transitionsFromRows,
} from "../app/lib/evaluations.ts";

const scenario = (extra = {}) => ({
  title: "Enrollment", description: "", recordCount: 10, secondaryMetric: { label: "", value: "" },
  workflow: ["Member", "Enrollment"], rules: [],
  schemas: {
    Member: { member_id: "integer", dob: "date" },
    Enrollment: { enrollment_id: "integer", member_id: "integer", coverage_start: "date", coverage_end: "date",
      status: { type: "text", constraints: { enum: ["active", "terminated"] } }, premium: "float" },
  },
  paths: [{ name: "lapsed", steps: ["Member", "Enrollment"], weight: 1, overrides: { Enrollment: { status: "lapsed" } } }],
  ...extra,
});

test("conditions become expressions the engine reads, and plain words", () => {
  assert.equal(conditionExpression({ column: "status", operator: "is", value: "paid" }), "status == 'paid'");
  assert.equal(conditionExpression({ column: "amount", operator: "over", value: "500" }), "amount > 500");
  assert.equal(conditionExpression({ column: "note", operator: "is", value: "it's" }), "note == 'it\\'s'");
  assert.equal(conditionExpression({ column: "end", operator: "empty", value: "x" }), "end is None");
  assert.equal(conditionsExpression([{ column: "a", operator: "is", value: "1" }, { column: "b", operator: "filled", value: "" }]), "(a == 1) and (b is not None)");
  assert.equal(conditionWords({ column: "plan_type", operator: "is", value: "Gold" }), "plan type is Gold");
});

test("a range is a formula on one table, with words", () => {
  const check = rangeCheck("Enrollment", "premium", "50", "2000", []);
  assert.deepEqual([check.kind, check.table, check.expression], ["custom_rule", "Enrollment", "premium >= 50 and premium <= 2000"]);
  assert.equal(rangeWords("Enrollment", "premium", "", "2000"), "Enrollment premium is at most 2000");
});

test("status change rows round-trip", () => {
  const transitions = transitionsFromRows([["pending", "active"], ["active", "terminated"], ["terminated", ""]]);
  assert.deepEqual(transitions, { pending: ["active"], active: ["terminated"], terminated: [] });
  assert.deepEqual(rowsFromTransitions(transitions), [["pending", "active"], ["active", "terminated"], ["terminated", ""]]);
});

test("ideas come from the scenario's own dates and values, and skip what's covered", () => {
  assert.deepEqual(knownValues(scenario(), "Enrollment", "status"), ["active", "terminated", "lapsed"]);
  const ideas = suggestChecks(scenario());
  assert.deepEqual(ideas.map((idea) => idea.meaning), [
    "Enrollment coverage start comes before coverage end",
    "Enrollment status is active, terminated or lapsed",
  ]);
  const covered = scenario({ checks: [{ name: "x", kind: "temporal_order", before: "Enrollment.coverage_start", after: "Enrollment.coverage_end" }] });
  assert.equal(suggestChecks(covered).length, 1);
});

test("a total and its rows: what can add up, and the idea for it", () => {
  const claims = scenario({ paths: [], schemas: {
    Claim: { claim_id: "integer", total_billed: "float", total_allowed: "float", total_lines_count: "integer" },
    ClaimLine: { line_id: "integer", claim_id: "foreign_key", billed_amount: "float", allowed_amount: "float", note: "text", __foreign_keys__: { claim_id: "Claim.claim_id" } },
    Payment: { payment_id: "integer", claim_id: "foreign_key", billed_amount: "float", __foreign_keys__: { claim_id: ["Claim", "claim_id"] } },
  } });
  assert.deepEqual(partsFor(claims, "Claim.total_billed"), ["ClaimLine.billed_amount", "ClaimLine.allowed_amount", "Payment.billed_amount"]);
  const ideas = suggestChecks(claims);
  assert.deepEqual(ideas.map((idea) => idea.meaning), [
    "Claim total billed is the sum of its ClaimLine billed amount",
    "Claim total allowed is the sum of its ClaimLine allowed amount",
  ]);
  assert.equal(checkProblem(ideas[0].check), undefined);
  assert.equal(describeCheck(ideas[0].check), "Claim.total_billed is the sum of ClaimLine.billed_amount over its ClaimLine rows");
  assert.equal(checkFormula(ideas[0].check), "Claim.total_billed == sum(ClaimLine.billed_amount)");
  assert.equal(suggestChecks({ ...claims, checks: [ideas[0].check] }).length, 1);
  const orders = scenario({ paths: [], schemas: {
    orders: { order_id: "integer", total: "float" },
    order_items: { item_id: "integer", order_id: "integer", unit_price: "float", line_total: "float", __foreign_keys__: { order_id: "orders.order_id" } },
  } });
  assert.deepEqual(suggestChecks(orders).map((idea) => [idea.check.total, idea.check.parts]), [["orders.total", "order_items.line_total"]]);
});

test("adding keeps the meaning and must pass, and replaces a check with the same name", () => {
  const check = { name: "adult", kind: "custom_rule", table: "Member", expression: "age >= 18" };
  let next = addCheck(scenario(), check, "Members are adults", true);
  assert.deepEqual(next.evaluations["check:adult"], { description: "Members are adults", mustPass: true });
  next = addCheck(next, { ...check, expression: "age >= 21" }, "", false);
  assert.equal(next.checks.length, 1);
  assert.equal(next.evaluations["check:adult"], undefined);
});

test("yes/no columns aren't suggested, and formulas show what the engine reads", () => {
  const withFlag = scenario({ schemas: { Claim: { claim_id: "integer", covered: "boolean" } },
    paths: [{ name: "a", steps: ["Claim"], weight: 1, overrides: { Claim: { covered: true } } }, { name: "b", steps: ["Claim"], weight: 1, overrides: { Claim: { covered: false } } }] });
  assert.deepEqual(suggestChecks(withFlag), []);
  assert.equal(checkFormula({ name: "s", kind: "allowed_values", table: "Claim", field: "status", values: ["a", "b"] }), 'Claim.status in ["a", "b"]');
  assert.equal(checkFormula({ name: "d", kind: "temporal_order", before: "A.x", after: "B.y" }), "A.x <= B.y");
});

test("rows without an amount add up as count times price, in any domain", () => {
  const timesheets = scenario({ paths: [], schemas: {
    Invoice: { invoice_id: "integer", total_amount: "float" },
    TimesheetEntry: { entry_id: "integer", invoice_id: "foreign_key", hours: "integer", rate: "float", __foreign_keys__: { invoice_id: "Invoice.invoice_id" } },
  } });
  assert.deepEqual(partsFor(timesheets, "Invoice.total_amount"), [
    "TimesheetEntry.hours", "TimesheetEntry.rate", "TimesheetEntry.hours * TimesheetEntry.rate",
  ]);
  const [idea] = suggestChecks(timesheets);
  assert.deepEqual([idea.check.kind, idea.check.total, idea.check.parts], ["sum_matches", "Invoice.total_amount", "TimesheetEntry.hours * TimesheetEntry.rate"]);
  assert.equal(idea.meaning, "Invoice total amount is the sum of its TimesheetEntry hours × rate");
  assert.equal(checkProblem(idea.check), undefined);
});

test("roll-ups other than a sum read and check in plain words", async () => {
  const { sumWords } = await import("../app/lib/evaluations.ts");
  const count = { name: "items", kind: "sum_matches", total: "Order.item_count", parts: "OrderItem", aggregate: "count" };
  assert.equal(describeCheck(count), "Order.item_count is the number of its OrderItem rows");
  assert.equal(checkProblem(count), undefined);
  assert.equal(checkFormula(count), "Order.item_count == count(OrderItem)");
  const paid = { name: "paid", kind: "sum_matches", total: "Claim.total_paid", parts: "ClaimLine.allowed", where: "ClaimLine.status != 'denied'", compare: "<=" };
  assert.equal(describeCheck(paid), "Claim.total_paid is at most the sum of ClaimLine.allowed over its ClaimLine rows where ClaimLine.status != 'denied'");
  assert.equal(sumWords(paid.total, paid.parts, paid), "Claim total paid is at most the sum of its ClaimLine allowed where status is not denied");
  assert.equal(sumWords("Student.gpa", "Enrollment.grade_points", { aggregate: "avg" }), "Student gpa is the average of its Enrollment grade points");
  assert.equal(checkProblem({ name: "x", kind: "sum_matches", total: "Order.item_count", parts: "OrderItem" }), "Pick the total and the column it adds up.");
});

test("weighted averages, a value for no rows, and a total over two of the parent's columns", async () => {
  const { sumWords, splitTotal, rollupTotal } = await import("../app/lib/evaluations.ts");
  assert.deepEqual(splitTotal("Account.current_balance - Account.opening_balance"), ["Account.current_balance", "-", "Account.opening_balance"]);
  assert.equal(splitTotal("Account.balance - Other.opening"), undefined);
  assert.equal(rollupTotal("Account.current_balance", "-", "Account.opening_balance"), "Account.current_balance - Account.opening_balance");
  assert.equal(rollupTotal("Account.current_balance", "", "Account.opening_balance"), "Account.current_balance");
  const balance = { name: "b", kind: "sum_matches", total: "Account.current_balance - Account.opening_balance", parts: "Txn.amount" };
  assert.equal(checkProblem(balance), undefined);
  assert.equal(sumWords(balance.total, balance.parts, balance), "Account current balance minus opening balance is the sum of its Txn amount");
  const gpa = { name: "g", kind: "sum_matches", total: "Student.gpa", parts: "Enrollment.grade_points", aggregate: "avg", weight: "Enrollment.credits" };
  assert.equal(sumWords(gpa.total, gpa.parts, gpa), "Student gpa is the average of its Enrollment grade points weighted by credits");
  const worst = { name: "w", kind: "sum_matches", total: "Subject.worst", parts: "Event.grade", aggregate: "max", empty: 0 };
  assert.equal(sumWords(worst.total, worst.parts, worst), "Subject worst is the highest of its Event grade (0 when there are none)");
});
