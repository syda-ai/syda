import assert from "node:assert/strict";
import test from "node:test";
import { instanceNoun } from "../app/lib/scenario-words.ts";

test("names an instance after the workflow's first table", () => {
  assert.deepEqual(instanceNoun({ workflow: ["customers", "orders"] }), { one: "customer", many: "customers" });
  assert.deepEqual(instanceNoun({ workflow: ["Customer", "Order"] }), { one: "customer", many: "customers" });
  assert.deepEqual(instanceNoun({ workflow: ["Policy"] }), { one: "policy", many: "policies" });
  assert.deepEqual(instanceNoun({ workflow: ["policy_holders"] }), { one: "policy holder", many: "policy holders" });
  assert.deepEqual(instanceNoun({ workflow: ["PolicyHolder"] }), { one: "policy holder", many: "policy holders" });
  assert.deepEqual(instanceNoun({ workflow: ["Branch"] }), { one: "branch", many: "branches" });
  assert.deepEqual(instanceNoun({ workflow: ["Applicant", "Application"] }), { one: "applicant", many: "applicants" });
});

test("falls back to instances without a workflow", () => {
  assert.deepEqual(instanceNoun({ workflow: [] }), { one: "instance", many: "instances" });
});
