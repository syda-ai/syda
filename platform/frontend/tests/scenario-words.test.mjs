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

import { followedTables, overrideWords, pathShares } from "../app/lib/scenario-words.ts";

const shop = {
  workflow: ["customers", "orders", "order_items", "payments"],
  schemas: {
    customers: { id: "integer" },
    orders: { id: "integer", customer_id: "foreign_key", __foreign_keys__: { customer_id: "customers.id" } },
    order_items: { id: "integer", order_id: { type: "integer", references: "orders.id" } },
    payments: { id: "integer", order_id: "foreign_key", __foreign_keys__: { order_id: "orders.id" } },
  },
};

test("tables without a range follow a repeating parent, like the backend", () => {
  assert.deepEqual(followedTables({ ...shop, rowsPerInstance: {} }), { customers: undefined, orders: undefined, order_items: undefined, payments: undefined });
  const follows = followedTables({ ...shop, rowsPerInstance: { orders: { min: 1, max: 5 } } });
  assert.equal(follows.order_items, "orders");
  assert.equal(follows.payments, "orders");
  assert.equal("orders" in follows, false);
  const fixed = followedTables({ ...shop, rowsPerInstance: { orders: { min: 1, max: null } } });
  assert.equal(fixed.payments, undefined);
  const byPath = followedTables({ ...shop, rowsPerInstance: {}, paths: [{ name: "bulk", steps: [], weight: 1, overrides: {}, rowsPerInstance: { orders: { min: 5 } } }] });
  assert.equal(byPath.payments, "orders");
});

test("path shares are whole percents adding up to 100", () => {
  assert.deepEqual(pathShares([{ weight: 0.9 }, { weight: 0.1 }]), [90, 10]);
  assert.deepEqual(pathShares([{ weight: 1 }, { weight: 1 }, { weight: 1 }]), [34, 33, 33]);
  assert.deepEqual(pathShares([{ weight: 3 }, { weight: 1 }]), [75, 25]);
  assert.deepEqual(pathShares([]), []);
});

test("overrides read as short phrases", () => {
  assert.deepEqual(overrideWords({ Claim: { status: "denied", paid_amount: 0 } }), ["claim status is denied", "claim paid amount is 0"]);
  assert.deepEqual(overrideWords({}), []);
});
