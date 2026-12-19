import assert from "node:assert/strict";
import test from "node:test";
import { databasePrompts, describeTables } from "../app/lib/database-prompts.ts";

test("names the attached tables in plain words", () => {
  assert.equal(describeTables(["customers"]), "the customers table");
  assert.equal(describeTables(["customers", "orders"]), "the customers and orders tables");
  assert.equal(describeTables(["customers", "orders", "payments", "refunds"]), "the customers, orders, payments and refunds tables");
  assert.equal(
    describeTables(["customers", "orders", "payments", "refunds", "products"]),
    "the 5 tables (customers, orders, payments and 2 more)",
  );
});

test("offers to fill, brainstorm and test edge cases on the attached tables", () => {
  const prompts = databasePrompts(["customers", "orders"]);
  assert.deepEqual(prompts.map((item) => item.label), ["Fill these tables", "Suggest scenarios", "Test edge cases"]);
  assert.match(prompts[0].prompt, /^Fill the customers and orders tables with realistic test data/);
  assert.match(prompts[1].prompt, /suggest scenarios worth testing/);
  assert.match(prompts[2].prompt, /edge cases they allow/);
  assert.match(databasePrompts(["customers"])[2].prompt, /edge cases it allows/);
});
