import assert from "node:assert/strict";
import test from "node:test";
import { exportSummary } from "../app/lib/export-summary.ts";

test("a real export says what it wrote", () => {
  assert.equal(exportSummary({ tablesExported: ["Customer", "Order"], totalRows: 1200 }), "Exported 1,200 rows to Customer, Order.");
});

test("a test write says nothing was written, and what it could not test", () => {
  assert.equal(exportSummary({ tablesExported: ["Order"], totalRows: 5, dryRun: true }), "Test passed: 5 rows to Order fit this database. Nothing was written.");
  assert.match(exportSummary({ tablesExported: [], totalRows: 0, dryRun: true, notTested: ["Audit"] }), /Not tested: Audit/);
});
