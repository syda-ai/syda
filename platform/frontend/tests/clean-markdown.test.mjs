import assert from "node:assert/strict";
import test from "node:test";
import { cleanMarkdown } from "../app/lib/clean-markdown.ts";

test("keeps snake_case names intact", () => {
  assert.equal(cleanMarkdown("I added claim_id and patient_id to Payment"), "I added claim_id and patient_id to Payment");
  assert.equal(cleanMarkdown("orphaned order_id values: 0"), "orphaned order_id values: 0");
});

test("still strips markdown emphasis", () => {
  assert.equal(cleanMarkdown("This is _important_ and __bold__."), "This is important and bold.");
  assert.equal(cleanMarkdown("**Plan** with *notes*"), "Plan with notes");
  assert.equal(cleanMarkdown("Use `order_id` here"), "Use order_id here");
});
