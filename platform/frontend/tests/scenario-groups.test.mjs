import assert from "node:assert/strict";
import test from "node:test";

import { groupScenarios } from "../app/lib/scenario-groups.ts";

const chat = (id) => ({ id, title: `Chat ${id}` });
const shape = (list) => groupScenarios(list).map((group) => [group.chat?.id ?? null, group.scenarios.map((item) => item.id)]);

test("a chat's scenarios stay together at the place of the newest", () => {
  assert.deepEqual(shape([
    { id: "1", chat: null }, { id: "2", chat: chat("a") }, { id: "3" }, { id: "4", chat: chat("a") }, { id: "5", chat: chat("b") },
  ]), [[null, ["1"]], ["a", ["2", "4"]], [null, ["3", "5"]]]);
});

test("a chat with one scenario needs no heading", () => {
  assert.deepEqual(shape([{ id: "1", chat: chat("a") }, { id: "2", chat: chat("b") }]), [[null, ["1", "2"]]]);
  assert.deepEqual(shape([]), []);
});
