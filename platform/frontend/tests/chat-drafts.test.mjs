import assert from "node:assert/strict";
import test from "node:test";
import { applySavedDrafts, draftIdOf, latestScenarios, newestCards, shortlistRequest, withUndoneChanges } from "../app/lib/chat-drafts.ts";
import { saveScenario } from "../app/lib/save-scenario.ts";

const card = (id, title) => ({ type: "data-scenario", id, data: { title } });

test("each card's part id names its draft; older chats have one draft, main", () => {
  assert.equal(draftIdOf("scenario-a1b2"), "a1b2");
  assert.equal(draftIdOf("scenario"), "main");
  assert.equal(draftIdOf(undefined), "main");
});

test("saved drafts land on their own newest card and leave the others alone", () => {
  const messages = [
    { id: "m1", role: "assistant", parts: [card("scenario-a1", "Claims v1")] },
    { id: "m2", role: "assistant", parts: [{ type: "text", text: "Two now" }, card("scenario-a1", "Claims v2"), card("scenario-b2", "Enrollment")] },
  ];
  const restored = applySavedDrafts(messages, { scenarioDrafts: [{ draftId: "a1", scenario: { title: "Claims (edited)" } }] });
  assert.equal(restored[0].parts[0].data.title, "Claims v1");
  assert.equal(restored[1].parts[1].data.title, "Claims (edited)");
  assert.equal(restored[1].parts[2].data.title, "Enrollment");
  assert.equal(messages[1].parts[1].data.title, "Claims v2"); // input untouched
});

test("an older chat's one draft still goes on the newest reply", () => {
  const messages = [{ id: "m1", role: "user", parts: [] }, { id: "m2", role: "assistant", parts: [card("scenario", "Old")] }];
  const restored = applySavedDrafts(messages, { scenarioDraft: { title: "Saved" } });
  assert.deepEqual(restored[1].parts, [{ type: "data-scenario", id: "scenario", data: { title: "Saved" } }]);
});

test("picked ideas become one request", () => {
  assert.equal(
    shortlistRequest([{ title: "Claims", description: "approved or denied" }, { title: "Enrollment" }]),
    "Create these 2 scenarios, one for each:\n1. Claims — approved or denied\n2. Enrollment",
  );
});

test("saving names the chat and the draft", async () => {
  const urls = [];
  const fetchImpl = async (url) => { urls.push(url); return Response.json({ id: "s1" }, { status: 201 }); };
  await saveScenario({ title: "Claims" }, undefined, fetchImpl, "c1", "a1");
  await saveScenario({ title: "Claims" }, undefined, fetchImpl);
  assert.deepEqual(urls, ["/api/scenarios?conversationId=c1&draftId=a1", "/api/scenarios"]);
});

test("only each draft's newest card stays editable", () => {
  const messages = [
    { id: "m1", role: "assistant", parts: [card("scenario-a1", "Claims"), card("scenario-b2", "Enrollment 10,000")] },
    { id: "m2", role: "user", parts: [{ type: "text", text: "make enrollment 50" }] },
    { id: "m3", role: "assistant", parts: [card("scenario-b2", "Enrollment 50")] },
    { id: "m4", role: "assistant", parts: [card("scenario", "Older chat")] },
  ];
  assert.deepEqual(newestCards(messages), { a1: "m1", b2: "m3", main: "m4" });
});

test("undo shows the restored scenario on its card and marks only that draft's changes undone", () => {
  const changes = (draftId) => ({ type: "data-evaluation-changes", id: `evaluation-changes-${draftId}`, data: { draftId, changes: [], before: {} } });
  const messages = [
    { id: "m1", role: "assistant", parts: [card("scenario-a1", "A"), changes("a1"), card("scenario-b2", "B"), changes("b2")] },
    { id: "m2", role: "assistant", parts: [card("scenario-a1", "A later")] },
  ];
  const result = withUndoneChanges(messages, "m1", "a1", { title: "A restored" });
  assert.equal(result[0].parts[0].data.title, "A restored");
  assert.equal(result[0].parts[1].data.undone, true);
  assert.equal(result[0].parts[2].data.title, "B");
  assert.equal(result[0].parts[3].data.undone, undefined);
  assert.equal(result[1], messages[1]);
});

test("each draft's newest version, for re-testing older runs", () => {
  const messages = [
    { id: "m1", role: "assistant", parts: [card("scenario-a1", "A"), card("scenario-b2", "B")] },
    { id: "m2", role: "assistant", parts: [card("scenario-a1", "A later")] },
  ];
  assert.deepEqual(Object.fromEntries(Object.entries(latestScenarios(messages)).map(([id, s]) => [id, s.title])), { a1: "A later", b2: "B" });
});
