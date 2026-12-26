import test from "node:test";
import assert from "node:assert/strict";
import { statusHint } from "../app/lib/http-errors.ts";

test("failed requests explain themselves without status codes", () => {
  for (const status of [400, 401, 403, 404, 409, 413, 422, 429, 500, 502, 503, 504, 418]) {
    const hint = statusHint(status);
    assert.ok(hint.endsWith("."), hint);
    assert.ok(!/\d{3}/.test(hint), `${status}: ${hint}`);
  }
  assert.match(statusHint(401), /sign in/);
  assert.match(statusHint(503), /try again/);
});
