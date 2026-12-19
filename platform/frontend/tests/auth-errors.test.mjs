import assert from "node:assert/strict";
import { test } from "node:test";

import { authErrorMessage } from "../app/lib/auth-errors.ts";

test("maps fastapi-users codes to sentences", () => {
  assert.match(authErrorMessage(400, "LOGIN_BAD_CREDENTIALS", "x"), /don't match/);
  assert.match(authErrorMessage(400, "REGISTER_USER_ALREADY_EXISTS", "x", "register"), /already exists/);
  assert.equal(authErrorMessage(400, { code: "REGISTER_INVALID_PASSWORD", reason: "Too short." }, "x", "register"), "Too short.");
});

test("never shows unknown machine codes", () => {
  assert.equal(authErrorMessage(400, "SOME_NEW_CODE", "Could not sign you in."), "Could not sign you in.");
  assert.equal(authErrorMessage(400, "Plain sentence from the server.", "x"), "Plain sentence from the server.");
});

test("explains closed sign-up and rate limits", () => {
  assert.match(authErrorMessage(403, undefined, "x", "register"), /Sign-up is closed/);
  assert.equal(authErrorMessage(403, undefined, "Could not sign you in."), "Could not sign you in.");
  assert.match(authErrorMessage(429, undefined, "x"), /Too many attempts/);
});

test("explains invite-only and closed sign-up from the backend's codes", () => {
  assert.match(authErrorMessage(400, "REGISTER_INVITE_REQUIRED", "x", "register"), /by invitation/);
  assert.match(authErrorMessage(400, "REGISTER_INVITE_INVALID", "x", "register"), /invite code isn't valid/);
  assert.match(authErrorMessage(403, "REGISTER_CLOSED", "x", "register"), /Sign-up is closed/);
  for (const code of ["REGISTER_INVITE_REQUIRED", "REGISTER_INVITE_INVALID", "REGISTER_CLOSED"]) {
    assert.doesNotMatch(authErrorMessage(400, code, "x", "register"), /^[A-Z_]+$/);
  }
});
