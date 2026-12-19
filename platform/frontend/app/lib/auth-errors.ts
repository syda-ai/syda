// Readable messages for the auth API's error responses. The backend returns
// fastapi-users codes (e.g. LOGIN_BAD_CREDENTIALS), which must not reach users.

const MESSAGES: Record<string, string> = {
  LOGIN_BAD_CREDENTIALS: "That email and password don't match. Check them and try again.",
  LOGIN_USER_NOT_VERIFIED: "This account isn't verified yet.",
  REGISTER_USER_ALREADY_EXISTS: "An account with this email already exists. Log in instead.",
  REGISTER_INVALID_PASSWORD: "Use a password between 10 and 1024 characters.",
  REGISTER_INVITE_REQUIRED: "Sign-up is by invitation. Enter the invite code you were given.",
  REGISTER_INVITE_INVALID: "That invite code isn't valid. It may be mistyped, expired, revoked, or already used.",
  REGISTER_CLOSED: "Sign-up is closed on this server. Ask its administrator for an account.",
  EMAIL_CODE_INVALID: "That code is wrong or has expired. Use the newest email, or send a new code.",
  EMAIL_CODE_TOO_SOON: "A code was just sent. Wait a few seconds before asking for another.",
  EMAIL_CODE_LIMIT: "Too many codes were sent to this address. Wait a while, then try again.",
  EMAIL_NOT_CONFIGURED: "This server can't send email yet. Ask its administrator to set up email.",
  SIGN_IN_METHOD_DISABLED: "That way of signing in is turned off on this server.",
};

export function authErrorMessage(status: number, detail: unknown, fallback: string, action: "login" | "register" = "login"): string {
  if (typeof detail === "string" && detail.startsWith("EMAIL_CODE_") && MESSAGES[detail]) return MESSAGES[detail];
  if (status === 429) return "Too many attempts. Wait a minute and try again.";
  if (typeof detail === "string") {
    if (MESSAGES[detail]) return MESSAGES[detail];
    // Unknown machine codes are not useful to people; plain sentences are.
    return /^[A-Z][A-Z0-9_]+$/.test(detail) ? fallback : detail;
  }
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const { code, reason } = detail as { code?: unknown; reason?: unknown };
    if (typeof reason === "string" && reason) return reason;
    if (typeof code === "string" && MESSAGES[code]) return MESSAGES[code];
  }
  if (Array.isArray(detail)) {
    const text = detail.map((issue) => (issue && typeof issue === "object" ? (issue as { msg?: unknown }).msg : undefined)).filter((msg): msg is string => typeof msg === "string").join(" ");
    if (text) return text;
  }
  // A proxy can close sign-up on a deployment (e.g. a demo); say so plainly.
  if (status === 403 && action === "register") return "Sign-up is closed on this server. Ask its administrator for an account.";
  return fallback;
}
