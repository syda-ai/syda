// How this server lets people in, read from the backend by the login and
// register routes' loaders, so the first render already shows the right form.
// The backend enforces all of it either way.

export type RegistrationMode = "open" | "invite" | "closed";
export type SignInMethod = "password" | "email_code";

export interface SignInPolicy {
  registrationMode: RegistrationMode;
  methods: SignInMethod[];
  emailReady: boolean;
}

export const DEFAULT_POLICY: SignInPolicy = { registrationMode: "open", methods: ["password"], emailReady: false };

export async function loadSignInPolicy(): Promise<SignInPolicy> {
  const backendUrl = process.env.BACKEND_URL || "http://localhost:8000";
  try {
    const response = await fetch(`${backendUrl}/api/auth/registration`, { signal: AbortSignal.timeout(3000) });
    const body = await response.json();
    const mode: RegistrationMode = ["open", "invite", "closed"].includes(body.mode) ? body.mode : DEFAULT_POLICY.registrationMode;
    const methods = Array.isArray(body.methods)
      ? body.methods.filter((method: unknown): method is SignInMethod => method === "password" || method === "email_code")
      : [];
    return { registrationMode: mode, methods: methods.length ? methods : DEFAULT_POLICY.methods, emailReady: Boolean(body.emailReady) };
  } catch {
    // Fall through: show the default form and let the backend's answers explain.
    return DEFAULT_POLICY;
  }
}
