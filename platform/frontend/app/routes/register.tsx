import type { Route } from "./+types/register";
import { AuthPage, type RegistrationMode } from "~/components/auth/auth-page";

export function meta({}: Route.MetaArgs) { return [{ title: "Create account — Syda" }]; }

// Read on the server, so the first render already shows the invite code field
// or the closed notice. The backend enforces the mode either way.
export async function loader(): Promise<{ registrationMode: RegistrationMode }> {
  const backendUrl = process.env.BACKEND_URL || "http://localhost:8000";
  try {
    const response = await fetch(`${backendUrl}/api/auth/registration`, { signal: AbortSignal.timeout(3000) });
    const { mode } = await response.json();
    if (mode === "open" || mode === "invite" || mode === "closed") return { registrationMode: mode };
  } catch {
    // Fall through: show the form and let the backend's answer explain.
  }
  return { registrationMode: "open" };
}

export default function Register({ loaderData }: Route.ComponentProps) {
  return <AuthPage mode="register" registrationMode={loaderData.registrationMode} />;
}
