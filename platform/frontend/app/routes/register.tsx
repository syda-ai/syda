import type { Route } from "./+types/register";
import { AuthPage } from "~/components/auth/auth-page";
import { loadSignInPolicy } from "~/lib/sign-in-policy";

export function meta({}: Route.MetaArgs) { return [{ title: "Create account — Syda" }]; }

// Read on the server, so the first render already shows the invite code field,
// the email-code form or the closed notice.
export async function loader() { return loadSignInPolicy(); }

export default function Register({ loaderData }: Route.ComponentProps) {
  return <AuthPage mode="register" policy={loaderData} />;
}
