import { Outlet, redirect } from "react-router";

import type { Route } from "./+types/studio-layout";

export type StudioAccount = { displayName: string };

// Signed-in pages check the session on the server. The page then arrives
// ready to use (no "Checking your session" placeholder), and signed-out
// visitors are redirected before any Studio markup is sent.
export async function loader({ request }: Route.LoaderArgs): Promise<StudioAccount> {
  const url = new URL(request.url);
  const login = `/login?next=${encodeURIComponent(url.pathname + url.search)}`;
  const cookie = request.headers.get("cookie");
  if (!cookie) throw redirect(login);

  const backendUrl = process.env.BACKEND_URL || "http://localhost:8000";
  let response: Response;
  try {
    response = await fetch(`${backendUrl}/api/auth/me`, { headers: { cookie } });
  } catch {
    throw new Response("Studio's backend is not reachable. Try again in a moment.", { status: 503, statusText: "Studio's backend is not reachable. Try again in a moment." });
  }
  if (response.status === 401 || response.status === 403) throw redirect(login);
  if (!response.ok) {
    throw new Response("Could not check your session.", { status: 502, statusText: "Could not check your session. Try again in a moment." });
  }
  const account = await response.json() as { display_name?: string | null; email?: string | null };
  return { displayName: account.display_name || account.email || "Account" };
}

export default function StudioLayout() {
  return <Outlet />;
}
