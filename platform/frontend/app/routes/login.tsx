import type { Route } from "./+types/login";
import { AuthPage } from "~/components/auth/auth-page";
import { loadSignInPolicy } from "~/lib/sign-in-policy";

export function meta({}: Route.MetaArgs) { return [{ title: "Log in — Syda" }]; }

export async function loader() { return loadSignInPolicy(); }

export default function Login({ loaderData }: Route.ComponentProps) { return <AuthPage mode="login" policy={loaderData} />; }
