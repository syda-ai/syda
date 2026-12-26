import type { ActionFunctionArgs, LoaderFunctionArgs } from "react-router";
import { proxyToBackend } from "~/lib/backend-proxy";

function proxyRequest(request: Request) {
  return proxyToBackend(request, process.env.BACKEND_URL || "http://localhost:8000");
}

export async function loader({ request }: LoaderFunctionArgs) {
  return proxyRequest(request);
}

export async function action({ request }: ActionFunctionArgs) {
  return proxyRequest(request);
}
