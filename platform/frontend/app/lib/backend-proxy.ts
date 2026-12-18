import http from "node:http";
import https from "node:https";
import { Readable } from "node:stream";

/**
 * Forward a browser request to the API and stream its answer back.
 *
 * Uses node:http rather than fetch: Node's fetch gives up when response headers take more
 * than 5 minutes, and some requests (a template read by a slow local model, an export)
 * legitimately take longer. Here only the API's own limits apply.
 */
export async function proxyToBackend(request: Request, backendUrl: string): Promise<Response> {
  const url = new URL(request.url);
  const target = new URL(`${backendUrl.replace(/\/$/, "")}${url.pathname}${url.search}`);
  const headers: Record<string, string> = {};
  request.headers.forEach((value, key) => { if (key !== "host") headers[key] = value; });
  const body = request.method !== "GET" && request.method !== "HEAD" ? Buffer.from(await request.arrayBuffer()) : undefined;
  if (body) headers["content-length"] = String(body.length);

  const upstream = await new Promise<http.IncomingMessage>((resolve, reject) => {
    const send = target.protocol === "https:" ? https.request : http.request;
    const outgoing = send(target, { method: request.method, headers }, resolve);
    outgoing.on("error", reject);
    outgoing.end(body);
  });

  const responseHeaders = new Headers();
  for (let index = 0; index < upstream.rawHeaders.length; index += 2) {
    responseHeaders.append(upstream.rawHeaders[index], upstream.rawHeaders[index + 1]);
  }
  if ((responseHeaders.get("content-type") || "").includes("text/event-stream")) {
    responseHeaders.set("Cache-Control", "no-cache, no-transform");
    responseHeaders.set("Content-Encoding", "identity");
    responseHeaders.set("x-no-compression", "1");
  }
  const status = upstream.statusCode ?? 502;
  const empty = request.method === "HEAD" || status === 204 || status === 304;
  if (empty) upstream.resume();
  return new Response(empty ? null : (Readable.toWeb(upstream) as ReadableStream<Uint8Array>), {
    status,
    statusText: upstream.statusMessage,
    headers: responseHeaders,
  });
}
