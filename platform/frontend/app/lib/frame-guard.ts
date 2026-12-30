/**
 * Only Studio itself may show its pages in a frame (its own PDF and document viewers do);
 * other sites can't embed Studio to trick people into clicking inside it (clickjacking).
 */
export function guardFraming(headers: Headers): Headers {
  headers.set("X-Frame-Options", "SAMEORIGIN");
  const policy = headers.get("Content-Security-Policy");
  if (!policy) headers.set("Content-Security-Policy", "frame-ancestors 'self'");
  else if (!/(^|;)\s*frame-ancestors\s/i.test(policy)) headers.set("Content-Security-Policy", `${policy}; frame-ancestors 'self'`);
  return headers;
}
