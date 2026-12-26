"""Only Studio itself may frame its responses (its PDF and document viewers do).

Other sites can't embed Studio to trick people into clicking inside it (clickjacking).
A plain ASGI middleware, so streamed chat replies pass through untouched.
"""
import re

_FRAME_ANCESTORS = re.compile(rb"(^|;)\s*frame-ancestors\s", re.IGNORECASE)


class FrameGuardMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def guarded_send(message):
            if message["type"] == "http.response.start":
                headers = [(name, value) for name, value in message.get("headers", []) if name.lower() != b"x-frame-options"]
                headers.append((b"x-frame-options", b"SAMEORIGIN"))
                policies = [value for name, value in headers if name.lower() == b"content-security-policy"]
                if not policies:
                    headers.append((b"content-security-policy", b"frame-ancestors 'self'"))
                elif not any(_FRAME_ANCESTORS.search(policy) for policy in policies):
                    headers = [
                        (name, value + b"; frame-ancestors 'self'" if name.lower() == b"content-security-policy" else value)
                        for name, value in headers
                    ]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, guarded_send)
