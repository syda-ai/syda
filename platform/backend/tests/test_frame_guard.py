from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from fastapi.testclient import TestClient

from app.frame_guard import FrameGuardMiddleware
from app.main import app as studio


def _client():
    app = FastAPI()
    app.add_middleware(FrameGuardMiddleware)

    @app.get("/plain")
    def plain():
        return {"ok": True}

    @app.get("/sandboxed")
    def sandboxed():
        return PlainTextResponse("doc", headers={"Content-Security-Policy": "sandbox", "X-Frame-Options": "DENY"})

    @app.get("/own")
    def own():
        return PlainTextResponse("x", headers={"Content-Security-Policy": "frame-ancestors 'none'"})

    return TestClient(app)


def test_responses_may_only_be_framed_by_studio_itself():
    client = _client()
    plain = client.get("/plain")
    assert plain.headers["x-frame-options"] == "SAMEORIGIN"
    assert plain.headers["content-security-policy"] == "frame-ancestors 'self'"
    sandboxed = client.get("/sandboxed")
    assert sandboxed.headers.get_list("x-frame-options") == ["SAMEORIGIN"]
    assert sandboxed.headers["content-security-policy"] == "sandbox; frame-ancestors 'self'"
    assert client.get("/own").headers["content-security-policy"] == "frame-ancestors 'none'"


def test_studio_uses_the_guard():
    response = TestClient(studio).get("/api/health")
    assert response.headers["x-frame-options"] == "SAMEORIGIN"
    assert "frame-ancestors 'self'" in response.headers["content-security-policy"]
