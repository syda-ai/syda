"""Sign-up modes (open, invite, closed), invite codes and the admin CLI."""

import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from app import admin, database
from app.models.entities import InviteCode
from app.models.user import User
from app.registration import create_invite, hash_code

PASSWORD = "correct-horse-battery"


def _register(client, email, code=None, password=PASSWORD):
    body = {"email": email, "password": password, "display_name": email.split("@")[0]}
    if code is not None:
        body["invite_code"] = code
    return client.post("/api/auth/register", json=body)


def _invite(**kwargs) -> tuple[int, str]:
    with database.SessionLocal() as db:
        invite, code = create_invite(db, **kwargs)
        return invite.id, code


def _uses(invite_id: int) -> int:
    with database.SessionLocal() as db:
        return db.get(InviteCode, invite_id).uses


def test_open_mode_is_the_default(real_auth_app):
    with TestClient(real_auth_app) as client:
        assert client.get("/api/auth/registration").json() == {"mode": "open"}
        assert _register(client, "open@example.com").status_code == 201


def test_closed_mode_refuses_sign_up(real_auth_app, monkeypatch):
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "closed")
    with TestClient(real_auth_app) as client:
        assert client.get("/api/auth/registration").json() == {"mode": "closed"}
        response = _register(client, "closed@example.com")
        assert response.status_code == 403
        assert response.json()["detail"] == "REGISTER_CLOSED"


def test_unknown_mode_fails_closed(real_auth_app, monkeypatch):
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "sometimes")
    with TestClient(real_auth_app) as client:
        assert client.get("/api/auth/registration").json() == {"mode": "closed"}
        assert _register(client, "x@example.com").status_code == 403


def test_invite_mode_requires_a_valid_code_and_counts_uses(real_auth_app, monkeypatch):
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "invite")
    with TestClient(real_auth_app) as client:
        assert client.get("/api/auth/registration").json() == {"mode": "invite"}
        invite_id, code = _invite(uses=1, note="first tester")

        missing = _register(client, "a@example.com")
        assert missing.status_code == 400 and missing.json()["detail"] == "REGISTER_INVITE_REQUIRED"
        wrong = _register(client, "a@example.com", "not-a-real-code")
        assert wrong.status_code == 400 and wrong.json()["detail"] == "REGISTER_INVITE_INVALID"

        assert _register(client, "a@example.com", f"  {code} ").status_code == 201
        assert _uses(invite_id) == 1
        used_up = _register(client, "b@example.com", code)
        assert used_up.status_code == 400 and used_up.json()["detail"] == "REGISTER_INVITE_INVALID"

        # The account works, and the code never landed on it.
        login = client.post("/api/auth/cookie/login", data={"username": "a@example.com", "password": PASSWORD})
        assert login.status_code == 204
        assert "invite_code" not in client.get("/api/auth/me").json()


def test_failed_registration_does_not_use_the_code(real_auth_app, monkeypatch):
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "invite")
    with TestClient(real_auth_app) as client:
        first_id, first = _invite(uses=1)
        assert _register(client, "taken@example.com", first).status_code == 201

        invite_id, code = _invite(uses=1)
        short = _register(client, "new@example.com", code, password="short")
        assert short.status_code == 400 and short.json()["detail"]["code"] == "REGISTER_INVALID_PASSWORD"
        assert _uses(invite_id) == 0
        duplicate = _register(client, "taken@example.com", code)
        assert duplicate.json()["detail"] == "REGISTER_USER_ALREADY_EXISTS"
        assert _uses(invite_id) == 0
        assert _register(client, "new@example.com", code).status_code == 201
        assert _uses(invite_id) == 1


def test_expired_and_revoked_codes_are_refused(real_auth_app, monkeypatch):
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "invite")
    with TestClient(real_auth_app) as client:
        expired_id, expired = _invite(uses=5)
        revoked_id, revoked = _invite(uses=5)
        with database.SessionLocal() as db:
            db.get(InviteCode, expired_id).expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
            db.get(InviteCode, revoked_id).revoked = True
            db.commit()
        assert _register(client, "e@example.com", expired).json()["detail"] == "REGISTER_INVITE_INVALID"
        assert _register(client, "r@example.com", revoked).json()["detail"] == "REGISTER_INVITE_INVALID"
        _, future = _invite(uses=1, expires_days=1)
        assert _register(client, "f@example.com", future).status_code == 201


def test_concurrent_sign_ups_cannot_overuse_a_code(real_auth_app, monkeypatch):
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "invite")
    with TestClient(real_auth_app):  # runs startup migrations
        invite_id, code = _invite(uses=2)

    async def race():
        transport = httpx.ASGITransport(app=real_auth_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://studio.test") as client:
            return await asyncio.gather(*[
                client.post("/api/auth/register", json={
                    "email": f"racer{number}@example.com", "password": PASSWORD,
                    "display_name": "Racer", "invite_code": code,
                })
                for number in range(6)
            ])

    statuses = sorted(response.status_code for response in asyncio.run(race()))
    assert statuses.count(201) == 2
    assert all(status == 400 for status in statuses if status != 201)
    assert _uses(invite_id) == 2
    with database.SessionLocal() as db:
        assert db.query(User).count() == 2


def test_admin_cli_prints_the_code_once_and_stores_only_its_hash(real_auth_app, monkeypatch, capsys):
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "invite")
    assert admin.main(["invites", "create", "--uses", "3", "--expires-days", "7", "--note", "design partners"]) == 0
    created = capsys.readouterr().out
    code = created.strip().splitlines()[-1]
    assert "shown only now" in created and len(code) >= 20

    with database.SessionLocal() as db:
        invite = db.query(InviteCode).one()
        assert invite.code_hash == hash_code(code)
        assert code not in {invite.code_hash, invite.note}
        assert (invite.max_uses, invite.uses, invite.note) == (3, 0, "design partners")

    assert admin.main(["invites", "list"]) == 0
    listing = capsys.readouterr().out
    assert code not in listing and "active" in listing and "0/3" in listing and "design partners" in listing

    with TestClient(real_auth_app) as client:
        assert _register(client, "partner@example.com", code).status_code == 201
        assert admin.main(["invites", "revoke", str(invite.id)]) == 0
        assert "revoked" in capsys.readouterr().out
        assert _register(client, "partner2@example.com", code).json()["detail"] == "REGISTER_INVITE_INVALID"

    assert admin.main(["invites", "list"]) == 0
    assert "revoked" in capsys.readouterr().out
    assert admin.main(["invites", "revoke", "999"]) == 1
    with pytest.raises(SystemExit):
        admin.main(["invites", "create", "--uses", "many"])
