"""Sign-in methods (SYDA_SIGN_IN_METHODS) and one-time email codes."""

import re
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app import database, mailer
from app.api import email_sign_in
from app.models.entities import EmailSignInCode, InviteCode
from app.models.user import User
from app.registration import create_invite

PASSWORD = "correct-horse-battery"


@pytest.fixture
def outbox(monkeypatch):
    sent: list[dict] = []
    monkeypatch.setenv("SYDA_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SYDA_EMAIL_FROM", "Studio <no-reply@example.test>")
    monkeypatch.setattr(email_sign_in, "send_email", lambda to, subject, text, html=None: sent.append({"to": to, "subject": subject, "text": text, "html": html}))
    return sent


@pytest.fixture
def email_only(real_auth_app, monkeypatch, outbox):
    monkeypatch.setenv("SYDA_SIGN_IN_METHODS", "email_code")
    return real_auth_app


def _code(message: dict) -> str:
    return re.search(r"\b(\d{6})\b", message["subject"]).group(1)


def _request(client, email):
    return client.post("/api/auth/email-code/request", json={"email": email})


def _verify(client, email, code, **extra):
    return client.post("/api/auth/email-code/verify", json={"email": email, "code": code, **extra})


def _register_password_user(app, monkeypatch, email: str) -> None:
    monkeypatch.setenv("SYDA_SIGN_IN_METHODS", "password")
    with TestClient(app) as client:
        response = client.post("/api/auth/register", json={"email": email, "password": PASSWORD, "display_name": "Existing"})
        assert response.status_code == 201, response.text


def _age_codes(email: str, seconds: int) -> None:
    """Move an address's codes back in time (to get past the resend wait)."""
    with database.SessionLocal() as db:
        for row in db.query(EmailSignInCode).filter(EmailSignInCode.email == email):
            row.created_at = row.created_at - timedelta(seconds=seconds)
        db.commit()


def test_password_is_the_default_and_email_codes_are_off(real_auth_app, outbox):
    with TestClient(real_auth_app) as client:
        policy = client.get("/api/auth/registration").json()
        assert policy["methods"] == ["password"]
        assert policy["mode"] == "open"
        assert _request(client, "a@example.com").status_code == 403
        assert _verify(client, "a@example.com", "123456").status_code == 403
    assert outbox == []


def test_email_only_turns_off_password_sign_in_and_sign_up(email_only, monkeypatch):
    _register_password_user(email_only, monkeypatch, "old@example.com")
    monkeypatch.setenv("SYDA_SIGN_IN_METHODS", "email_code")
    with TestClient(email_only) as client:
        policy = client.get("/api/auth/registration").json()
        assert policy["methods"] == ["email_code"] and policy["emailReady"] is True
        login = client.post("/api/auth/cookie/login", data={"username": "old@example.com", "password": PASSWORD})
        assert login.status_code == 403 and login.json()["detail"] == "SIGN_IN_METHOD_DISABLED"
        register = client.post("/api/auth/register", json={"email": "new@example.com", "password": PASSWORD, "display_name": "N"})
        assert register.status_code == 403
        # Logging out is never blocked.
        assert client.post("/api/auth/cookie/logout").status_code in (204, 401)


def test_existing_account_signs_in_with_a_code_once(email_only, monkeypatch, outbox):
    _register_password_user(email_only, monkeypatch, "old@example.com")
    monkeypatch.setenv("SYDA_SIGN_IN_METHODS", "email_code")
    with TestClient(email_only) as client:
        response = _request(client, "Old@Example.com")
        assert response.status_code == 202 and response.json() == {"sent": True, "expiresInMinutes": 10}
        assert len(outbox) == 1 and outbox[0]["to"] == "old@example.com"
        code = _code(outbox[0])
        assert code in outbox[0]["text"] and code in outbox[0]["html"]

        assert client.get("/api/auth/me").status_code == 401
        signed_in = _verify(client, "old@example.com", code)
        assert signed_in.status_code == 204, signed_in.text
        me = client.get("/api/auth/me").json()
        assert me["email"] == "old@example.com" and me["is_verified"] is True

    with TestClient(email_only) as other:
        reused = _verify(other, "old@example.com", code)
        assert reused.status_code == 400 and reused.json()["detail"] == "EMAIL_CODE_INVALID"


def test_new_address_creates_an_account_after_asking_for_a_name(email_only, outbox):
    with TestClient(email_only) as client:
        assert _request(client, "new@example.com").status_code == 202
        code = _code(outbox[0])
        details = _verify(client, "new@example.com", code)
        assert details.status_code == 409
        assert details.json()["detail"] == {"code": "ACCOUNT_DETAILS_REQUIRED", "invite": False}
        created = _verify(client, "new@example.com", code, display_name="Nia")
        assert created.status_code == 204, created.text
        me = client.get("/api/auth/me").json()
        assert me["display_name"] == "Nia" and me["is_verified"] is True
    with database.SessionLocal() as db:
        assert db.query(User).count() == 1


def test_invite_mode_needs_a_valid_invite_for_new_addresses(email_only, monkeypatch, outbox):
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "invite")
    with TestClient(email_only) as client:
        with database.SessionLocal() as db:
            invite, invite_code = create_invite(db, uses=1)
            invite_id = invite.id
        _request(client, "new@example.com")
        code = _code(outbox[0])
        details = _verify(client, "new@example.com", code, display_name="Nia")
        assert details.status_code == 409 and details.json()["detail"]["invite"] is True
        wrong = _verify(client, "new@example.com", code, display_name="Nia", invite_code="not-a-real-code")
        assert wrong.status_code == 400 and wrong.json()["detail"] == "REGISTER_INVITE_INVALID"
        # A refused invite doesn't use up the email code.
        created = _verify(client, "new@example.com", code, display_name="Nia", invite_code=invite_code)
        assert created.status_code == 204, created.text
    with database.SessionLocal() as db:
        assert db.get(InviteCode, invite_id).uses == 1


def test_closed_mode_sends_nothing_to_unknown_addresses_but_answers_the_same(email_only, monkeypatch, outbox):
    _register_password_user(email_only, monkeypatch, "old@example.com")
    monkeypatch.setenv("SYDA_SIGN_IN_METHODS", "email_code")
    monkeypatch.setenv("SYDA_REGISTRATION_MODE", "closed")
    with TestClient(email_only) as client:
        unknown = _request(client, "stranger@example.com")
        known = _request(client, "old@example.com")
        assert unknown.status_code == known.status_code == 202
        assert unknown.json() == known.json()
        assert [message["to"] for message in outbox] == ["old@example.com"]
        # The unknown address is rate limited like a real one.
        assert _request(client, "stranger@example.com").status_code == 429


def test_wrong_codes_lock_the_code_after_five_tries(email_only, outbox):
    with TestClient(email_only) as client:
        _request(client, "new@example.com")
        code = _code(outbox[0])
        wrong = "000000" if code != "000000" else "111111"
        for _ in range(5):
            assert _verify(client, "new@example.com", wrong).status_code == 400
        assert _verify(client, "new@example.com", code, display_name="Nia").status_code == 400


def test_only_the_newest_code_works_and_resends_are_limited(email_only, outbox):
    with TestClient(email_only) as client:
        _request(client, "new@example.com")
        too_soon = _request(client, "new@example.com")
        assert too_soon.status_code == 429 and int(too_soon.headers["Retry-After"]) >= 1
        _age_codes("new@example.com", 31)
        _request(client, "new@example.com")
        first, second = _code(outbox[0]), _code(outbox[1])
        if first != second:
            assert _verify(client, "new@example.com", first, display_name="N").status_code == 400
        assert _verify(client, "new@example.com", second, display_name="N").status_code == 204

        for _ in range(5):
            _age_codes("other@example.com", 31)
            assert _request(client, "other@example.com").status_code == 202
        _age_codes("other@example.com", 31)
        # Five sends in the last hour is the most for one address.
        limited = _request(client, "other@example.com")
        assert limited.status_code == 429 and limited.json()["detail"] == "EMAIL_CODE_LIMIT"


def test_server_wide_send_limit(email_only, monkeypatch):
    monkeypatch.setenv("SYDA_SIGN_IN_CODES_PER_HOUR", "2")
    with TestClient(email_only) as client:
        assert _request(client, "a@example.com").status_code == 202
        assert _request(client, "b@example.com").status_code == 202
        assert _request(client, "c@example.com").status_code == 429


def test_expired_codes_do_not_work(email_only, outbox):
    with TestClient(email_only) as client:
        _request(client, "new@example.com")
        with database.SessionLocal() as db:
            row = db.query(EmailSignInCode).one()
            row.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
            db.commit()
        assert _verify(client, "new@example.com", _code(outbox[0]), display_name="N").status_code == 400


def test_no_email_settings_means_no_codes(real_auth_app, monkeypatch):
    monkeypatch.setenv("SYDA_SIGN_IN_METHODS", "email_code")
    for name in ("SYDA_SMTP_HOST", "SYDA_EMAIL_FROM", "SYDA_EMAIL_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(real_auth_app) as client:
        assert client.get("/api/auth/registration").json()["emailReady"] is False
        response = _request(client, "a@example.com")
        assert response.status_code == 503 and response.json()["detail"] == "EMAIL_NOT_CONFIGURED"


def test_both_methods_keep_password_sign_in_for_existing_accounts(real_auth_app, monkeypatch, outbox):
    _register_password_user(real_auth_app, monkeypatch, "old@example.com")
    monkeypatch.setenv("SYDA_SIGN_IN_METHODS", "password, email_code")
    with TestClient(real_auth_app) as client:
        assert client.get("/api/auth/registration").json()["methods"] == ["password", "email_code"]
        login = client.post("/api/auth/cookie/login", data={"username": "old@example.com", "password": PASSWORD})
        assert login.status_code == 204
        # New accounts come through a code, which proves the address.
        register = client.post("/api/auth/register", json={"email": "new@example.com", "password": PASSWORD, "display_name": "N"})
        assert register.status_code == 403


def test_unknown_methods_are_ignored(real_auth_app, monkeypatch):
    monkeypatch.setenv("SYDA_SIGN_IN_METHODS", "magic, ,")
    with TestClient(real_auth_app) as client:
        assert client.get("/api/auth/registration").json()["methods"] == ["password"]


class _FakeSMTP:
    instances: list["_FakeSMTP"] = []

    def __init__(self, host, port, timeout=None, context=None):
        self.host, self.port, self.calls = host, port, []
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        self.calls.append("starttls")

    def login(self, username, password):
        self.calls.append(("login", username))

    def send_message(self, message):
        self.calls.append(("send", message["To"], message["From"], message["Subject"]))


def test_mailer_speaks_smtp_with_starttls(monkeypatch):
    _FakeSMTP.instances.clear()
    monkeypatch.setattr(mailer.smtplib, "SMTP", _FakeSMTP)
    monkeypatch.delenv("SYDA_EMAIL_BACKEND", raising=False)
    monkeypatch.setenv("SYDA_SMTP_HOST", "smtp.example.test")
    monkeypatch.delenv("SYDA_SMTP_PORT", raising=False)
    monkeypatch.delenv("SYDA_SMTP_SECURITY", raising=False)
    monkeypatch.setenv("SYDA_SMTP_USERNAME", "user")
    monkeypatch.setenv("SYDA_SMTP_PASSWORD", "secret")
    monkeypatch.setenv("SYDA_EMAIL_FROM", "Syda Studio <no-reply@example.test>")
    mailer.send_email("a@example.com", "Hello", "Body", "<p>Body</p>")
    (smtp,) = _FakeSMTP.instances
    assert (smtp.host, smtp.port) == ("smtp.example.test", 587)
    assert smtp.calls[0] == "starttls" and smtp.calls[1] == ("login", "user")
    assert smtp.calls[2] == ("send", "a@example.com", "Syda Studio <no-reply@example.test>", "Hello")


def test_mailer_needs_host_and_sender(monkeypatch):
    monkeypatch.delenv("SYDA_EMAIL_BACKEND", raising=False)
    monkeypatch.setenv("SYDA_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SYDA_EMAIL_FROM", "not an address")
    assert mailer.email_configured() is False
    with pytest.raises(mailer.EmailNotConfigured):
        mailer.send_email("a@example.com", "Hello", "Body")


def test_the_email_names_only_a_configured_public_url(email_only, monkeypatch, outbox):
    monkeypatch.setenv("SYDA_PUBLIC_URL", "https://studio.example.test/")
    with TestClient(email_only) as client:
        _request(client, "a@example.com")
        monkeypatch.delenv("SYDA_PUBLIC_URL")
        _request(client, "b@example.com")
    assert "https://studio.example.test within 10 minutes" in outbox[0]["text"]
    assert "Enter it on the sign-in page within 10 minutes" in outbox[1]["text"]
    assert "testserver" not in outbox[1]["text"] and "testserver" not in outbox[1]["html"]
    # Without a public URL there is nothing safe to link to.
    assert "http" not in outbox[1]["text"] and "href" not in outbox[1]["html"]


def test_the_email_links_to_the_sign_in_page_with_the_code_in_the_fragment(email_only, monkeypatch, outbox):
    monkeypatch.setenv("SYDA_PUBLIC_URL", "https://studio.example.test/")
    with TestClient(email_only) as client:
        _request(client, "Pat+test@Example.com")
    code = _code(outbox[0])
    link = f"https://studio.example.test/login#email=pat%2Btest%40example.com&code={code}"
    assert link in outbox[0]["text"]
    assert f'href="{link.replace("&", "&amp;")}"' in outbox[0]["html"]
    # The code never goes in the query string, which servers and proxies log.
    assert "?" not in link
