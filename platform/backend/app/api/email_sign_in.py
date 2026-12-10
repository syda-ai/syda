"""Sign in with a one-time code sent by email (SYDA_SIGN_IN_METHODS=email_code).

1. POST /auth/email-code/request {email}: always answers the same way, whether
   or not an account exists, and sends a 6-digit code in the background.
2. POST /auth/email-code/verify {email, code}: a right code signs the person in
   (session cookie). If the address has no account yet, the first answer is 409
   ACCOUNT_DETAILS_REQUIRED; the page then asks for a name (and an invite code in
   invite mode) and sends the same code again with them, which creates the account.

A code lasts 10 minutes and allows 5 wrong tries. Only the newest code for an
address works. Sends are limited per address and per server (see LIMITS).
"""

import hashlib
import hmac
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from html import escape
from urllib.parse import quote, urlencode

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi_users import exceptions
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import delete, func, select, update

from ..mailer import email_configured, send_email
from ..models.entities import EmailSignInCode
from ..registration import registration_mode
from ..sign_in import email_code_enabled
from .auth import SECRET, UserCreate, auth_backend, get_jwt_strategy, get_user_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth/email-code", tags=["Authentication"])

CODE_MINUTES = 10
MAX_ATTEMPTS = 5
RESEND_SECONDS = 30
PER_ADDRESS_PER_HOUR = 5
DEFAULT_PER_SERVER_PER_HOUR = 200


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize(email: str) -> str:
    return email.strip().lower()


def _code_hash(email: str, code: str) -> str:
    return hmac.new(SECRET.encode(), f"email-code:{email}:{code}".encode(), hashlib.sha256).hexdigest()


def _per_server_limit() -> int:
    try:
        return max(0, int(os.getenv("SYDA_SIGN_IN_CODES_PER_HOUR", str(DEFAULT_PER_SERVER_PER_HOUR))))
    except ValueError:
        return DEFAULT_PER_SERVER_PER_HOUR


def _require_enabled() -> None:
    if not email_code_enabled():
        raise HTTPException(status_code=403, detail="SIGN_IN_METHOD_DISABLED")


class CodeRequest(BaseModel):
    email: EmailStr


class CodeVerify(BaseModel):
    email: EmailStr
    code: str = Field(min_length=1, max_length=20)
    display_name: str | None = Field(default=None, max_length=120)
    invite_code: str | None = Field(default=None, max_length=200)


def _message(code: str, email: str) -> tuple[str, str, str]:
    # Requests reach the API through the frontend's proxy, so the request's own
    # URL is an internal one; only a configured public URL is named or linked.
    site = os.getenv("SYDA_PUBLIC_URL", "").strip().rstrip("/")
    if not site.startswith(("http://", "https://")):
        site = ""
    where = f"the sign-in page at {site}" if site else "the sign-in page"
    # The code rides in the fragment, which browsers never send to a server, so
    # it stays out of access logs and Referer headers. The page fills the code
    # in and waits for a click, so mail scanners that open links don't use it up.
    link = f"{site}/login#{urlencode({'email': email, 'code': code}, quote_via=quote)}" if site else ""
    subject = f"{code} is your Syda sign-in code"
    text = f"Your Syda sign-in code is {code}\n\nEnter it on {where} within {CODE_MINUTES} minutes."
    if link:
        text += f"\n\nOr open this link to sign in:\n{link}"
    text += "\n\nIf you didn't ask to sign in, you can ignore this email. Nobody can sign in without the code."
    button = (
        f'<p style="margin:0 0 16px"><a href="{escape(link)}" style="display:inline-block;background:#111;color:#fff;'
        'text-decoration:none;font-weight:600;padding:12px 20px;border-radius:8px">Sign in to Syda</a></p>'
    ) if link else ""
    html = (
        '<div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:420px;margin:0 auto;padding:24px;color:#111">'
        '<p style="margin:0 0 16px">Your Syda sign-in code is</p>'
        f'<p style="font-size:32px;font-weight:700;letter-spacing:8px;margin:0 0 16px;font-family:ui-monospace,Menlo,monospace">{escape(code)}</p>'
        f'<p style="margin:0 0 16px;color:#444">Enter it on {escape(where)} within {CODE_MINUTES} minutes{", or use the button below" if link else ""}.</p>'
        f"{button}"
        '<p style="margin:0;color:#666;font-size:13px">If you didn\'t ask to sign in, you can ignore this email. Nobody can sign in without the code.</p>'
        "</div>"
    )
    return subject, text, html


def _deliver(to: str, subject: str, text: str, html: str) -> None:
    try:
        send_email(to, subject, text, html)
    except Exception as error:  # noqa: BLE001 - the person already got a neutral answer
        logger.error("Could not send a sign-in code email: %s", type(error).__name__)


@router.post("/request", status_code=202, dependencies=[Depends(_require_enabled)])
async def request_code(body: CodeRequest, request: Request, background: BackgroundTasks, user_manager=Depends(get_user_manager)):
    if not email_configured():
        raise HTTPException(status_code=503, detail="EMAIL_NOT_CONFIGURED")
    email = _normalize(body.email)
    session = user_manager.user_db.session
    now = _now()
    await session.execute(delete(EmailSignInCode).where(EmailSignInCode.created_at < now - timedelta(days=1)))

    last = await session.scalar(select(func.max(EmailSignInCode.created_at)).where(EmailSignInCode.email == email))
    if last is not None:
        last = last if last.tzinfo else last.replace(tzinfo=timezone.utc)
        wait = RESEND_SECONDS - (now - last).total_seconds()
        if wait > 0:
            await session.commit()
            raise HTTPException(status_code=429, detail="EMAIL_CODE_TOO_SOON", headers={"Retry-After": str(int(wait) + 1)})
    hour_ago = now - timedelta(hours=1)
    recent = await session.scalar(
        select(func.count()).select_from(EmailSignInCode).where(EmailSignInCode.email == email, EmailSignInCode.created_at >= hour_ago)
    )
    per_server = _per_server_limit()
    server_recent = await session.scalar(select(func.count()).select_from(EmailSignInCode).where(EmailSignInCode.created_at >= hour_ago)) if per_server else 0
    if recent >= PER_ADDRESS_PER_HOUR or (per_server and server_recent >= per_server):
        await session.commit()
        raise HTTPException(status_code=429, detail="EMAIL_CODE_LIMIT", headers={"Retry-After": "900"})

    try:
        user = await user_manager.get_by_email(email)
    except exceptions.UserNotExists:
        user = None
    # Mail goes to existing accounts, and to new addresses when this server
    # takes new accounts. A row is stored either way, so the limits (and the
    # answer) don't reveal whether an account exists.
    deliver = (user is not None and user.is_active) or (user is None and registration_mode() != "closed")
    code = f"{secrets.randbelow(10**6):06d}"
    await session.execute(
        update(EmailSignInCode).where(EmailSignInCode.email == email, EmailSignInCode.used.is_(False)).values(used=True)
    )
    session.add(EmailSignInCode(
        email=email,
        code_hash=_code_hash(email, code) if deliver else secrets.token_hex(32),
        created_at=now,
        expires_at=now + timedelta(minutes=CODE_MINUTES),
    ))
    await session.commit()
    if deliver:
        background.add_task(_deliver, email, *_message(code, email))
    return {"sent": True, "expiresInMinutes": CODE_MINUTES}


def _invalid() -> HTTPException:
    return HTTPException(status_code=400, detail="EMAIL_CODE_INVALID")


@router.post("/verify", dependencies=[Depends(_require_enabled)])
async def verify_code(body: CodeVerify, request: Request, user_manager=Depends(get_user_manager)):
    email = _normalize(body.email)
    code = "".join(ch for ch in body.code if ch.isdigit())
    session = user_manager.user_db.session
    row = await session.scalar(
        select(EmailSignInCode)
        .where(EmailSignInCode.email == email, EmailSignInCode.used.is_(False), EmailSignInCode.expires_at > _now())
        .order_by(EmailSignInCode.created_at.desc(), EmailSignInCode.id.desc())
        .limit(1)
    )
    if row is None or row.attempts >= MAX_ATTEMPTS:
        raise _invalid()
    row_id = row.id
    if len(code) != 6 or not hmac.compare_digest(row.code_hash, _code_hash(email, code)):
        await session.execute(
            update(EmailSignInCode)
            .where(EmailSignInCode.id == row_id)
            .values(attempts=EmailSignInCode.attempts + 1)
            .execution_options(synchronize_session=False)
        )
        await session.commit()
        raise _invalid()

    try:
        user = await user_manager.get_by_email(email)
    except exceptions.UserNotExists:
        user = None

    if user is None:
        mode = registration_mode()
        if mode == "closed":
            raise HTTPException(status_code=403, detail="REGISTER_CLOSED")
        name = (body.display_name or "").strip()
        invite = (body.invite_code or "").strip()
        if not name or (mode == "invite" and not invite):
            # The code stays valid for the follow-up that carries these.
            raise HTTPException(status_code=409, detail={"code": "ACCOUNT_DETAILS_REQUIRED", "invite": mode == "invite"})

    # Claim the code in the same transaction as the sign-in's changes, so a code
    # works once even when two requests race.
    claimed = await session.execute(
        update(EmailSignInCode)
        .where(EmailSignInCode.id == row_id, EmailSignInCode.used.is_(False))
        .values(used=True)
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        await session.rollback()
        raise _invalid()

    new_account = user is None
    if new_account:
        user_create = UserCreate(
            email=email,
            password=secrets.token_urlsafe(48),  # never shown; this account signs in by email code
            display_name=name,
            invite_code=invite or None,
        )
        try:
            user = await user_manager.create(user_create, safe=True, request=request)
        except exceptions.UserAlreadyExists:
            await session.rollback()
            raise _invalid()
        except HTTPException:
            await session.rollback()
            raise
        user = await user_manager.user_db.update(user, {"is_verified": True})
    else:
        if not user.is_active:
            await session.rollback()
            raise HTTPException(status_code=400, detail="LOGIN_BAD_CREDENTIALS")
        if not user.is_verified:
            user = await user_manager.user_db.update(user, {"is_verified": True})
        else:
            await session.commit()

    response = await auth_backend.login(get_jwt_strategy(), user)
    await user_manager.on_after_login(user, request, response)
    return response

