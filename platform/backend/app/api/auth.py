"""FastAPI Users cookie authentication and shared-workspace identity routes."""

import asyncio
import logging
import os
import secrets
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi_users import BaseUserManager, FastAPIUsers, UUIDIDMixin, InvalidPasswordException, schemas
from fastapi_users.authentication import AuthenticationBackend, CookieTransport, JWTStrategy
from fastapi_users_db_sqlalchemy import SQLAlchemyUserDatabase
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from .. import database, extensions
from ..database import get_async_db
from ..models.entities import JobRecord, ScenarioRecord
from ..models.user import User
from ..mailer import email_configured
from ..registration import consume_invite, registration_mode
from ..sign_in import email_code_enabled, guard_password_login, guard_password_sign_up, sign_in_methods

logger = logging.getLogger(__name__)


MIN_SECRET_LENGTH = 32


def _auth_secret() -> str:
    configured = os.getenv("AUTH_SECRET_KEY")
    if configured:
        return configured
    path = Path(os.getenv("SYDA_SETTINGS_DIR") or Path(__file__).resolve().parents[2] / "data" / "settings") / "auth_secret"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        saved = path.read_text().strip()
    except FileNotFoundError:
        saved = ""
    if len(saved) >= MIN_SECRET_LENGTH:
        return saved
    if saved or path.exists():
        # An empty or truncated file (an interrupted first start, a bad restore)
        # would sign every session with a guessable key. Replace it.
        logger.warning("Auth secret file is empty or too short; generating a new one. Existing sessions end.")
    secret = secrets.token_urlsafe(64)
    descriptor, name = tempfile.mkstemp(prefix=".auth-secret-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as file:
            file.write(secret)
        os.chmod(name, 0o600)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return secret


SECRET = _auth_secret()
COOKIE_TRANSPORT = CookieTransport(
    cookie_name="syda_session",
    cookie_max_age=30 * 24 * 60 * 60,
    cookie_secure=os.getenv("COOKIE_SECURE", "false").lower() == "true",
    cookie_samesite="lax",
)


async def get_user_db(session: AsyncSession = Depends(get_async_db)):
    yield SQLAlchemyUserDatabase(session, User)


class UserManager(UUIDIDMixin, BaseUserManager[User, uuid.UUID]):
    reset_password_token_secret = SECRET
    verification_token_secret = SECRET

    async def validate_password(self, password: str, user) -> None:
        if len(password) < 10 or len(password) > 1024:
            raise InvalidPasswordException(reason="Use a password between 10 and 1024 characters.")

    async def create(self, user_create, safe: bool = False, request: Request | None = None) -> User:
        mode = registration_mode()
        if mode == "closed":
            raise HTTPException(status_code=403, detail="REGISTER_CLOSED")
        if mode == "open":
            return await super().create(user_create, safe, request)
        code = (getattr(user_create, "invite_code", None) or "").strip()
        if not code:
            raise HTTPException(status_code=400, detail="REGISTER_INVITE_REQUIRED")
        session = self.user_db.session
        # The use is committed together with the new account, or not at all.
        if not await consume_invite(session, code):
            await session.rollback()
            raise HTTPException(status_code=400, detail="REGISTER_INVITE_INVALID")
        try:
            return await super().create(user_create, safe, request)
        except BaseException:
            await session.rollback()
            raise

    async def on_after_register(self, user: User, request: Request | None = None) -> None:
        # Blocking database work runs in a thread, so other requests (and their
        # open transactions) keep moving while it waits for the database.
        await asyncio.to_thread(_adopt_legacy_data_for_first_account, user.id)
        await asyncio.to_thread(extensions.emit, "user.registered", user=user)


def _adopt_legacy_data_for_first_account(user_id: uuid.UUID) -> None:
    # If an account is added to an installation that still has pre-auth data,
    # adopt that legacy shared data for the first account only.
    from ..provider_settings import adopt_legacy_shared_data

    with database.SessionLocal() as session:
        account_count = session.query(User.id).count()
        if account_count == 1:
            adopt_legacy_shared_data(session, user_id)
        else:
            legacy_count = (
                session.query(ScenarioRecord).filter(ScenarioRecord.user_id.is_(None)).count()
                + session.query(JobRecord).filter(JobRecord.user_id.is_(None)).count()
            )
            if legacy_count:
                logger.warning("Leaving %s legacy shared records unassigned after another account registered.", legacy_count)


async def get_user_manager(user_db=Depends(get_user_db)):
    yield UserManager(user_db)


def get_jwt_strategy() -> JWTStrategy:
    return JWTStrategy(secret=SECRET, lifetime_seconds=30 * 24 * 60 * 60)


auth_backend = AuthenticationBackend(
    name="cookie",
    transport=COOKIE_TRANSPORT,
    get_strategy=get_jwt_strategy,
)
fastapi_users = FastAPIUsers[User, uuid.UUID](get_user_manager, [auth_backend])
current_active_user = fastapi_users.current_user(active=True)

router = APIRouter(tags=["Authentication"])
router.include_router(fastapi_users.get_auth_router(auth_backend), prefix="/auth/cookie", dependencies=[Depends(guard_password_login)])


class UserRead(schemas.BaseUser[uuid.UUID]):
    display_name: str


class UserCreate(schemas.BaseUserCreate):
    display_name: str = Field(min_length=1, max_length=120)
    # Checked and consumed in invite mode; never stored on the user.
    invite_code: str | None = Field(default=None, max_length=200, exclude=True)


router.include_router(
    fastapi_users.get_register_router(UserRead, UserCreate), prefix="/auth", dependencies=[Depends(guard_password_sign_up)]
)


@router.get("/auth/registration")
def registration_policy():
    """Public: lets the sign-in pages show the right methods, invite field or closed notice."""
    methods = sign_in_methods()
    return {"mode": registration_mode(), "methods": methods, "emailReady": email_code_enabled() and email_configured()}


@router.get("/auth/me", response_model=UserRead)
async def me(user: User = Depends(current_active_user)):
    return user


async def require_authenticated(request: Request, user: User = Depends(current_active_user)) -> User:
    request.state.current_user = user
    return user
