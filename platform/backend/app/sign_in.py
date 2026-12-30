"""How people sign in: SYDA_SIGN_IN_METHODS, a comma-separated list.

    password    email and password (the default)
    email_code  a one-time code sent to the person's email; no separate sign-up

With ``email_code`` on, accounts are only created through a code, which proves
the person owns the address. Password sign-up is then off, and ``password``
(if also listed) only lets existing accounts sign in with their password.
"""

import logging
import os

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)
METHODS = ("password", "email_code")


def sign_in_methods() -> list[str]:
    """Read at call time, so operators and tests can change it without a restart."""
    raw = os.getenv("SYDA_SIGN_IN_METHODS", "password")
    methods: list[str] = []
    for item in raw.split(","):
        name = item.strip().lower()
        if not name:
            continue
        if name not in METHODS:
            logger.warning("Ignoring unknown sign-in method %r in SYDA_SIGN_IN_METHODS.", name)
        elif name not in methods:
            methods.append(name)
    if not methods:
        logger.warning("SYDA_SIGN_IN_METHODS lists no known method; using password.")
        methods = ["password"]
    return methods


def password_sign_in_enabled() -> bool:
    return "password" in sign_in_methods()


def password_sign_up_enabled() -> bool:
    methods = sign_in_methods()
    return "password" in methods and "email_code" not in methods


def email_code_enabled() -> bool:
    return "email_code" in sign_in_methods()


def guard_password_login(request: Request) -> None:
    """Dependency for the cookie auth router: refuse password login when it is off; logout stays."""
    if request.url.path.endswith("/login") and not password_sign_in_enabled():
        raise HTTPException(status_code=403, detail="SIGN_IN_METHOD_DISABLED")


def guard_password_sign_up() -> None:
    if not password_sign_up_enabled():
        raise HTTPException(status_code=403, detail="SIGN_IN_METHOD_DISABLED")
