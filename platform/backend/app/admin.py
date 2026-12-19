"""Studio administration from the command line (run in the backend container).

    python -m app.admin invites create [--uses N] [--expires-days D] [--note TEXT]
    python -m app.admin invites list
    python -m app.admin invites revoke ID
"""

import argparse
import sys
from datetime import datetime, timezone

from dotenv import load_dotenv

# Same configuration sources as the API (see app.main).
load_dotenv(override=True)
load_dotenv("backend/.env", override=True)

from . import database  # noqa: E402
from .models.entities import InviteCode  # noqa: E402
from .registration import create_invite, registration_mode  # noqa: E402


def _status(invite: InviteCode, now: datetime) -> str:
    if invite.revoked:
        return "revoked"
    expires_at = invite.expires_at
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at is not None and expires_at <= now:
        return "expired"
    if invite.uses >= invite.max_uses:
        return "used up"
    return "active"


def _date(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if value else "never"


def invites_create(args) -> int:
    if args.uses < 1:
        print("--uses must be at least 1.", file=sys.stderr)
        return 2
    if args.expires_days is not None and args.expires_days <= 0:
        print("--expires-days must be more than 0.", file=sys.stderr)
        return 2
    with database.SessionLocal() as db:
        invite, code = create_invite(db, uses=args.uses, expires_days=args.expires_days, note=args.note or "")
        print(f"Invite {invite.id} created: {invite.max_uses} use(s), expires {_date(invite.expires_at)}.")
        print("Code (shown only now; it is stored hashed):")
        print(code)
    if registration_mode() != "invite":
        print(f"Note: SYDA_REGISTRATION_MODE is '{registration_mode()}'; codes are only asked for in 'invite' mode.", file=sys.stderr)
    return 0


def invites_list(args) -> int:
    now = datetime.now(timezone.utc)
    with database.SessionLocal() as db:
        invites = db.query(InviteCode).order_by(InviteCode.id).all()
    if not invites:
        print("No invites yet. Create one with: python -m app.admin invites create")
        return 0
    print(f"{'ID':>4}  {'STATUS':<8}  {'USES':>7}  {'EXPIRES':<16}  {'CREATED':<16}  NOTE")
    for invite in invites:
        uses = f"{invite.uses}/{invite.max_uses}"
        print(f"{invite.id:>4}  {_status(invite, now):<8}  {uses:>7}  {_date(invite.expires_at):<16}  {_date(invite.created_at):<16}  {invite.note}")
    return 0


def invites_revoke(args) -> int:
    with database.SessionLocal() as db:
        invite = db.get(InviteCode, args.id)
        if invite is None:
            print(f"No invite with id {args.id}.", file=sys.stderr)
            return 1
        invite.revoked = True
        db.commit()
    print(f"Invite {args.id} revoked.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.admin", description="Syda Studio administration.")
    commands = parser.add_subparsers(dest="command", required=True)
    invites = commands.add_parser("invites", help="Manage sign-up invite codes.").add_subparsers(dest="action", required=True)

    create = invites.add_parser("create", help="Create a code and print it once.")
    create.add_argument("--uses", type=int, default=1, help="How many accounts it can create (default 1).")
    create.add_argument("--expires-days", type=float, default=None, help="Days until it expires (default: never).")
    create.add_argument("--note", default="", help="Who or what it is for (max 200 characters).")
    create.set_defaults(handler=invites_create)

    invites.add_parser("list", help="List invites (codes are never shown).").set_defaults(handler=invites_list)

    revoke = invites.add_parser("revoke", help="Stop a code from being used.")
    revoke.add_argument("id", type=int)
    revoke.set_defaults(handler=invites_revoke)

    args = parser.parse_args(argv)
    database.migrate()
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
