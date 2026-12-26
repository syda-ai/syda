"""What people see when something fails, and how we find the details.

People get a plain sentence about what didn't work and what they can do. The
details (exception type and where it was raised) go to the server log with a
short reference that the message names, so a report can be traced. The
exception's own text is never shown, and isn't logged either: it can quote a
provider response, a key or generated data.
"""
from __future__ import annotations

import logging
import secrets
import traceback

logger = logging.getLogger("app.errors")


def where(error: BaseException) -> str:
    """Where an error was raised (file:line function, innermost first), without its message."""
    frames = traceback.extract_tb(error.__traceback__)[-8:]
    return " <- ".join(
        f"{frame.filename.rsplit('/site-packages/', 1)[-1].rsplit('/app/', 1)[-1]}:{frame.lineno} {frame.name}"
        for frame in reversed(frames)
    ) or "unknown"


def log_failure(what: str, error: BaseException, log: logging.Logger = logger) -> str:
    """Log a failure with a new reference and return the reference."""
    reference = secrets.token_hex(4)
    log.warning("Failed %s (reference %s): %s at %s", what, reference, type(error).__name__, where(error))
    return reference


def unexpected(what: str, error: BaseException, log: logging.Logger = logger) -> str:
    """A message for a failure nobody planned for; ``what`` reads after "while" ("saving the chat")."""
    reference = log_failure(what, error, log)
    return f"Something went wrong while {what}. Try again; if it keeps happening, share reference {reference}."
