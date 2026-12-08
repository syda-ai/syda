"""Per-user usage limits, configured by environment variables. 0 means unlimited."""

import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from .models.entities import JobRecord
from .models.user import User

DEFAULTS = {
    "SYDA_MAX_ACTIVE_JOBS_PER_USER": 2,
    "SYDA_MAX_JOBS_PER_DAY": 100,
    "SYDA_MAX_ROWS_PER_JOB": 1_000_000,
    "SYDA_CHAT_REQUESTS_PER_MINUTE": 30,
}
UNFINISHED_JOB_STATUSES = ("queued", "generating", "validating", "evaluating")
# SQLite has no row locks; serialize this process's job admission instead.
admission_lock = threading.Lock()


def limit(name: str) -> int:
    """Read a limit at call time, so operators and tests can change it without a restart."""
    try:
        return max(0, int(os.getenv(name, str(DEFAULTS[name]))))
    except ValueError:
        return DEFAULTS[name]


def check_rows_per_job(total_rows: int) -> None:
    maximum = limit("SYDA_MAX_ROWS_PER_JOB")
    if maximum and total_rows > maximum:
        raise HTTPException(
            status_code=429,
            detail=(
                f"This run would create {total_rows:,} rows; this server allows up to {maximum:,} per run. "
                "Lower the scenario instances or rows per instance."
            ),
        )


def admit_job(db: Session, user: User) -> None:
    """Raise 429 when ``user`` may not start another job. Call inside the job's transaction.

    On PostgreSQL the user's row is locked until the caller commits, so two
    simultaneous requests can't both pass the count check.
    """
    active_limit = limit("SYDA_MAX_ACTIVE_JOBS_PER_USER")
    daily_limit = limit("SYDA_MAX_JOBS_PER_DAY")
    if not active_limit and not daily_limit:
        return
    if db.bind is not None and db.bind.dialect.name == "postgresql":
        db.query(User.id).filter(User.id == user.id).with_for_update().first()
    owned = db.query(JobRecord).filter(JobRecord.user_id == user.id)
    if active_limit and owned.filter(JobRecord.status.in_(UNFINISHED_JOB_STATUSES)).count() >= active_limit:
        raise HTTPException(
            status_code=429,
            detail=(
                f"You already have {active_limit} run{'s' if active_limit != 1 else ''} in progress, the most this "
                "server allows at once. Wait for one to finish or cancel it, then try again."
            ),
        )
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=24)
    if daily_limit and owned.filter(JobRecord.created_at >= since).count() >= daily_limit:
        raise HTTPException(
            status_code=429,
            detail=f"You've started {daily_limit} runs in the last 24 hours, the most this server allows. Try again later.",
        )


class SlidingWindow:
    """In-process limiter: at most N events per key in any rolling window."""

    def __init__(self, window_seconds: float = 60.0):
        self.window = window_seconds
        self.events: dict[Any, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def hit(self, key: Any, maximum: int) -> float | None:
        """Record an event, or return the seconds to wait when the key is over its limit."""
        now = time.monotonic()
        with self.lock:
            events = self.events[key]
            while events and events[0] <= now - self.window:
                events.popleft()
            if len(events) >= maximum:
                return max(1.0, events[0] + self.window - now)
            events.append(now)
            return None

    def reset(self) -> None:
        with self.lock:
            self.events.clear()


chat_window = SlidingWindow()


def check_chat_rate(user_id: Any) -> None:
    maximum = limit("SYDA_CHAT_REQUESTS_PER_MINUTE")
    if not maximum:
        return
    wait = chat_window.hit(user_id, maximum)
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail=f"You're sending messages faster than this server allows ({maximum} a minute). Wait a moment and try again.",
            headers={"Retry-After": str(int(wait) + 1)},
        )
