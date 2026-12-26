"""Studio extensions: add API routes, tables and event handlers without changing Studio.

An extension is a Python package with a ``register(studio)`` function. Studio loads

* every package folder in ``platform/backend/extensions/`` (override the folder
  with ``SYDA_STUDIO_EXTENSIONS_DIR``), and
* every installed distribution that declares a ``syda_studio.extensions`` entry point.

Studio runs the same without any extension. See ``platform/EXTENSIONS.md``.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import re
import sys
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "extensions"
ENTRY_POINT_GROUP = "syda_studio.extensions"
NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")

# Events Studio announces. Handlers are plain functions called with keyword
# arguments. A handler for a ``*.before_*`` event may raise (for example an
# HTTPException) to stop the action; errors in other handlers are logged and
# never break the action that triggered them.
EVENTS = {
    # A new account was created. Arguments: user.
    "user.registered",
    # A run is about to be queued, inside its database transaction.
    # Arguments: db, user, scenario, total_rows (None when unknown).
    "job.before_create",
    # A run reached a final state. Arguments: job_id, user_id, status ("complete" or "failed").
    "job.finished",
}


class ExtensionError(RuntimeError):
    """An extension could not be loaded. Studio refuses to start rather than run without it."""


@dataclass
class _Router:
    router: Any
    authenticated: bool


@dataclass
class Registry:
    names: list[str] = field(default_factory=list)
    routers: list[_Router] = field(default_factory=list)
    handlers: dict[str, list[Callable[..., Any]]] = field(default_factory=lambda: defaultdict(list))
    features: set[str] = field(default_factory=set)
    migrations: list[tuple[str, Path]] = field(default_factory=list)


class Studio:
    """What an extension's ``register(studio)`` receives."""

    def __init__(self, name: str, registry: Registry):
        self.name = name
        self._registry = registry

    def add_router(self, router: Any, *, authenticated: bool = True) -> None:
        """Serve a FastAPI router under /api. Signed-in users only, unless ``authenticated=False``."""
        self._registry.routers.append(_Router(router, authenticated))

    def on(self, event: str, handler: Callable[..., Any]) -> None:
        """Call ``handler(**arguments)`` when Studio announces ``event`` (see ``EVENTS``)."""
        if event not in EVENTS:
            raise ExtensionError(f"Extension {self.name!r}: unknown event {event!r}. Known: {', '.join(sorted(EVENTS))}.")
        self._registry.handlers[event].append(handler)

    def add_feature(self, feature: str) -> None:
        """Advertise a feature name at /api/features so the UI can show or hide things."""
        self._registry.features.add(feature)

    def add_migrations(self, directory: str | Path) -> None:
        """Run the Alembic revisions in ``directory`` after Studio's own.

        They are tracked in their own version table (``alembic_version_<name>``),
        so Studio keeps working if the extension is later removed.
        """
        path = Path(directory).resolve()
        if not path.is_dir():
            raise ExtensionError(f"Extension {self.name!r}: migrations folder {path} does not exist.")
        self._registry.migrations.append((self.name, path))


def _folder_extensions(directory: Path) -> list[tuple[str, Callable[[Studio], None]]]:
    found = []
    if not directory.is_dir():
        return found
    for folder in sorted(directory.iterdir()):
        if not (folder / "__init__.py").is_file():
            continue
        module_name = f"syda_studio_ext_{folder.name}"
        spec = importlib.util.spec_from_file_location(
            module_name, folder / "__init__.py", submodule_search_locations=[str(folder)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as error:
            sys.modules.pop(module_name, None)
            raise ExtensionError(f"Extension {folder.name!r} failed to import: {error}") from error
        found.append((folder.name, getattr(module, "register", None)))
    return found


def _entry_point_extensions() -> list[tuple[str, Callable[[Studio], None]]]:
    found = []
    for point in sorted(entry_points(group=ENTRY_POINT_GROUP), key=lambda p: p.name):
        try:
            found.append((point.name, point.load()))
        except Exception as error:
            raise ExtensionError(f"Extension {point.name!r} failed to import: {error}") from error
    return found


def load(directory: str | Path | None = None) -> Registry:
    """Import and register every extension. Raises ExtensionError if any of them fails."""
    directory = Path(directory or os.getenv("SYDA_STUDIO_EXTENSIONS_DIR") or DEFAULT_DIR)
    registry = Registry()
    for name, register in _folder_extensions(directory) + _entry_point_extensions():
        if not NAME.match(name):
            raise ExtensionError(f"Extension name {name!r} must be lowercase letters, digits or _ (max 40).")
        if name in registry.names:
            raise ExtensionError(f"Two extensions are named {name!r}.")
        if not callable(register):
            raise ExtensionError(f"Extension {name!r} has no register(studio) function.")
        try:
            register(Studio(name, registry))
        except ExtensionError:
            raise
        except Exception as error:
            raise ExtensionError(f"Extension {name!r} failed to register: {error}") from error
        registry.names.append(name)
        logger.info("Loaded Studio extension %s", name)
    return registry


_lock = threading.Lock()
_current: Registry | None = None


def registry() -> Registry:
    """The process-wide registry, loaded on first use (API, worker and migrations share it)."""
    global _current
    with _lock:
        if _current is None:
            _current = load()
        return _current


def use(new: Registry | None) -> None:
    """Replace the process-wide registry (for tests)."""
    global _current
    with _lock:
        _current = new


def emit(event: str, **arguments: Any) -> None:
    """Announce ``event`` to every handler. See ``EVENTS`` for which handlers may stop the action."""
    if event not in EVENTS:
        raise ValueError(f"Unknown event {event!r}")
    blocking = ".before_" in event
    for handler in registry().handlers.get(event, []):
        if blocking:
            handler(**arguments)
            continue
        try:
            handler(**arguments)
        except Exception:
            logger.exception("Extension handler for %s failed", event)


def include_routers(app: Any, require_authenticated: Any) -> None:
    """Mount every extension router under /api."""
    from fastapi import Depends

    for item in registry().routers:
        dependencies = [Depends(require_authenticated)] if item.authenticated else []
        app.include_router(item.router, prefix="/api", dependencies=dependencies)
