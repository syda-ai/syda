# Studio extensions

An extension adds features to Syda Studio without changing Studio's code. It can
add API routes, database tables, pages, sidebar links and components in a few
named places, and it can react to events such as a new account or a finished
run. Studio runs the same without any extension installed.

A working example lives in [`examples/extensions/hello`](examples/extensions/hello):
a page that greets you and counts your finished runs.

## Install one

```bash
platform/scripts/install-extension.sh path/to/my_extension   # name = folder name
cd platform && docker compose up -d --build
```

The script copies the extension's `backend/` folder to
`platform/backend/extensions/<name>/` and its `frontend/` folder to
`platform/frontend/app/extensions/<name>/`. Git ignores both, so a checkout
stays clean. To remove an extension, delete those two folders and rebuild.

For local development, run the script, then restart the backend and the
frontend dev server.

## Layout

```
my_extension/
├── backend/                  # a Python package
│   ├── __init__.py           # defines register(studio)
│   ├── requirements.txt      # optional: extra packages, installed in the image
│   └── migrations/           # optional: Alembic revisions for its own tables
└── frontend/
    ├── extension.tsx         # sidebar links and slot components
    ├── routes.ts             # optional: extra pages
    └── my-page.tsx
```

The name must be lowercase letters, digits or `_` (up to 40 characters).

## Backend

Studio imports each package in `platform/backend/extensions/` on startup and
calls its `register(studio)`. Installed Python distributions can also register
through the `syda_studio.extensions` entry point group.

```python
from pathlib import Path
from fastapi import APIRouter

router = APIRouter(prefix="/my-extension")

@router.get("")
def summary():
    return {"ok": True}

def register(studio):
    studio.add_router(router)                      # served at /api/my-extension, signed-in users only
    studio.add_feature("my-extension")             # listed at GET /api/features
    studio.add_migrations(Path(__file__).parent / "migrations")
    studio.on("job.finished", lambda job_id, user_id, status: ...)
```

| Call | What it does |
| :--- | :--- |
| `add_router(router, authenticated=True)` | Serves a FastAPI router under `/api`. Pass `authenticated=False` only for routes that must work signed out. |
| `add_feature(name)` | Lists a feature at `GET /api/features` (signed-in users), so pages can show or hide things. |
| `add_migrations(folder)` | Runs the Alembic revisions in `folder` after Studio's own, on every start. They use their own version table, `alembic_version_<name>`, so removing the extension leaves Studio's schema alone. Start with `down_revision = None`. |
| `on(event, handler)` | Calls `handler(**arguments)` when Studio announces `event`. |

Events:

| Event | Arguments | Notes |
| :--- | :--- | :--- |
| `user.registered` | `user` | After a new account is created. |
| `job.before_create` | `db`, `user`, `scenario`, `total_rows` | Before a run is queued, inside its transaction. Raise an `HTTPException` to refuse the run; the message is shown to the person. `total_rows` is `None` when no row limit is set. |
| `job.finished` | `job_id`, `user_id`, `status` | When a run ends as `complete` or `failed` (not when it is queued for a retry). Runs in the worker. |

Errors in `job.before_create` handlers stop the run; errors in other handlers
are logged and never break the action that triggered them.

Extension code can use Studio's modules, for example `app.database`,
`app.models.user.User` and `app.api.auth.require_authenticated`. Import them
inside your package; don't import `app.main`.

If an extension fails to import or register, Studio stops with a message naming
it, rather than running without it.

## Frontend

Studio builds every `app/extensions/<name>/extension.tsx` into the app.

```tsx
import { Sparkles } from "lucide-react";
import type { StudioExtension } from "~/lib/extensions";

const extension: StudioExtension = {
  name: "my_extension",
  nav: [{ to: "/my-page", label: "My page", icon: Sparkles }],
  slots: {
    "run.actions": ({ jobId, status }) => status === "complete" ? <MyButton jobId={jobId} /> : null,
  },
};
export default extension;
```

`routes.ts` adds pages. Paths are relative to the site root; files are relative
to the extension folder. Pages render inside the signed-in Studio layout unless
`studio: false`.

```ts
import type { ExtensionRoute } from "~/routes";
export default [{ path: "my-page", file: "my-page.tsx" }] satisfies ExtensionRoute[];
```

Slots, the places where extensions can add components:

| Slot | Where | Props |
| :--- | :--- | :--- |
| `connections.end` | End of the Connections page | none |
| `run.actions` | Next to a run's Download button | `jobId`, `status`, `filesAvailable` |
| `checks.add` | Under a scenario's "Add a check" buttons | `scenario`, `addChecks(checks)`: adds each `{ check, meaning }` to the scenario |

Sidebar links from `nav` appear under Connections.

Frontend extensions can import Studio's components (`~/components/...`) and any
package Studio already depends on. They can't add npm packages.

## Tests

`platform/backend/tests/test_extensions.py` loads the example extension and checks
its route, table, events and feature flag, and that Studio refuses to start with
a broken extension.
