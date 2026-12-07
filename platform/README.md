# Syda Platform

An end-to-end web platform and interactive studio built directly into the [Syda](https://github.com/syda-ai/syda) monorepo.

Syda Platform provides an interactive visual studio to define data schemas, configure causal constraints, preview generated synthetic datasets, and run generation workloads with referential integrity.

---

## Monorepo Architecture

```text
syda/
├── syda/                 # Core Python library (SDK & CLI)
├── tests/                # Core library pytest suite
├── docs/                 # Documentation
├── pyproject.toml        # Core package configuration
└── platform/             # Web Platform & Interactive Studio
    ├── backend/          # FastAPI REST & streaming API service
    │   ├── app/          # API routes, scenario agent, generation models
    │   └── pyproject.toml # Configured with syda = { path = "../..", editable = true }
    ├── frontend/         # React Router 7 + Tailwind CSS studio interface
    │   ├── app/          # Routes, UI components, state management
    │   └── public/       # Client static assets
    ├── scripts/
    │   └── setup.sh      # Automated environment installer
    └── package.json      # Monorepo orchestrator (npm run dev)
```

---

## Tech Stack

- **Frontend Studio**: [React 19](https://react.dev/), [React Router 7](https://reactrouter.com/), [shadcn/ui](https://ui.shadcn.com/) with Base UI, [Tailwind CSS v4](https://tailwindcss.com/), [Vite](https://vitejs.dev/), and [Hugeicons](https://hugeicons.com/)
- **Backend API**: [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Pydantic AI](https://ai.pydantic.dev/)
- **Core Engine**: [Syda](https://github.com/syda-ai/syda) (linked directly in editable mode from the parent repository)

## MVP Workflow

1. Describe a dataset in natural language and receive a structured scenario.
2. Review and edit its tables, fields, workflow steps, and causal rules.
3. Inspect the generation cost estimate and run preflight validation.
4. Generate while following backend-reported progress.
5. Preview each table and download CSV or JSON output.
6. Review measured quality gates and export the evaluation report as JSON or HTML.

---

## Quick Start

### Prerequisites
- **Node.js**: >= 20
- **Python**: >= 3.11 (or [uv](https://docs.astral.sh/uv/))

### 1. Setup

From the root of the repository:
```bash
cd platform
npm run setup
```

This will automatically:
1. Sync backend Python dependencies with `uv` (or `pip`) and link the parent `syda` core in editable mode (`-e ../..`).
2. Install frontend and platform npm packages.

### 2. Run Development Server

```bash
cd platform
npm run dev
```

This starts both services concurrently with unified logs:
- **Frontend Studio**: `http://localhost:5173`
- **Backend API**: `http://localhost:8000` (proxied from frontend via `/api` and `/health`)

---

## Available Commands

From inside `platform/`:

| Command | Description |
| :--- | :--- |
| `npm run setup` | Configures Python environment, links core syda, installs npm packages |
| `npm run dev` | Starts frontend & backend concurrently with live reload |
| `npm run dev:backend` | Starts FastAPI backend server only (`uvicorn`) |
| `npm run dev:frontend` | Starts React Router Vite server only |
| `npm run typecheck` | Validates TypeScript types and React Router routing |
| `npm run build` | Builds frontend production bundles |

---

## Self-hosting with Docker

Docker Compose is the supported way to run Syda Studio on your own machine or
server. It runs five containers built from this repository:

| Service | Purpose | Exposed to host |
| :--- | :--- | :--- |
| `frontend` | Studio UI; proxies `/api/*` to the backend | `127.0.0.1:3000` (configurable) |
| `backend` | FastAPI API | no (internal network only) |
| `worker` | Background dataset generation | no |
| `codegen-runner` | Runs model-written code-gen functions; no network, no secrets, read-only | no |
| `postgres` | PostgreSQL 16: accounts, scenarios, job queue | no |

### Start

```bash
cd platform
cp .env.example .env
# Set POSTGRES_PASSWORD in .env, e.g. the output of: openssl rand -base64 32
docker compose up -d --build
```

Open `http://localhost:3000`, create an account, and add an LLM provider key
under **Settings**. Keys are stored encrypted per user.

### Configuration

`platform/.env` is read by Docker Compose:

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `POSTGRES_PASSWORD` | — | **Required.** |
| `SYDA_BIND` | `127.0.0.1` | Host interface Studio listens on. |
| `SYDA_PORT` | `3000` | Host port for Studio. |
| `SYDA_PUBLIC_URL` | `http://localhost:3000` | URL users open Studio at. |
| `COOKIE_SECURE` | `false` | Set `true` when serving over HTTPS. |
| `AUTH_SECRET_KEY`, `PROVIDER_ENCRYPTION_KEY` | auto-generated | Stored in the `settings_data` volume when unset. |

Server-wide provider keys and generation tuning (`GENERATION_*`) can be placed
in `platform/backend/.env`; see `platform/backend/.env.example`.

### Isolating model-written code

For large tables the model writes small Python functions that fill columns
(code-gen mode). Users control the prompt and can bring their own model
endpoint, so that code is untrusted. Studio never runs it in the worker: it
goes to the `codegen-runner` service over a Unix socket. That container has no
network, no database URL or keys, a read-only filesystem, dropped capabilities
and process and memory limits. Every request runs in a fresh child process.

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `SYDA_CODEGEN_POLICY` | `strict` | `strict`: generated code must pass a static check (function definitions and allowlisted imports only), and the child process denies file, network, import and subprocess operations. `isolated`: any code and any installed package. Use `isolated` only when the runner sits in a stronger boundary, e.g. a gVisor or Kata runtime, a microVM, or a serverless function with no network. |
| `SYDA_CODEGEN_ALLOWED_IMPORTS` | — | Extra modules strict mode allows (comma-separated), if installed in the image. `faker` and `numpy` are allowed when installed. |
| `SYDA_CODEGEN_RUNNER_URL` | the bundled runner's socket | Point the worker at a different runner: `unix:///path.sock` or `http(s)://host:port`. Any service implementing `POST /v1/run` from `syda/codegen_runner_server.py` works. |
| `SYDA_CODEGEN_RUNNER_TOKEN` | — | Bearer token for an HTTP runner (set it on both sides). |

Stronger isolation options, from least to most effort:
- **gVisor:** install it and add `runtime: runsc` to `codegen-runner` in a Compose override file.
- **Kubernetes:** run the runner as its own Deployment with a gVisor or Kata `RuntimeClass`, a NetworkPolicy that denies all egress, and resource limits. Expose it to the worker only, over HTTP with `SYDA_CODEGEN_RUNNER_TOKEN`.
- **Serverless:** wrap `syda/_codegen_runner.py` in a function on a platform that runs each instance in a microVM, with no network access. The worker sends rows in chunks (`SYDA_CODEGEN_RUNNER_CHUNK_ROWS`, `SYDA_CODEGEN_RUNNER_MAX_REQUEST_BYTES`) and splits a chunk the runner answers with HTTP 413, so payload limits are handled.

### Exposing Studio beyond localhost

By default Studio only accepts connections from the host it runs on. Before
making it reachable from other machines:

- Put it behind a reverse proxy that terminates TLS (Caddy, nginx, Traefik), set
  `COOKIE_SECURE=true` and `SYDA_PUBLIC_URL=https://your-host`.
- Restrict who can reach it (VPN, firewall, or proxy authentication). Any
  visitor can register an account.
- The **Connections** feature opens database connections from the server to
  hosts that users enter. Only expose Studio to people you trust with that
  network access.

### Data and backups

State lives in three named volumes: `postgres_data` (database), `job_data`
(generated datasets and reports), and `settings_data` (auto-generated session
and encryption keys). Back up all three together. Losing `settings_data`
signs everyone out and makes saved provider keys unreadable, unless you set
`AUTH_SECRET_KEY` and `PROVIDER_ENCRYPTION_KEY` yourself.

### Upgrade and stop

```bash
git pull
docker compose up -d --build   # upgrade
docker compose down            # stop (data volumes are kept)
```

## Queued dataset generation

Dataset generation runs in a background worker process backed directly by PostgreSQL.
FastAPI creates a `JobRecord` in `queued` state in the database. The worker claims jobs
atomically using `FOR UPDATE SKIP LOCKED`, eliminating the need for Redis, Celery, or an
external dispatcher service. PostgreSQL is the authoritative and exclusive job and queue store.

`docker compose up --build` starts the API, frontend, PostgreSQL, and background worker
(see [Self-hosting with Docker](#self-hosting-with-docker)). The worker uses the same backend
image and job/settings volumes as the API.

For development, after `uv sync --project platform/backend`, start the worker in a separate terminal:

```bash
uv run python -m app.worker
```

All processes must share `DATABASE_URL`, `JOB_DATA_DIR`, and `PROVIDER_ENCRYPTION_KEY`
(or the existing `data/settings` directory).

The provider, model, and compatible endpoint are captured at submission. API keys are
loaded by the worker from the owner's encrypted settings at execution time. Key rotation
before execution takes effect; deleting a required credential fails the job rather than
switching providers. Provider failures surface as retrying or failed jobs.

Generation attempts have an atomic claim, a heartbeat, and an isolated per-attempt output
directory. Only the owning attempt can update status or publish downloads.
A worker whose heartbeat expires is automatically recovered and retried from the beginning,
up to `GENERATION_MAX_ATTEMPTS` (default 3). Exponential backoff is applied on retryable errors.

Validation:

```bash
uv run --project platform/backend pytest platform/backend/tests tests/test_scenarios.py
```

CI runs the full backend and scenario test suite including atomic worker claiming,
exponential backoff, crash recovery, and attempt fencing. Before production rollout also stop a
worker during generation, restart the API independently, and verify recovery and
downloads from the API container. Cleanup of old attempt directories, cancellation,
priorities, and resuming partial generation are outside this change.

## Long-running scenario chats

`POST /api/agent/chat` sends an SSE comment immediately and every 15 seconds while
the model prepares a draft. These keep-alive comments pass through the frontend
proxy without becoming assistant messages. This avoids an idle connection while
waiting for model/tool calls; see [Cloudflare's 524 guidance](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-5xx-errors/error-524/)
and the [SSE comment format](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events#event_stream_format).

Navigation or a disconnected stream does not cancel compilation. Its result is
saved to the conversation and can be recovered by reopening the chat. This work
runs in the API process, so it does not survive an API process restart. Dataset
generation uses the separate durable queue described above.

Proxy failures display a short recovery message instead of the intermediary's
HTML error page. Starting a new chat clears the previous chat's pending UI state.
When creating a custom scenario, a supplied `schemas` map replaces the starter's
tables; omitting it preserves the starter. Updating an existing scenario continues
to merge the supplied table definitions into that scenario.
The agent tools advertise schema maps as JSON-encoded strings so nested constraints
have a clear provider input type. They are validated back into native dictionaries;
saved scenario/API configuration remains an ordinary JSON object.

Chat regression checks:

```bash
uv run --project platform/backend pytest platform/backend/tests/test_chat_stream.py platform/backend/tests/test_scenario_agent_mocked.py
cd platform/frontend
npm run test:chat
```

## Direct database export integrity

`POST /api/connections/export` exports completed jobs using their declared table
names. Internal `scenario_instance_id` and `scenario_path` CSV columns are omitted
unless explicitly declared in the scenario schema. Destination columns are checked
before any writes; unsupported columns produce a validation error.

All table inserts use one connection and transaction, with parents inserted before
children. `replace` deletes rows in reverse dependency order and preserves table
constraints; `fail` rejects existing destination tables. Existing rows are restored
if an insert fails. Newly created tables may remain empty after a failed export on
databases with implicit DDL commits (including MySQL and Oracle); table creation is
completed before row changes begin. Transactional target tables are required for
rollback guarantees. Self-referencing required fields honor both `nullable: false`
and the legacy `not_null: true` constraint.
