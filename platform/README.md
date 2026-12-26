# Syda Studio

Syda Studio is the web app in the `platform/` folder of the [Syda](https://github.com/syda-ai/syda) repository.

You use it to define data schemas, set causal rules, preview generated synthetic datasets, and run generation with referential integrity.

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
    ├── frontend/         # React Router 8 + Tailwind CSS studio interface
    │   ├── app/          # Routes, UI components, state management
    │   └── public/       # Client static assets
    ├── examples/         # Example extension
    ├── scripts/
    │   ├── setup.sh              # Development environment installer
    │   └── install-extension.sh  # Installs an extension (see EXTENSIONS.md)
    ├── docker-compose.yml # Self-hosting stack
    └── package.json      # Monorepo orchestrator (npm run dev)
```

---

## Tech Stack

- **Frontend Studio**: [React 19](https://react.dev/), [React Router 8](https://reactrouter.com/), [shadcn/ui](https://ui.shadcn.com/) with Base UI, [Tailwind CSS v4](https://tailwindcss.com/), [Vite](https://vitejs.dev/), and [Hugeicons](https://hugeicons.com/)
- **Backend API**: [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Pydantic AI](https://ai.pydantic.dev/), SQLAlchemy and Alembic
- **Core Engine**: [Syda](https://github.com/syda-ai/syda) (linked directly in editable mode from the parent repository)

## Workflow

1. Describe a dataset in the chat and get a structured scenario. Scenarios the
   chat drafts are saved for you. You can attach a sample document (PDF, image,
   Word or HTML) to a chat message and ask for it to be used as a document
   template.
2. Review and edit the scenario in the editor's tabs: Overview, Schema,
   Workflow, Rules and Evaluations. In Schema, a field can use a ready-made
   value (**Use ready-made …**) instead of AI-written values. In Workflow,
   **Make it a shared table** makes a table once for the whole dataset, so
   every instance picks from the same rows. In the editor, **Save changes**
   stores your edits; running or returning to the chat saves first.
3. Optionally open **Advanced generation** in Overview: the method
   (**Automatic**, **AI writes every row** or **AI writes code**), **Use code
   above (rows)**, **Rows per AI request**, and, under **Model settings**,
   **Temperature**, **Top-p** and **Max output tokens**.
4. Check the estimated cost. The scenario is checked as you edit it, and
   again before a run starts.
5. Generate and follow the progress the backend reports. A run can be
   cancelled from its page (**Cancel run**).
6. Preview each table and download CSV or JSON output.
7. Review the evaluation results, including the document checks for scenarios
   with documents, and download the evaluation report as JSON or HTML.
8. Optionally render a styled PDF or HTML document per row, such as an invoice per order (see [Linked documents](#linked-documents)).

Each scenario's runs are on its **Runs** tab. **All runs** lists every run in
your account.

---

## Quick Start

### Prerequisites
- **Node.js**: >= 22.22 (React Router 8 needs it)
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

Without `DATABASE_URL`, the backend uses a local SQLite file,
`platform/backend/syda_platform.db`. `npm run dev` doesn't start the
generation worker; to run datasets, start it too (see
[Queued dataset generation](#queued-dataset-generation)).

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
server. It runs five containers: four built from this repository and the
official `postgres:16-alpine` image.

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

Open `http://localhost:3000`, create an account, and connect an AI provider
under **Connections → AI models**. Keys are stored encrypted per user. The model
menu in the chat box picks which connected provider and model chats and runs
use; the choice is saved to the account.

#### AI gateways, custom models and Azure

**Connections → AI models → Connect → Advanced options** covers models that
aren't reached directly with a provider key:

- **Custom base URL** — a company AI gateway or proxy (LiteLLM, Portkey, Kong,
  your own) that accepts the same requests as OpenAI, Anthropic or Gemini.
  Connect that provider and enter the gateway's URL: for OpenAI it includes
  `/v1` (`https://gateway.example.com/v1`); for Anthropic and Gemini it is the
  root the API paths are added to (`https://gateway.example.com`).
- **Custom headers** — up to 10, for gateway sign-in or routing (for example
  `x-portkey-api-key` or a team header). Values are encrypted like keys and
  only their names are shown again. With headers, the API key is optional.
- **Azure OpenAI** — the resource endpoint, API version and deployment name.
- **Timeout, retries, temperature, top P** — sent with every request.
- **Model name** — choose from the list, or **Other model name…** for a
  fine-tuned model, a gateway alias or an Azure deployment. A name that isn't
  in the provider's list (or a service without a list) is checked with one
  short test request before it is saved.

**Edit** on a connected provider opens the same form, with the key, these
options and the model. Leaving the key empty keeps the saved one, and saved
headers stay unless you press **Replace headers**. **Save changes** checks the
connection and stores everything together. A scenario's own **Temperature**
and **Top-p** (under **Advanced generation**) override the connection's values
for its runs. Gateway URLs go through the same address
checks as database connections (see `SYDA_ALLOW_PRIVATE_NETWORKS`), and model
clients don't follow redirects.

#### Models and databases on the same machine

Inside the containers, `localhost` is the Syda server itself, not your
computer. To reach a model server or database running on the machine that
hosts Studio, use `host.docker.internal` instead (the Compose file maps it on
Linux too). For example, a local Ollama: **Connections → AI models → Other
compatible API → Connect**, any API key of 3 or more characters (Ollama ignores it), and base URL
`http://host.docker.internal:11434/v1`; then pick the model. This needs
`SYDA_ALLOW_PRIVATE_NETWORKS=true` (the default). On Linux the service must also
listen on more than `127.0.0.1` (for Ollama, `OLLAMA_HOST=0.0.0.0`, with the port
firewalled from other machines). Small local models
are much slower than hosted ones: a chat reply can take several minutes.

### Configuration

`platform/.env` is read by Docker Compose:

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `POSTGRES_PASSWORD` | — | **Required.** |
| `SYDA_BIND` | `127.0.0.1` | Host interface Studio listens on. |
| `SYDA_PORT` | `3000` | Host port for Studio. |
| `SYDA_PUBLIC_URL` | `http://localhost:3000` in `.env.example` | URL people open Studio at. It is the browser origin the API accepts (`http://localhost:3000` when unset) and is named and linked in sign-in emails. |
| `COOKIE_SECURE` | `false` | Set `true` when serving over HTTPS. |
| `AUTH_SECRET_KEY`, `PROVIDER_ENCRYPTION_KEY` | auto-generated | Stored in the `settings_data` volume when unset. |

Generation tuning (`GENERATION_*`, such as `GENERATION_MAX_TOKENS`) goes in
`platform/backend/.env`, which the backend and worker read; see
`platform/backend/.env.example`. There are no server-wide AI model keys: each
person connects their own under **Connections → AI models**.

### Accounts, network access and limits

Each account is its own workspace: scenarios, chats, runs, downloads,
connection profiles and provider keys are only visible to the account that
created them. These settings go in `platform/.env`:

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `SYDA_REGISTRATION_MODE` | `open` | `open`: anyone who can reach Studio can sign up. `invite`: sign-up needs an invite code (see below). `closed`: no new accounts. Any other value is treated as `closed`. |
| `SYDA_SIGN_IN_METHODS` | `password` | How people sign in, comma-separated. `password`: email and password. `email_code`: a one-time code sent by email (see below). With `email_code` listed, new accounts are only created through a code; `password` alongside it only lets existing accounts keep using their password. |
| `SYDA_SIGN_IN_CODES_PER_HOUR` | `200` | Sign-in code emails the whole server may send in an hour. |
| `SYDA_ALLOW_PRIVATE_NETWORKS` | `true` | Whether database connections and model endpoints (gateway URLs, Azure and OpenAI-compatible endpoints) that users enter may reach loopback and private addresses (RFC 1918, IPv6 ULA, `100.64.0.0/10`). Keep `true` to reach databases and models on your own network; set `false` when people you don't fully trust share the server. Link-local, cloud metadata, multicast and reserved addresses are always refused, whatever this is set to. |
| `SYDA_MAX_ACTIVE_JOBS_PER_USER` | `2` | Queued or running generation jobs per account. |
| `SYDA_MAX_JOBS_PER_DAY` | `100` | Generation jobs per account in any 24 hours. |
| `SYDA_MAX_ROWS_PER_JOB` | `1000000` | Rows one run may plan across all its tables. |
| `SYDA_CHAT_REQUESTS_PER_MINUTE` | `30` | Scenario chat requests per account per minute (counted per API process). |

Set a limit to `0` to turn it off. A request over a limit gets HTTP 429 and
Studio shows the reason. A host refused by the address check gets HTTP 400:
"This address isn't allowed on this server." Hosts are checked when saved and
again on every use; database connections go to the exact address that was
checked.

**Sign in with an email code.** With `SYDA_SIGN_IN_METHODS=email_code`, the
sign-in page asks only for an email address and sends a 6-digit code to it.
The code works once, for 10 minutes, with 5 tries; only the newest code for an
address works, an address gets at most one code every 30 seconds and 5 an hour,
and the page answers the same way whether or not the address has an account.
There is no separate sign-up: the first code for a new address asks for a name
(and an invite code in invite mode) and creates the account. Existing password
accounts sign in with a code sent to the same address. If `SYDA_PUBLIC_URL` is
set, the email also carries a sign-in link that fills the code in for the
person (it still asks for one click). Codes go out over SMTP:

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `SYDA_EMAIL_FROM` | — | Sender, e.g. `Syda Studio <no-reply@example.com>`. Use an address your mail provider lets you send from, with SPF/DKIM set up for its domain. |
| `SYDA_SMTP_HOST` | — | Your provider's SMTP server. |
| `SYDA_SMTP_PORT` | `587` (`465` for `tls`, `25` for `none`) | |
| `SYDA_SMTP_SECURITY` | `starttls` | `starttls`, `tls` (implicit TLS) or `none`. |
| `SYDA_SMTP_USERNAME`, `SYDA_SMTP_PASSWORD` | — | SMTP credentials, if your server needs them. |
| `SYDA_PUBLIC_URL` | — | Named in the email, so people can tell where the code is for. |

Until `SYDA_SMTP_HOST` and `SYDA_EMAIL_FROM` are set, the page says email
isn't set up and no codes are sent. For local development only,
`SYDA_EMAIL_BACKEND=console` writes the emails to the backend log instead.

**Invite codes.** With `SYDA_REGISTRATION_MODE=invite`, the sign-up page asks
for a code. Manage codes from the backend container:

```bash
docker compose exec backend python -m app.admin invites create --uses 5 --expires-days 14 --note "pilot team"
docker compose exec backend python -m app.admin invites list
docker compose exec backend python -m app.admin invites revoke 3
```

`create` prints the code once; only its SHA-256 hash is stored, so `list` never
shows it. `--uses` defaults to 1 and codes never expire unless you pass
`--expires-days`. Share a code directly or as a link:
`https://your-host/register?invite=CODE`.

### Isolating model-written code

For large tables the model writes small Python functions that fill columns
(code-gen mode). Users control the prompt and can bring their own model
endpoint, so that code is untrusted. Studio always runs it in a sandbox, never
in the worker process. With Docker Compose it goes to the `codegen-runner`
service over a Unix socket. That container has no network, no database URL or
keys, a read-only filesystem, dropped capabilities and process and memory
limits. Every request runs in a fresh child process. (Without
`SYDA_CODEGEN_RUNNER_URL`, as in local development, the worker starts a
sandboxed child process itself.)

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `SYDA_CODEGEN_POLICY` | `strict` | `strict`: generated code must pass a static check (function definitions and allowlisted imports only), and the child process denies file, network, import and subprocess operations. `isolated`: any code and any installed package. Use `isolated` only when the runner sits in a stronger boundary, e.g. a gVisor or Kata runtime, a microVM, or a serverless function with no network. |
| `SYDA_CODEGEN_ALLOWED_IMPORTS` | — | Extra modules strict mode allows (comma-separated), if installed in the image. `faker` and `numpy` are allowed when installed. |
| `SYDA_CODEGEN_RUNNER_URL` | the bundled runner's socket | Point the worker at a different runner: `unix:///path.sock` or `http(s)://host:port`. Any service implementing `POST /v1/run` from `syda/codegen_runner_server.py` works. |
| `SYDA_CODEGEN_RUNNER_TOKEN` | — | Bearer token for an HTTP runner (set it on both sides). |

Docker Compose passes `SYDA_CODEGEN_POLICY`, `SYDA_CODEGEN_ALLOWED_IMPORTS` and
`SYDA_CODEGEN_RUNNER_URL` from `platform/.env`. Put the other runner settings
for the worker (such as `SYDA_CODEGEN_RUNNER_TOKEN`) in `platform/backend/.env`.

Stronger isolation options, from least to most effort:
- **gVisor:** install it and add `runtime: runsc` to `codegen-runner` in a Compose override file.
- **Kubernetes:** run the runner as its own Deployment with a gVisor or Kata `RuntimeClass`, a NetworkPolicy that denies all egress, and resource limits. Expose it to the worker only, over HTTP with `SYDA_CODEGEN_RUNNER_TOKEN`.
- **Serverless:** wrap `syda/_codegen_runner.py` in a function on a platform that runs each instance in a microVM, with no network access. The worker sends rows in chunks (`SYDA_CODEGEN_RUNNER_CHUNK_ROWS`, `SYDA_CODEGEN_RUNNER_MAX_REQUEST_BYTES`) and splits a chunk the runner answers with HTTP 413, so payload limits are handled.

### Exposing Studio beyond localhost

By default Studio only accepts connections from the host it runs on. Before
making it reachable from other machines:

- Put it behind a reverse proxy that terminates TLS (Caddy, nginx, Traefik), set
  `COOKIE_SECURE=true` and `SYDA_PUBLIC_URL=https://your-host`.
- Restrict who can reach it (VPN, firewall, or proxy authentication), or set
  `SYDA_REGISTRATION_MODE=invite` so only people you invite can register.
- The **Connections** feature and custom model endpoints open connections
  from the server to hosts that users enter. Set
  `SYDA_ALLOW_PRIVATE_NETWORKS=false` unless you trust every account with
  access to the server's network.

### Data and backups

State lives in three named volumes: `postgres_data` (database), `job_data`
(generated datasets, reports and uploaded document templates), and
`settings_data` (auto-generated session and encryption keys). Back up all three
together. Losing `settings_data` signs everyone out and makes saved provider
keys, headers and database passwords unreadable, unless you set
`AUTH_SECRET_KEY` and `PROVIDER_ENCRYPTION_KEY` yourself.

### Upgrade and stop

```bash
git pull
docker compose up -d --build   # upgrade
docker compose down            # stop (data volumes are kept)
```

The backend applies database migrations (Alembic, in
`platform/backend/app/migrations`) when it starts. A database from a version
without migrations is brought up to date and stamped automatically on the
first start; back up `postgres_data` before upgrading.

To change the schema during development, edit the models, then draft a
revision from `platform/backend` and review it before committing:

```bash
uv run alembic revision --autogenerate -m "describe the change"
```

## Extensions

Extensions add API routes, tables, pages, sidebar links and event handlers
without changing Studio's code; Studio runs the same without them. See
[EXTENSIONS.md](EXTENSIONS.md) and the example in
[`examples/extensions/hello`](examples/extensions/hello).

## Queued dataset generation

Dataset generation runs in a background worker process. The database is the
queue: there is no Redis, Celery or separate dispatcher. FastAPI creates a
`JobRecord` in `queued` state. On PostgreSQL the worker claims jobs atomically
with `FOR UPDATE SKIP LOCKED`; on the local SQLite database it uses atomic
conditional updates.

`docker compose up --build` starts the API, frontend, PostgreSQL, and background worker
(see [Self-hosting with Docker](#self-hosting-with-docker)). The worker uses the same backend
image and job/settings volumes as the API.

For development, after `npm run setup` (or `uv sync --project platform/backend`), start the worker in a separate terminal:

```bash
cd platform/backend
uv run python -m app.worker
```

All processes must share `DATABASE_URL`, `JOB_DATA_DIR`, and `PROVIDER_ENCRYPTION_KEY`
(or the existing `data/settings` directory).

The provider, model, endpoint and connection options are captured at submission. API keys
and custom headers are loaded by the worker from the owner's encrypted settings at execution time. Key rotation
before execution takes effect; deleting a required credential fails the job rather than
switching providers. Provider failures surface as retrying or failed jobs.

Generation attempts have an atomic claim, a heartbeat, and an isolated per-attempt output
directory. Only the owning attempt can update status or publish downloads.
A worker whose heartbeat expires is automatically recovered and retried from the beginning,
up to `GENERATION_MAX_ATTEMPTS` (default 3). Exponential backoff is applied on retryable errors.

A run can be cancelled while it is queued or running (**Cancel run** on its page).

Tests, from the repository root:

```bash
uv sync --project platform/backend --extra test
uv run --project platform/backend pytest platform/backend/tests tests/test_scenarios.py
```

CI runs the backend and core test suites, on SQLite and on PostgreSQL. They
cover atomic worker claiming, exponential backoff, crash recovery and attempt
fencing. The frontend has node tests too: see the `test:*` scripts in
`platform/frontend/package.json` (for example `npm run test:generation`).

## Long-running scenario chats

`POST /api/agent/chat` sends an SSE comment immediately and every 15 seconds while
the model prepares a draft. These keep-alive comments pass through the frontend
proxy without becoming assistant messages. This keeps proxies that close idle
connections from cutting off the reply while the model works; see the
[SSE comment format](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events#event_stream_format).

Navigation or a disconnected stream does not cancel compilation. Its result is
saved to the conversation and can be recovered by reopening the chat. This work
runs in the API process, so it does not survive an API process restart. Dataset
generation uses the separate durable queue described above.

Proxy failures display a short recovery message instead of the intermediary's
HTML error page.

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

## Linked documents

A document table turns each row of another table into a PDF or HTML document:
an invoice per order, a letter per application, a clinical note per visit. In
the scenario editor's Schema tab, **Add document** walks through it. On
**Built-in layouts**:

1. Pick a type: Invoice, Receipt, Account statement, Letter, Clinical note,
   Contract summary, or **Custom HTML**.
2. Pick the table it attaches to; one document is generated per row.
3. Tick the fields to show from that table and the tables it links to. Fields
   that fit the type (a customer's name, the order total, dates) start ticked.
4. Name it and choose PDF or HTML, then check the preview with sample values.

**Upload your template** instead takes your own sample (PDF, JPEG or PNG photo
or scan, Word `.docx` or HTML, up to 8 MB). Your AI model rebuilds its layout as
a template; a fillable PDF form is filled as it is. In the chat, you can attach
the same kinds of file to a message and ask for it to be used for a table.

The editor saves an ordinary document table: `"__template__": true`, the
template in `"__template_source__"`, a foreign key to the attached table, each
shown field bound in `"__foreign_keys__"` to its `Table.field` source, and the
type's own generated fields (invoice number, issue and due dates, notes...).
Copied values are looked up through those links after generation, so each
document shows its own row's values. **Advanced: edit HTML** edits the template
directly. In chat, asking for "a PDF invoice for each order" builds the same
table. Built-in layouts are A4 and self-contained.

Templates run in syda's sandboxed Jinja and cannot load external files or
URLs. A placeholder without a matching field is refused when the run starts,
and a document that fails to render fails the run with the reason. Results
show the documents one at a time; the dataset zip includes all of them. HTML
documents are served with a `Content-Security-Policy: sandbox` header and shown
in a sandboxed frame. PDFs are shown in an unsandboxed frame, because browsers'
PDF viewers do not run in sandboxed frames.

Runs with documents get two extra checks in the evaluation: **Documents
complete** (no empty documents, unfilled placeholders, or `None`/`nan` printed
for a missing value) and **Documents show their data** (each document shows the
values of its own row). On the Evaluations tab, **Rules the AI reads in
documents** adds rules that the AI model checks by reading a sample of
documents after a run (**Documents read by AI**).
This costs one model call per document read and only happens when generating
with a model.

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
and `not_null: true`.
