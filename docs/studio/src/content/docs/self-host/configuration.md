---
title: Configuration
description: Every Syda Studio server setting, with its default. Where each one goes, and what it changes.
---

Studio is configured with environment variables. This page lists every one, grouped by what it changes.

## Where settings go

With Docker Compose there are two files, both in the `platform/` folder:

- **`platform/.env`** is read by Docker Compose. It holds the settings in the first sections below. Compose passes only these named settings into the containers.
- **`platform/backend/.env`** (optional) is loaded into the `backend` and `worker` containers as is. Use it for the settings under [Generation tuning](#generation-tuning) and [Other settings](#other-settings). Start from `platform/backend/.env.example`.

For the settings Compose passes from `platform/.env`, Compose's value wins over one in `platform/backend/.env`, even when you leave the setting out of `platform/.env`: Compose then passes its own default, so a value for it in `platform/backend/.env` has no effect. After changing either file, run `docker compose up -d` to apply it.

Neither file is copied into the images, and neither should go into version control.

## Server and database

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `POSTGRES_PASSWORD` | none | **Required.** Password of the bundled PostgreSQL database. |
| `POSTGRES_DB` | `syda` | Database name. |
| `POSTGRES_USER` | `syda` | Database user. |
| `SYDA_BIND` | `127.0.0.1` | Host address Studio listens on. The default only accepts connections from the same machine. Use `0.0.0.0` only behind a firewall or a TLS reverse proxy. |
| `SYDA_PORT` | `3000` | Host port for Studio. |
| `SYDA_PUBLIC_URL` | `http://localhost:3000` in `.env.example` | The address people open, with scheme and port and no trailing slash. Used for allowed browser origins and in sign-in emails. |
| `COOKIE_SECURE` | `false` | Set `true` when Studio is served over HTTPS, so the session cookie is only sent over HTTPS. |

## Secrets

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `AUTH_SECRET_KEY` | generated on first start | Signs session cookies and sign-in codes. Make one with `openssl rand -hex 32`. |
| `PROVIDER_ENCRYPTION_KEY` | generated on first start | Encrypts saved AI keys, custom headers and database passwords. A Fernet key; make one with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`. |

When these are empty, Studio generates them on first start and keeps them in the `settings_data` volume. Losing that volume signs everyone out and makes saved keys and passwords unreadable. See [Backups and upgrades](../backups-and-upgrades/).

## Sign-up and sign-in

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `SYDA_REGISTRATION_MODE` | `open` | `open`: anyone who can reach Studio can sign up. `invite`: sign-up needs an invite code. `closed`: no new accounts. Any other value is treated as `closed`. |
| `SYDA_SIGN_IN_METHODS` | `password` | Comma-separated: `password`, `email_code` or both. |
| `SYDA_SIGN_IN_CODES_PER_HOUR` | `200` | Sign-in code emails the whole server may send in an hour. |
| `SYDA_EMAIL_FROM` | none | Sender of sign-in emails, for example `Syda Studio <no-reply@example.com>`. |
| `SYDA_SMTP_HOST` | none | Your mail provider's SMTP server. |
| `SYDA_SMTP_PORT` | `587`; `465` with `tls`; `25` with `none` | SMTP port. |
| `SYDA_SMTP_SECURITY` | `starttls` | `starttls`, `tls` (TLS from the start) or `none`. |
| `SYDA_SMTP_USERNAME`, `SYDA_SMTP_PASSWORD` | none | SMTP credentials, if your server needs them. |

See [Sign-in and accounts](../sign-in/) for how these work together.

## Network access

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `SYDA_ALLOW_PRIVATE_NETWORKS` | `true` | Whether database connections and model endpoints that people enter may reach loopback and private addresses. Set `false` when people you don't fully trust share the server. See [Security](../security/#outbound-connections). |

## Per-account limits

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `SYDA_MAX_ACTIVE_JOBS_PER_USER` | `2` | Queued or running runs per account. |
| `SYDA_MAX_JOBS_PER_DAY` | `100` | Runs an account may start in any 24 hours. |
| `SYDA_MAX_ROWS_PER_JOB` | `1000000` | Rows one run may plan, across all its tables. |
| `SYDA_CHAT_REQUESTS_PER_MINUTE` | `30` | Chat requests per account per minute. |

`0` turns a limit off. See [Limits](../limits/).

## Running AI-written code

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `SYDA_CODEGEN_POLICY` | `strict` | `strict`: AI-written code must pass a static check (function definitions and allowed imports only), and may not open files, use the network, import other modules or start processes. `isolated`: any code and any installed package; use it only when the runner sits inside a stronger boundary. |
| `SYDA_CODEGEN_ALLOWED_IMPORTS` | none | Extra modules strict mode allows, comma-separated, if installed in the image. |
| `SYDA_CODEGEN_RUNNER_URL` | `unix:///run/syda-codegen/runner.sock`, the bundled runner | Where the worker sends code to run: `unix:///path.sock` or `http(s)://host:port`. `isolated` needs it set; without it Studio uses `strict`. |

The runner has its own limits per request: `SYDA_CODEGEN_SANDBOX_TIMEOUT` (CPU seconds, default `120`) and `SYDA_CODEGEN_SANDBOX_MEMORY_MB` (default `1024`). Compose doesn't pass them to the `codegen-runner` container, so set them on that service in a Compose override file.

See [Security](../security/#ai-written-code).

## Generation tuning

These go in `platform/backend/.env`.

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `GENERATION_CONCURRENCY` | `1` | Runs the worker generates at the same time. |
| `GENERATION_MAX_ATTEMPTS` | `3` | Tries per run before it is marked Failed. A run is tried again after a retryable error or when its worker stops answering. |
| `GENERATION_LEASE_SECONDS` | `120` | How long a worker may go without a heartbeat before its run is taken back and tried again. At least 30. |
| `GENERATION_POLL_INTERVAL_SECONDS` | `2.0` | How often an idle worker looks for queued runs. |
| `GENERATION_RECONCILE_INTERVAL` | `15` | Seconds between the worker's checks for stuck runs. At least 5. |
| `GENERATION_SHUTDOWN_GRACE` | `60` | Seconds a stopping worker waits for running work. Compose gives the worker 65 seconds to stop. |
| `GENERATION_MAX_TOKENS` | `16384` | Output token limit per model call. Raise it for very wide tables. At least 1024. |

## Other settings

These also go in `platform/backend/.env`.

| Variable | Default | What it does |
| :--- | :--- | :--- |
| `LOG_LEVEL` | `INFO` | Log level of the worker. |
| `SYDA_EMAIL_BACKEND` | `smtp` | `console` writes sign-in emails to the backend log instead of sending them. For local development only. |
| `SYDA_CODEGEN_RUNNER_TOKEN` | none | Bearer token for a runner reached over HTTP. Set it on both the worker and the runner. |
| `SYDA_CODEGEN_RUNNER_WAIT_SECONDS` | `180` | How long the worker keeps retrying a runner that isn't answering. |
| `SYDA_STUDIO_EXTENSIONS_DIR` | `platform/backend/extensions` | Folder the backend loads [extensions](../../extend/extensions/) from. |

Compose already sets `DATABASE_URL` and `CORS_ORIGINS`, and mounts the data volumes at the default data folders. You only need these when you run the backend outside Compose:

| Variable | Default outside Compose | What it does |
| :--- | :--- | :--- |
| `DATABASE_URL` | a local SQLite file | The database, for example `postgresql://user:password@host:5432/syda`. The API and the worker must use the same one. |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Comma-separated browser origins allowed to call the API. Compose sets it to `SYDA_PUBLIC_URL`. |
| `JOB_DATA_DIR` | `data/jobs` | Where generated datasets and reports are written. |
| `TEMPLATE_DATA_DIR` | `<JOB_DATA_DIR>/templates` | Where uploaded fillable PDF forms are kept. Chat attachments go in a `chat-uploads` folder next to it. |

## AI provider keys

There are no server-wide AI keys. Each person connects their own provider under **Connections & settings → AI models**, and the key is stored encrypted for that account. See [Connections](../../use/connections/).
