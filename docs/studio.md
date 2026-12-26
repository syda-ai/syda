---
title: Syda Studio - Design and Generate Synthetic Datasets in the Browser | Syda
description: Syda Studio is a web app for designing scenarios in a chat, generating multi-table datasets and documents, checking them, and exporting them to your database. Run it yourself with Docker Compose.
keywords:
  - syda studio
  - synthetic data web app
  - self-hosted synthetic data
  - docker compose
  - scenario editor
---

# Syda Studio

Studio is Syda in the browser. Describe the data you need in a chat ("claims for 1,000 members, 20% denied, with an EOB letter per claim"), and Studio drafts a [scenario](scenario-engine.md): the tables, how records follow each other, the outcomes and their shares, and the checks the data must pass. Change it by asking or in the scenario editor, preview a few instances, generate the full dataset, read its evaluation report, and download it or write it to your database.

Studio is open source, in the `platform/` folder of the repository. It uses your own AI provider keys or gateway.

## Run it yourself

Docker Compose runs Studio on your machine or server:

```bash
git clone https://github.com/syda-ai/syda.git
cd syda/platform
cp .env.example .env
# Set POSTGRES_PASSWORD in .env, e.g. the output of: openssl rand -base64 32
docker compose up -d --build
```

Open `http://localhost:3000`, create an account, and connect an AI provider under **Connections → AI models**. Keys are stored encrypted per account.

This starts five containers:

| Service | Purpose |
| :--- | :--- |
| `frontend` | The Studio app, on `127.0.0.1:3000` |
| `backend` | The API (internal network only) |
| `worker` | Generates datasets in the background |
| `codegen-runner` | Runs model-written code with no network, no secrets and a read-only filesystem |
| `postgres` | Accounts, scenarios and the job queue |

To upgrade, `git pull` and run `docker compose up -d --build` again; database migrations run when the backend starts. `docker compose down` stops Studio and keeps your data. Saved scenarios carry a format version (`formatVersion`): a newer Studio upgrades older scenarios when it loads them, and an older Studio refuses a scenario saved by a newer one with a message instead of misreading it.

### AI models

**Connections → AI models** connects Anthropic, OpenAI, Gemini, Grok, Azure OpenAI, or any service with an OpenAI-compatible API (Ollama, vLLM, LM Studio). **Advanced options** take a company gateway URL (LiteLLM, Portkey, Kong), custom headers, a fine-tuned model or gateway alias, timeouts and sampling settings. The model menu in the chat box picks which connected model chats and runs use; **Offline** generates without a model.

From inside the containers, `localhost` is Studio itself. To reach a model server or database on the machine that runs Studio, use `host.docker.internal` (for a local Ollama: `http://host.docker.internal:11434/v1`).

### Main settings

These go in `platform/.env`:

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `POSTGRES_PASSWORD` | — | Required. |
| `SYDA_BIND`, `SYDA_PORT` | `127.0.0.1`, `3000` | Where Studio listens. |
| `SYDA_PUBLIC_URL` | `http://localhost:3000` | The address people open. |
| `COOKIE_SECURE` | `false` | Set `true` behind HTTPS. |
| `SYDA_REGISTRATION_MODE` | `open` | `open`, `invite` (sign-up needs an invite code) or `closed`. |
| `SYDA_SIGN_IN_METHODS` | `password` | `password`, or `email_code` for a one-time code sent by email (needs SMTP settings). |
| `SYDA_ALLOW_PRIVATE_NETWORKS` | `true` | Whether connections people enter may reach private addresses. Set `false` when people you don't fully trust share the server. |
| `SYDA_MAX_ACTIVE_JOBS_PER_USER`, `SYDA_MAX_JOBS_PER_DAY`, `SYDA_MAX_ROWS_PER_JOB` | `2`, `100`, `1000000` | Per-account limits; `0` turns one off. |

The [self-hosting reference](https://github.com/syda-ai/syda/blob/main/platform/README.md#self-hosting-with-docker) covers every setting: email-code sign-in and SMTP, invite codes, isolating model-written code, exposing Studio beyond localhost, and backups. Each account is its own workspace: scenarios, chats, runs, connections and keys are only visible to the account that made them.

## Using Studio

### Chat

- **Describe what you need.** The chat drafts a scenario as a card with **Edit** and **Generate**. A chat can hold several scenarios; ask for a change and it changes only the one you name, with **Undo**. Ask "what scenarios should I test?" to brainstorm first.
- **Start from your database.** Attach a connected database's tables from the **Database** menu in the chat box, and the chat designs data for those tables, using their columns, keys, comments, sizes and CHECK ranges.
- **Attach a document template.** **Attach** takes a sample document (PDF, including fillable forms, Word `.docx`, a photo or scan, or HTML, up to 8 MB). Say "use this as the claim form, one per claim", and the scenario gets a document table in that layout.
- **Change the checks.** "Add a check that coverage ends after it starts" or "make the date check must pass" changes only the scenario's tests.
- **Ask about a run.** After a run, ask questions about the generated data ("how many claims were denied in March?").

Scenarios save themselves as the chat drafts them, and appear under **Scenarios**, grouped by chat. Rename or delete a chat from the **⋯** menu next to it.

### Scenario editor

- **Overview:** how many instances ("How many members?") and **Advanced generation settings**: whether the AI writes every row or writes code for large tables, rows per request, temperature and seed.
- **Workflow:** the steps in order ("claim lines: 1 to 5 per claim"), the paths with their share of instances, and the values each path sets. A step can become a **shared table** (products, plans, doctors) that every instance picks from.
- **Schema:** tables, columns and types. **Values from** picks **AI writes it** or a [ready-made generator](deep_dive/ready_made_generators.md) for real addresses, names, emails, phones and valid codes. **Add document** attaches a document from the catalog (invoices, statements, letters, clinical notes) or your own template.
- **Evaluations:** the built-in evaluations and your checks, each set to **Off**, **Report** or **Must pass**. **Add a check** takes a rule in words, or **Build it step by step** offers dropdowns of the scenario's own tables and columns. **Try on last run** shows how many rows would pass before you add a check. **Documents read by AI** checks what only reading can tell ("each denial letter gives the reason"). **Auto-fix** generates rows that break a check again, up to two times.

The side panel shows the rows each table will get and anything that needs fixing. **Preview** ("Preview 5 members") makes a small real sample with the current settings, unsaved changes included.

### Runs

Each scenario has a **Runs** tab, and **All runs** lists every run. A run shows its tables, documents (with a viewer), and the evaluation report with the rows that failed each check. Download the dataset as CSV or JSON, or export it to a connected database. **Re-test with current tests** runs changed checks on a finished run in seconds, without generating anything again.

## Extend Studio

Features can be added without changing Studio's code: an extension is a folder with a Python package and optional pages, installed into the image at build time. See [Studio extensions](https://github.com/syda-ai/syda/blob/main/platform/EXTENSIONS.md).
