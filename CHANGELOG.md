# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Rules the AI reads in documents** — for what only reading can tell ("each clinical note mentions the diagnosis", "denial letters give the reason"), a scenario can list `documentReviews` ({name, table, rule, sample}). After a model run, the AI model reads an even sample of that document table (10 by default, at most 50; one model call per document, with the document fenced as data) and answers pass or fail with a reason; the **Documents read by AI** evaluation reports "8/10 documents read pass" and lists each failed document. Each rule can be made must-pass (`evaluations["check:<name>"]`). Add them in the editor's Evaluations tab or by asking the chat agent, which says it adds model cost. Offline runs don't read documents, and Re-test keeps the last reading.
- **Document checks in Studio** — scenarios that render documents get two more built-in evaluations, both free (no model): **Documents complete** reads every rendered PDF or HTML document (page text and filled form fields) and flags empty documents, unfilled template placeholders and missing values printed as None or nan; **Documents show their data** checks that each document shows the values its template prints from its own row (numbers and dates in common spellings, whole words only). Both report by default and can be switched off or made must-pass like the others. Documents are now rendered before the evaluations run, and Re-test checks them too.
- **Auto-fix: rows that break a check are generated again** — `ScenarioEngine.generate(..., repair_attempts=N)` checks each table right after it is generated (checks on that table and the tables before it) and generates the rows that break one again, up to N times, telling the model which checks they broke. `ScenarioGenerationResult.repairs` gives, per table, the rows retried, fixed and still failing. Off by default in the library. Studio turns it on for model runs (`autoFix`, on by default, two attempts; a switch in the editor's Evaluations tab, or ask the chat agent), and the run's results say "Auto-fix generated 12 rows again: 10 now pass, 2 still break a check" (`stats.autoFix`). Rows missing on purpose ("no row when…" checks) come from the plan and aren't retried.
- **Warnings for checks that can't all pass** — Studio now spots checks that contradict each other or the scenario: two allowed-values checks on one column with no value in common, a check that allows none of a column's set values or forbids a value one of the scenario's paths sets, a "no row when…" check that a path breaks, and date orders that go in a circle. The editor's Evaluations tab lists them above Your checks; in the chat, the agent still makes the change, says which checks conflict and asks which to keep, and the change list shows the conflict. `POST /api/validate` returns them as `conflicts` ({checks, message}). Rules written as expressions aren't compared.
- **Re-test a run with the scenario's current tests** — after adding or changing checks, **Re-test with current tests** (on the run's card in the chat, and on the run page's Evaluation tab for runs of a saved scenario) runs them on the run's saved files in seconds; nothing is generated and no model is called. `POST /api/jobs/{id}/retest` takes `checks` and `evaluations`, refuses checks that don't fit the run's tables, updates the run's report and status, and records `retestedAt` in its stats (runs up to 500,000 rows).
- **`ScenarioCheck.describe()` and `ScenarioCheck.tables()`** — a check as one plain sentence ("Claim.claim_date comes before Payment.payment_date") and the tables it reads.
- **Change a scenario's tests from the Studio chat** — ask "add a check that coverage ends after it starts", "turn off the privacy test" or "make the date check must pass" and the agent changes only that (new `change_evaluations` tool: add, replace or remove checks and set any built-in evaluation or check to off, report or must pass). Each check keeps what it means in your words (`evaluations["check:<name>"].description`), shown instead of its fields. A vague request ("make it realistic") gets two or three specific checks to pick from. Every scenario card has a **Tests** line ("6 checks + 6 built-in · 3 must pass") that opens the list grouped by Must pass, Report only and Off, with **Add a check** and **Change in editor**. A reply that changed tests lists the changes with **Undo**, which puts back the checks and settings (`PUT /api/conversations/{id}/drafts/{draftId}` replaces one of a chat's scenarios).
- **Evaluations tab in the Studio scenario editor** — lists the seven built-in evaluations with what each one checks (naming the scenario's own links and paths), an **On** switch and a **Must pass** switch; Statistical similarity's pass score can be set (50–99%, `evaluations.statistical_similarity.threshold`). **Your checks** shows each check as a sentence ("Claim.submitted_on comes before Payment.paid_on") and adds, edits and deletes them with a form per kind (allowed values, date order, no row when…, status changes, if … then …, custom expression); each check can be made must-pass on its own (`evaluations["check:<name>"].mustPass`), and renaming or deleting a check keeps its setting in step. The checks JSON moved here under **Advanced**; the old "Checks & cost" tab is now "Cost & validation".
- **Several scenarios in one Studio chat, and brainstorming them first** — a chat now holds as many scenarios as you need, each with its own card, Edit, Generate and runs. The agent adds a new scenario for a different process or set of tables ("also create an enrollment scenario") and changes only the one you name ("in the claims scenario, make denials 30%"); when it's unclear which you mean, it asks. Ask "what scenarios should I test for health insurance?" and the agent replies with a shortlist (title, one-line description, main outcomes, tables) without creating anything; tick the ideas and choose **Create**, and it builds one scenario per pick. Outcomes of the same process stay paths inside one scenario. Generation history groups runs under the chat they came from. Chats store their scenarios in `chat_conversations.scenario_drafts` (migration 0009); scenario cards are told apart by their part id (`scenario-<draftId>`), and chats from before keep their one scenario as draft `main`. `POST/PUT /api/scenarios?conversationId=…&draftId=…` links a saved scenario to its draft, so editor changes flow back to the right card. `/api/jobs` adds each run's `chat` ({id, title}).
- **Richer database reading: comments, sizes, ranges, defaults, table sizes and opt-in example values** — `DatabaseSchemaLoader` now also reads table and column comments (`__description__` and column `description`), text lengths (`max_length`), decimal places, simple CHECK ranges (`amount > 0`, `age BETWEEN 18 AND 120` → `constraints.min`/`max`) and column defaults (added to the description; sequences and identity values are skipped). `load_schemas(row_counts=True)` adds `__row_count__`, the database's own approximate count (PostgreSQL, MySQL/MariaDB, SQL Server, Oracle; no table is scanned). `load_schemas(example_values=True)` adds the values of short-list text columns (at most 30 distinct values in the first 10,000 rows) to their description; key, unique, free-text and personal-looking columns (names, emails, addresses, IDs, notes…) are never read. In Studio, tables picked in the chat box come with comments, sizes and row counts; each connection has a **Use example values from this database** switch, off by default. The chat agent uses the comments and values for codes, uses row-count ratios for rows per instance (never as the instance count) and says what it used from the database.
- **Studio database connections: Test & save, and a Database menu in the chat box** — adding a connection now only tests it (connects read-only and counts its tables) and saves it; its tables are no longer read and shown. The password is saved encrypted with the same key as provider API keys (`PROVIDER_ENCRYPTION_KEY`) and is never returned; `GET /api/connections/profiles` shows `hasPassword`. Editing a saved connection can leave the password blank to keep it. The chat box has a **Database** menu that lists saved connections; picking one reads its table structure (`POST /api/connections/profiles/{id}/schema`, never rows) and attaches it to the chat like a pasted schema. The attached tables stay with the chat: a saved chat keeps them on the server (`schemaSource` on `PUT /api/conversations/{id}`; null detaches them), and a new chat keeps them in the browser tab until its first message, so reloading or visiting another page no longer drops them. **Export to database** can use the saved password too (`profileId`), only while the request still matches the saved connection. On the Connections page, **View tables** shows a saved connection's tables on demand.
- **Per-path row counts** — a scenario path can set its own rows per instance (`ScenarioPath(recordsPerInstance={"order": {"min": 5}})`, `rowsPerInstance` on Studio paths), e.g. bulk buyers who place five orders while other customers place two. Steps that repeat with that step follow it. The Studio chat agent uses this when a count differs by path.
- **Studio extensions** — features can be added to Studio without changing its code. An extension is a folder with a Python package (`register(studio)`: API routes under `/api`, signed in by default; its own Alembic migrations with a separate version table; a feature name listed at `GET /api/features`; handlers for `user.registered`, `job.before_create`, which can refuse a run, and `job.finished`) and UI files (sidebar links, pages, and components for the `connections.end` and `run.actions` slots). `platform/scripts/install-extension.sh` copies one into the git-ignored `platform/backend/extensions/` and `platform/frontend/app/extensions/` folders before a build; extra Python packages in its `requirements.txt` are installed in the image. A broken extension stops startup with a message naming it. Without extensions Studio is unchanged. See `platform/EXTENSIONS.md` and `platform/examples/extensions/hello`.
- **Studio model menu in the chat box, and one Connections page** — the chat box has a menu that lists each connected provider's models plus Offline, and switches the provider and model chats and runs use (saved to the account, so new chats keep it). AI providers moved from Settings into **Connections**, next to databases; `/settings` now opens Connections, and the radio-button list of providers is gone. Editing a connected provider uses the same form as connecting one (API key first, then advanced options and the model), and `PUT /api/settings/connection/{provider}` accepts `model`, so a new key and model are checked and saved together; nothing is saved if the check fails.
- **Studio has a design language, "Linked"** — shape says what something is and colour says how it went. Every button is a block with a body (solid for the main action, bordered for others, tinted for quiet ones, red for removing), unavailable buttons are dashed and striped instead of faded, status tags are capsules that can't be mistaken for buttons, links are underlined, and fields have a visible edge. Status always pairs a word with a sign drawn from the Syda mark (filled done, broken failed, half needs review, hollow waiting), in new success, warning and neutral colours; teal no longer doubles as button, link, selection and status. Generation runs show the mark as a three-step progress indicator (design, generate, check) in history, on the run page and in the chat. Errors after an action appear as tinted messages next to the control. New tokens (`selected`, `link`, `success`, `warning`, `neutral` and `-soft`/`-fill` variants), Bricolage Grotesque headings and Red Hat Mono for data; the sidebar and sign-in panel use the mark's forest and mint. All text passes WCAG AA in light and dark. The rules are in `platform/frontend/DESIGN.md`.
- **Studio connects through AI gateways, to custom models and to Azure OpenAI** — Settings has an advanced connection for every provider: a gateway or proxy URL in that provider's API format, up to 10 custom request headers (encrypted like keys; only their names are shown again; with headers the API key is optional), timeout, retries, temperature and top P, plus an Azure OpenAI provider (endpoint, API version, deployment). A model can be picked from the list or typed in (fine-tuned models, gateway aliases, deployments); a name the provider doesn't list is saved only after one short test request works. `PUT /api/settings/connection/{provider}` edits a saved connection and keeps the key and headers it isn't given. OpenAI fine-tuned models (`ft:…`) now appear in the list. Gateway URLs get the same address checks as other user-entered endpoints, and model clients don't follow redirects.
- **Studio browser icon matches the Syda mark** — the tab icon (SVG, ICO and Apple touch icon) is now the linked-outline mark from the home page instead of the default icon.
- **Studio sign-in with an email code** — `SYDA_SIGN_IN_METHODS=email_code` replaces passwords with a one-time 6-digit code sent to the person's email (`POST /api/auth/email-code/request`, then `/verify`, which sets the usual session cookie). There is no separate sign-up: the first code for a new address asks for a name, and an invite code in invite mode, and creates the account. Codes are stored as HMACs, work once for 10 minutes with 5 tries, only the newest one counts, and sends are limited per address (one every 30 seconds, 5 an hour) and per server (`SYDA_SIGN_IN_CODES_PER_HOUR`); the request answers the same way whether or not an account exists. With email codes on, password sign-up is off, and password sign-in stays only if `password` is also listed. Mail goes out over plain SMTP (`SYDA_SMTP_*`, `SYDA_EMAIL_FROM`). `GET /api/auth/registration` now also returns `methods` and `emailReady`. When `SYDA_PUBLIC_URL` is set, the email also has a sign-in link; the code travels after `#`, so it never reaches server logs, and the page fills it in and waits for a click, so link scanners can't use it up.
- **Studio document catalog** — invoices, receipts, account statements, letters, clinical notes and contract summaries, each with a print-ready A4 layout (inline CSS, no external fonts, images or links) that hides missing values. `GET /api/document-templates` lists the types; `POST /api/document-templates/build` turns a type, the table it attaches to (one document per row) and the fields to show into a document table: a key to that table, fields copied from it and the tables it links to through `__foreign_keys__` (clashing names get their table's prefix, e.g. `customer_name`), the document's own fields (number, issue and due dates, notes, letter body, SOAP sections...) and a place in the workflow after its parent. `POST /api/document-templates/preview` renders a document table with sample values in syda's sandboxed Jinja.
- **Studio "Add document" dialog** — the scenario editor's Schema tab picks a document type (or Custom HTML), the table it attaches to, the fields to show (pre-ticked by the type's suggestions), a name and PDF/HTML, with a live styled preview using sample values. Saving adds the document table and places it after its parent in the workflow and paths. Catalog documents can be reopened with **Edit document**; **Advanced: edit HTML** keeps the raw template editor, now previewed with sample values in the sandbox.
- **Studio shows generated documents** — runs with documents show the count, type and format and an inline viewer with previous/next, open and download for each document, plus the dataset zip with all of them, on the run page (overview and a Documents tab) and in the chat's run card. PDFs load in an unsandboxed frame because Chrome's PDF viewer does not run in sandboxed frames (the PDF response itself needs no change); HTML documents keep both the CSP sandbox header and a sandboxed frame.
- **Studio documents from your own template** — "Add document" → **Upload your template** takes a sample document (PDF, JPEG/PNG photo or scan, Word .docx or HTML, up to 8 MB) and the table that gets one document per row. A fillable PDF form is kept and filled for every row: each form field becomes a table field (checkboxes as booleans, choice lists as enums), values from the attached table and its parents are filled in where they fit, and every copy is flattened so it looks the same in any viewer. Any other sample is rebuilt by the configured AI model as an HTML template in the sample's layout, page size and fonts, with `{{ field }}` placeholders for every changing value; a table of items, service lines or transactions becomes a loop over a child table (an existing one, or a new one added to the draft with enough rows for every document), and totals are computed from those rows. Attempts that use undeclared fields, unknown filters or loops without rows, or that keep the sample's own amounts and dates as fixed text, are sent back to the model to fix. `POST /api/document-templates/import` does the work; previews use examples the model invents, and examples copied from the sample are dropped. The sample is not stored: photos are re-encoded without their metadata, and a stored form has its values cleared first and is kept in the uploader's own folder, so a run can only fill forms its owner uploaded.
- **Repeating rows in documents** — a document table's `__line_items__` (e.g. `{"items": {"table": "OrderItem", "key": "order_id"}}`) gives its template the rows of a child table that belong to the document's row, for `{% for line in items %}` loops.
- **Studio chat builds documents from the catalog** — asked for "a PDF invoice for each order" or "a discharge letter per visit", the agent passes `documents=[{"type": "invoice", "attach_to": "Order"}]` and the draft tool builds the table in code, wiring fields from the attached table and its parents. A model-written document table named like a catalog type (e.g. `Invoice`) is rebuilt from the catalog; free-form HTML remains for documents that fit no type.

### Security
- **Studio can't be framed by other sites** — every page and API response says only Studio itself may show it in a frame (`Content-Security-Policy: frame-ancestors 'self'` plus `X-Frame-Options: SAMEORIGIN`), which blocks clickjacking. Studio's own PDF and document viewers keep working; generated HTML documents keep their `sandbox` policy.
- **Code-gen sandbox** — `ModelConfig(codegen_sandbox=True)` (or `SYDA_CODEGEN_SANDBOX=1`) runs model-written column generators in an isolated child process instead of `exec()` in the caller: a static allowlist check, an empty environment, CPU/memory/file-size/process limits, and an audit hook that denies file, network, import, subprocess and `exec` operations before any generated code runs. Values return as JSON. Use it whenever prompts, schemas or model endpoints come from someone other than the person running syda. The cached code-gen file is only parsed, never executed, in this mode. Syda Studio always enables it, because its users control both the prompt and the model endpoint.
- **Separate code-gen runner** — `SYDA_CODEGEN_RUNNER_URL` (`unix://` or `http(s)://`) sends sandboxed generators to a runner service instead of a local child process; `python -m syda.codegen_runner_server` is a ready-made one. Rows go in chunks sized by `SYDA_CODEGEN_RUNNER_CHUNK_ROWS` / `SYDA_CODEGEN_RUNNER_MAX_REQUEST_BYTES`, in parallel, and chunks answered with HTTP 413 are split and retried, so runners with payload limits work. A runner that can't be reached fails the job instead of leaving empty columns. Optional bearer token via `SYDA_CODEGEN_RUNNER_TOKEN`.
- **Code-gen policy** — `SYDA_CODEGEN_POLICY=strict` (default) keeps the static check and audit-hook lock-down; `isolated` allows any code and installed package and is honoured only with a separate runner that is itself set to `isolated`. `faker` and `numpy` are allowed in strict mode when installed, and `SYDA_CODEGEN_ALLOWED_IMPORTS` adds more.
- **Studio Docker Compose** runs code-gen in a new `codegen-runner` container with no network, no secrets, a read-only filesystem, dropped capabilities and process/memory limits; the worker reaches it over a Unix socket.
- **Studio refuses internal addresses for outbound connections** — database inspect/export, saved connection profiles and OpenAI-compatible model endpoints resolve the host and refuse it (HTTP 400, "This address isn't allowed on this server.") when any address is link-local, a cloud metadata address, multicast, reserved or unspecified. Loopback and private networks (RFC 1918, IPv6 ULA, `100.64.0.0/10`) are refused too when `SYDA_ALLOW_PRIVATE_NETWORKS=false`; the default `true` keeps self-hosted setups working. Database connections are pinned to the checked address, and model endpoints are re-checked when a chat or run uses them.
- **Studio per-account limits** — `SYDA_MAX_ACTIVE_JOBS_PER_USER` (default 2), `SYDA_MAX_JOBS_PER_DAY` (default 100, rolling 24 hours), `SYDA_MAX_ROWS_PER_JOB` (default 1,000,000) and `SYDA_CHAT_REQUESTS_PER_MINUTE` (default 30). `0` turns a limit off; exceeding one returns HTTP 429 with a message Studio shows.
- **Studio invite-only sign-up** — `SYDA_REGISTRATION_MODE=open|invite|closed` (default `open`). Invite codes are stored as SHA-256 hashes with use limits, optional expiry, notes and revocation, are consumed atomically with account creation, and are managed with `python -m app.admin invites create|list|revoke`. `GET /api/auth/registration` tells the sign-up page which mode applies.
- **Studio cross-user isolation tests** — a test suite signs in as two users and checks every route that takes an id returns 404 to the other user, and 401 without a session.

### Changed
- **Scenario generation prompts spell out each check** — each table's enrichment prompt now lists the checks that table takes part in as full sentences ("Every row must pass these checks: Claim.claim_date comes before Payment.payment_date; In Claim, every row satisfies amount <= 500"), instead of only the checks' names, so the model generates rows that pass them.
- **Studio evaluations report instead of blocking, and the privacy check looks for copies of real rows** — a run now always keeps its files when an evaluation fails. A failed **must-pass** evaluation marks the run **Failed**; any other failure marks it **Needs review**, and the report lists what failed. Referential integrity and scenario coverage must pass by default; the others only report. Job stats add `filesKept` (runs from before this change withheld their files on a must-pass failure). A scenario's `evaluations` setting (`{"<key>": {"enabled": false}}` or `{"mustPass": true}`) switches an evaluation off or makes it must-pass, and each metric in job stats now has `mustPass`. The privacy check no longer judges made-up people by date of birth and gender, which failed almost every dataset with a `dob` column; it now counts generated rows that copy a row of the reference sample (at least three shared non-key columns), and says "No real data used" when there is no sample.
- **Scenario editor Overview speaks your tables' language** — "Scenario instances" is now asked as "How many customers?" (named after the workflow's first table) with a line saying what one of them gets: its own linked rows in the later tables. The chat's scenario card and the editor's side panel say "25,000 customers" instead of "25,000 instances". The "Key metric" and "Target value" fields are gone from Overview: outcome shares belong in Workflow → paths. A scenario without paths that still relies on the assistant's rate says so in the paths section.
- **Studio sidebar: your work at the top, connections at the bottom** — Scenarios and Generation history now sit at the top of the sidebar, above Recent chats. The footer keeps only Connections & settings (databases and AI providers), extension pages, the theme switch and Log out.
- **Studio database migrations** — the Studio backend now manages its schema with Alembic instead of `ALTER TABLE` statements at startup. Existing databases are brought to the baseline and stamped on first start, then upgraded; new databases are created by the migrations.
- **Studio home page covers more than healthcare** — the hero rotates between retail, lending, healthcare and SaaS record chains (pausing for reduced motion), and an industry switcher drives the interactive record map, the example brief, the scenario constraints and the relationship checks. Each sample's references and checks are computed from its own synthetic data. A new "Models & data" section and FAQ entries cover choosing an AI provider (OpenAI, Anthropic, Google Gemini, xAI or any OpenAI-compatible API), importing a schema from a live database or DDL and writing results back, and generating linked documents.

### Fixed
- **Older scenario cards in a chat no longer undo later changes** — when a reply changes a scenario, its earlier cards now say "Earlier version" and lose their Edit and Review buttons. Before, editing an earlier card saved its old values over the newer ones, and the newest card then showed the old values too.
- **Rules written in SQL style no longer reject good data** — rule conditions such as `amount IS NOT NULL`, `null`, `AND`/`OR`, `<>` and a spaced `=` are read as their Python forms (outside quoted text), so a scenario the chat designed with `amount is not null` no longer fails every row. The chat agent is also told to write Python syntax.
- **Unreadable rules are caught before a run** — `semantic_invariant` and `custom_rule` expressions are checked when a scenario is defined: syntax, allowed syntax and functions, and names that must be a field or table. Studio's **Validate configuration** and `POST /api/generate` report the problem instead of a paid run failing every row.
- **Studio chat and scenario editor stay in step** — a chat is linked to the scenario it saves (`chat_conversations.scenario_id`, migration 0005; `?conversationId=` on `POST`/`PUT /api/scenarios`). Saving in the editor updates the chat's draft, so the agent continues from those edits; later chat replies update the same scenario instead of saving a copy; runs started from the editor appear in the chat.
- **Studio chat replies keep underscores** — cleaning markdown from replies no longer strips underscores between snake_case names (`signup_date` was shown as `signupdate`).
- **Pasted DDL keeps numeric CHECK constraints** — `CHECK (price > 0)`, `BETWEEN 1 AND 5` and `x >= 1 AND x < 10` become `min`/`max` on the column (strict bounds move by one, or by the column's decimal step).
- **Studio on phones** — page headers wrap their buttons under the title, so the run page's Download dataset and JSON buttons and the page title stay on screen; the schema editor's buttons wrap too, and dialog titles no longer run under the close button.
- **Uploaded templates use the record's own fields** — a sample whose single table row shows the record itself (one order on a slip made for each order) is filled from that record instead of becoming an invented list of rows.
- **Studio polish** — the attached database schema shows as a chip in the chat box with a remove button; schema previews describe columns in words ("foreign key → Customer.id · required") instead of raw JSON; field names in the schema editor are no longer cut off; "1 scenario path"; document previews no longer fill a book title with a job title; a run whose checks all passed shows **Complete** even when a check had nothing to compare (no reference sample), and **Needs review** only when a check failed.
- **`extra_kwargs` connection settings were ignored** — since the move to pydantic-ai, `base_url`, `default_headers`, `timeout` and `max_retries` were dropped for OpenAI, Anthropic and Gemini, so gateway setups from the docs (LiteLLM, Portkey, Kong, custom) sent requests, and the gateway key, to the provider's public API instead. They now reach the HTTP client for every provider, Azure also takes `azure_deployment`, and a new `follow_redirects` option turns redirects off. `LLMClient.create_agent` now applies `temperature`, `top_p` and `max_tokens` from `ModelConfig` to every agent run.
- **Studio works with Claude Sonnet 5.5 and Opus 5.5** — these models reject a forced `tool_choice`, so chats and runs failed with `tool_choice: type "tool" and "any" are not supported for this model`. The backend now pins pydantic-ai 2.75.0 (with anthropic 2.14.0), which knows these models and asks for structured output without forcing a tool.
- **Studio documents showed identifiers instead of their parents' values** — a document field copied through `__foreign_keys__` (an invoice's `customer_name` from `Customer.name`) made the scenario engine treat the customer's name as a key column, so names came out as `store-invoices-customer-name-000001` and order totals as 1, 2, 3. Copied fields are now filled after generation by following the links from each document's own row, so the invoice for an order shows that order's total and that order's customer. A copy from a table the document's row doesn't link to is refused with a plain message.
- **Studio document failures say what went wrong** — a template placeholder with no matching field is refused before the run ("The Invoice template uses {{ total }} but the table has no 'total' field."), a template syntax error names its line, and a document that fails to render stops the run with the reason instead of "Generation failed (ValueError)". Templates that break the sandbox now fail the run rather than rendering with the offending placeholder replaced.
- **Date-only scenario steps could not share a day** — with repeating rows, a step whose timestamp is a `date` (an invoice an hour after its order) could land on its parent's date, and integrity validation rejected the run as out of order. Steps with date-only timestamps may now share a day with the step before them; `datetime` steps still need a strictly later time.
- **Studio document tables failed when they copied a parent's date** — e.g. an invoice per order that shows the order date. The copied date was taken as the document step's own timestamp, so the step never occurred after its parent and every run failed integrity validation. Dates copied through `__foreign_keys__` no longer count as a step's timestamp.
- **Scenario steps can repeat a varying number of times** — `ScenarioStep(maxRecordsPerInstance=...)` gives each instance between `recordsPerInstance` and the maximum rows (e.g. one to four orders per customer), and `repeatWith` gives a step one row per row of an earlier step (one payment per order). Counts are seeded by the scenario name, so plans stay reproducible and `summarize` reports exact per-path row counts. Studio exposes this as `rowsPerInstance` on a scenario, the agent sets it from requests like "1 to 4 orders per customer", and the scenario editor shows it per step.
- **Scenario timestamps fell on consecutive days** — instances now start at irregular, increasing times spread over the period, each moves through its steps at its own pace, and repeated rows are staggered so every row of one step still precedes the next step.
- **Studio kept starter tables nobody asked for** — when a request names some of a domain starter's tables ("customers and their orders"), the draft keeps only those and their parent tables, plus any table one of the agent's own checks needs.
- **Studio lost text typed while a page loaded** — signed-in pages now check the session on the server instead of showing "Checking your session…", the login and sign-up forms keep pre-load input, the chat box adopts it, and the theme no longer makes dark-mode pages fail hydration (which re-rendered the page and discarded input).
- **Studio showed raw auth error codes** — `LOGIN_BAD_CREDENTIALS` and other codes now read as sentences, and a sign-up closed by a proxy (403) says so.
- **Studio progress bar sat at 55% before any rows existed** — row generation now spans 10–90% of the bar, so the percentage tracks the "n/total rows" label.
- **Studio generation failed with model providers** — Studio built its model settings without an output token limit, so some SDKs fell back to 4096 tokens and cut 50-row scenario batches short; the model returned empty results and every run failed after retries. Studio now sets a limit (`GENERATION_MAX_TOKENS`, default 16384) for generation and the scenario agent.
- **Code-gen columns were generated twice** — after `_run_local_generation` filled them, `apply_type_generators` ran the same generators again, overwriting the uniqueness and min/max fixes applied in between. Code-gen generators are now applied once.

### Added
- **Scenario engine** — deterministic, ledger-first generation for weighted multi-table business workflows, including exact path allocation, per-instance identity and foreign-key alignment, shared-value bindings, ordered timestamps, context-aware LLM enrichment, and post-generation integrity validation.
- **`query_dataset` MCP tool** — chat with a generated dataset. Loads every `<table>.csv` in `output_dir` into an in-memory SQLite database and runs a single read-only `SELECT`/`WITH` query (writes, `ATTACH` and `PRAGMA` are denied by a SQLite authorizer; results capped at `max_rows`). Call without `sql` to list tables, columns and row counts. The assistant writes the SQL, so users can ask "what % of claims were denied?" or check quality (orphaned FKs, out-of-range values) in plain English.
- **Dataset Q&A in the studio chat** — the scenario agent gets a `query_dataset` tool over the conversation's newest completed run (owned by the same user), so users can ask questions about generated data right in the chat. The logic lives in `syda/query.py`, which has no MCP dependency; the MCP server wraps it.

## [0.4.0] - 2026-08-08

### Added
- **MCP server** (`syda-mcp`) — exposes Syda's synthetic data generation to AI agents (Claude Desktop, Cursor, Windsurf) over the Model Context Protocol via stdio. Five tools: `generate_from_schema`, `validate_schema`, `infer_schema_from_db`, `get_providers`, `get_run_report`. Install with `pip install "syda[mcp]"`.
- `examples/mcp/test_provider_matrix.py` — MCP example that forces `provider=` explicitly per run across all supported providers and verifies real FK referential integrity for each; useful as a smoke test after touching provider routing.

### Fixed
- **FK schema format mismatch** — `generate_from_schema`/`validate_schema`/`infer_schema_from_db` documented and accepted a foreign-key shape (`{"foreign_key": {"table", "column"}}`) that the core `SchemaLoader` never recognized, so FK columns silently generated as unrelated integers instead of being sampled from the parent table's real primary keys. Standardized on the core engine's existing `{"type": "foreign_key", "references": {"schema", "field"}}` convention everywhere.
- **`api_key` override silently dropped for `gemini`/`azureopenai`** in `generate_from_schema` — `gemini` now forwards `gemini_api_key`; `azureopenai` has no such constructor kwarg, so its override is routed into `extra_kwargs["api_key"]`, the only place pydantic-ai's `AzureProvider` reads it from.
- **stdout corruption of the MCP stdio transport** — `syda/generate.py` and `db_schema_loader.py` have plain `print()` calls meant for CLI usage; over stdio, stdout IS the JSON-RPC wire, so a stray print() during generation could interleave garbage into the protocol stream and hang the client. Generation and DB-introspection calls are now wrapped with `contextlib.redirect_stdout` inside the MCP server.
- **Gemini generation broken end-to-end** — pydantic-ai's deprecated `GeminiModel` expects an httpx-style client with `.stream()`, but the current `GoogleProvider` returns a `google.genai.Client` without that method (`AttributeError: 'Client' object has no attribute 'stream'`). Switched to `GoogleModel`, pydantic-ai's maintained replacement.
- **Unescaped DB credentials** in `infer_schema_from_db`'s `DB_USER`/`DB_PASSWORD` connection-string building — now URL-encoded via `urllib.parse.quote_plus` so special characters (`@`, `:`, `/`, `%`) don't corrupt the connection URL.
- **Credential leakage in error messages** — `_tool_error` now redacts `user:password@` from exception text, since DB drivers often embed the full DSN (including cleartext password) in connection-failure errors.
- **`syda generate` / `syda db generate` had no `--max-tokens` flag** — `ModelConfig.max_tokens` stayed `None`, and pydantic-ai's `AnthropicModel` silently falls back to `max_tokens=4096` in that case. For wide schemas or large batch sizes (e.g. 50 rows × 7 columns with free-text fields), that's occasionally not enough headroom, causing the response to be truncated mid-JSON and repeated output-validation failures (`Exceeded maximum output retries (3)`) — intermittent because it depends on how verbose that particular generation happens to be. Added `--max-tokens` (default `8192`, matching the MCP server's default) to both commands.
- **`.env` auto-loading never worked for a real pip/wheel install** — `load_dotenv()`'s default search walks up from the *caller's file location*, not the working directory, so it only ever found `.env` by coincidence in an editable dev install. Fixed with `load_dotenv(find_dotenv(usecwd=True))`.
- **`.env` still not found when a GUI app launches the server directly** — `usecwd=True` fixed CLI usage, but Claude Desktop and similar clients spawn `.venv/bin/syda-mcp` with an unrelated working directory, so the cwd-based search still came up empty. Added a fallback: when running inside a venv, also check `.env` next to the venv's parent directory (the project root for a standard `python -m venv .venv` layout) — derived from the interpreter's own install location rather than the unreliable launch-time cwd.

### Changed
- Version bumped to `0.4.0`
- Updated stale/retired model defaults across docs and examples: `gemini-1.5-*`/`gemini-2.0-*`/`gemini-2.5-*` (confirmed retired by Google's API) → `gemini-flash-latest`/`gemini-pro-latest`/`gemini-flash-lite-latest`; older Claude snapshots → the current Claude 5 family (`claude-haiku-4-5-20251001`, `claude-sonnet-5`, `claude-opus-5`); `gpt-4o`/`gpt-4-turbo`/`o3-*` → the current `gpt-5` family.
- `scripts/pre_release_test.sh` now runs the full unit test suite and checks for a matching `CHANGELOG.md` entry before building the wheel, installs with the `[mcp]` extra, runs the MCP server over the real stdio protocol (`examples/mcp/test_provider_matrix.py`) against the installed wheel, and adds the `unstructured_only` example — a more complete gate before every release.

## [0.3.0] - 2026-06-27

### Added
- **Parallel table generation** — `ModelConfig(max_workers=N)` runs tables within the same DAG level concurrently using `ThreadPoolExecutor`. Default `max_workers=1` preserves the original sequential behaviour. CLI flag: `--workers N` on `syda generate` and `syda db generate`.
- **Shared global backoff signal** — when any thread hits a 429 rate-limit, `_set_global_backoff()` sets a shared deadline and all threads pause before the next LLM call, preventing thundering-herd retries in parallel mode.
- `DependencyHandler.compute_parallel_levels()` — groups independent tables into BFS levels so tables within the same level can run concurrently.
- FK registration is now protected by `_fk_lock` to eliminate race conditions in concurrent table generation.

### Fixed
- `'RunUsage' object has no attribute 'request_tokens'` crash with **pydantic-ai ≥ 2.0**. Token attributes `request_tokens` / `response_tokens` were renamed to `input_tokens` / `output_tokens` in pydantic-ai 2.0; syda now uses `getattr` with the new names and works correctly with both 1.x and 2.x.

### Changed
- Version bumped to `0.3.0`
- Pre-release test script updated with parallel-generation checks (`DependencyHandler`, `compute_parallel_levels`, `ModelConfig.max_workers`, `--workers` CLI flags).

## [0.2.0] - 2026-06-08

### Added
- **Code-gen cache** (`CodegenCache`, `compute_schema_hash`) — generated Python functions for simple columns are persisted as human-editable `.py` files under `output_dir/.syda_cache/`. Cache key = `hash(schema_content + prompt)`. On cache HIT the LLM analysis call is skipped entirely.
- **`force_llm` column flag** — set `force_llm: true` on any schema column to always generate it via LLM in code-gen mode, even if a cached function exists. Useful for narrative, taglines, and context-sensitive columns.
- **`RunReport` / `TableReport` / `ColumnReport`** (`syda/run_report.py`) — per-column observability: strategy (`fk_sampler` / `codegen_simple` / `codegen_semantic` / `direct_llm`), token counts, cost, cache hit/miss. Accessible via `generator.last_report`. HTML report auto-saved to `output_dir/run_report_<timestamp>.html`.
- **Memory-bounded multi-table generation** — when `output_dir` is set, each table is flushed to CSV immediately after generation; only FK columns are kept in RAM for child-table generation.
- `force_llm` example in `examples/force_llm/` — 600-row product catalog demonstrating mixed codegen / force_llm columns.

### Changed
- Version bumped to `0.2.0`

## [0.1.0] - 2026-05-26

### Added
- `syda` CLI (`syda/cli.py`) — full command-line interface for synthetic data generation
  - `syda version` — print installed version
  - `syda validate --schema PATH` — validate schema file(s) without making any LLM calls
  - `syda generate --schema PATH` — generate synthetic data from a YAML/JSON schema file or directory
    - `--rows N` — rows per table (default 10)
    - `--output FILE` — single output file; format inferred from `.csv`/`.json` extension
    - `--output-dir DIR` — directory for multi-table output
    - `--format csv|json` — explicit format override
    - `--provider` — LLM provider; auto-detected from env vars when omitted
    - `--model`, `--api-key`, `--base-url`, `--prompt`, `--temperature`
  - `syda db infer --db-url URL --output-dir DIR` — infer schemas from a live database and save as YAML/JSON
    - `--tables TABLE,...` — limit to specific tables
    - `--format yaml|json`
  - `syda db generate --db-url URL` — infer schemas, generate data, optionally write back to the database
    - `--write-back` / `--if-exists append|replace|fail` — insert generated rows into the database
    - All `syda generate` LLM options supported
- CLI example in `examples/cli/` — bash demo script covering all 10 CLI workflows with healthcare schemas
- `click>=8.0.0` added as a runtime dependency
- `syda = syda.cli:main` entry point registered in `pyproject.toml`
- 26 CLI unit tests in `tests/test_cli.py`

### Changed
- Version bumped to `0.1.0` (first proper semantic version — CLI is a minor feature release)

## [0.0.6] - 2026-05-11

### Added
- `openai_compatible` provider in `ModelConfig` — connect to any OpenAI-compatible API (Ollama, Groq, Together AI, Fireworks, DeepSeek, Mistral, LM Studio, vLLM, and more) by passing a `base_url` in `extra_kwargs`
- `response_mode` option in `extra_kwargs` for `openai_compatible` provider — controls how instructor parses the model response: `"markdown"` (default, strips markdown fences), `"tools"` (tool call mode for models that support it), `"json"` (clean JSON content)
- `api_key` in `extra_kwargs` for `openai_compatible` provider — falls back to `OPENAI_API_KEY` env var, then `"none"` for providers that don't require a key (e.g. Ollama)

### Changed
- Default model updated from `claude-3-5-haiku-20241022` to `claude-haiku-4-5-20251001`
- All examples updated to current Claude model names (`claude-haiku-4-5-20251001`, `claude-sonnet-4-5`, `claude-opus-4-5`)
- Version bumped to `0.0.6`

## [0.0.5] - 2026-05-03

### Added
- `DatabaseSchemaLoader` class in `syda/db_schema_loader.py` for connecting directly to relational databases
  - `load_schemas()` — infers table schemas (columns, types, primary keys, foreign keys) as Python dicts
  - `save_schemas()` — writes one YAML or JSON schema file per table to disk
  - `write_to_database()` — inserts generated DataFrames back into the database in FK-safe topological order
- Database integration examples in `examples/database_integration/`:
  - `example_load_schemas.py` — in-memory schema workflow (SQLite)
  - `example_save_schemas.py` — file-based schema workflow (SQLite)
  - `example_postgres.py` — full PostgreSQL end-to-end example
  - `healthcare_demo.db` — SQLite demo database with patient, provider, diagnosis, claim, payment, and adjudication tables
  - Pre-generated schema YAML files and sample output CSVs
- `tests/test_db_schema.py` — comprehensive test suite for `DatabaseSchemaLoader`
- `docs/deep_dive/database_integration.md` — full documentation covering supported databases, Option A/B workflows, type mapping, FK-safe insertion order, and API reference
- `scripts/pre_release_test.sh` — automated pre-release validation script
- `CLAUDE.md` — developer guidance file for Claude Code
- PostgreSQL (`psycopg2-binary`) and MySQL (`pymysql`) driver dependencies in `requirements.txt`
- `DatabaseSchemaLoader` exported from `syda/__init__.py`

### Changed
- Version bumped to `0.0.5`
- `README.md` updated with database integration overview and usage examples
- Database Integration page added to MkDocs navigation (`deep_dive/database_integration`)

## [0.0.3] - 2025-09-21

### Added
- Azure OpenAI provider support for enterprise deployments
- Advanced configuration with `extra_kwargs` parameter for all providers
- AI gateway integration support (LiteLLM, Portkey, Kong, and custom gateways)
- Comprehensive Azure OpenAI documentation and examples
- Enhanced model configuration guide with `extra_kwargs` reference
- Support for custom endpoints, authentication headers, and timeouts
- Enterprise-grade features for production deployments

### Changed
- Development status upgraded from Beta to Production/Stable
- Enhanced documentation with AI gateway integration examples
- Improved error handling and troubleshooting guidance
- Updated model configuration documentation with provider-specific examples

### Fixed
- Enhanced provider-specific parameter handling
- Better error messages for configuration issues


## [0.0.2] - 2025-08-23

### Added
- Support for Google Gemini Models

### Changed
- Documentation Fixes


## [0.0.1] - 2025-08-11

### Added
- Modern packaging with pyproject.toml
- Support for multiple AI providers (OpenAI, Anthropic Claude)
- Comprehensive schema formats (SQLAlchemy, YAML, JSON, Dict)
- Foreign key relationship handling with referential integrity
- Unstructured document generation with templates
- Custom generators for domain-specific data
- Multi-provider AI integration with consistent interface
- Automatic dependency resolution via topological sorting
