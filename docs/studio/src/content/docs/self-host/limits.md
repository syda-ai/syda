---
title: Limits
description: Set how many runs, rows and chat messages each Syda Studio account may use, and what people see when they reach a limit.
---

Per-account limits keep one person from filling the server's queue or running up costs. They go in `platform/.env`. Set a limit to `0` to turn it off. Studio reads them on every request, but with Docker Compose you still run `docker compose up -d` after changing `.env` so the containers get the new values.

| Variable | Default | What it limits |
| :--- | :--- | :--- |
| `SYDA_MAX_ACTIVE_JOBS_PER_USER` | `2` | Runs an account has queued or running at once. |
| `SYDA_MAX_JOBS_PER_DAY` | `100` | Runs an account may start in any 24 hours. |
| `SYDA_MAX_ROWS_PER_JOB` | `1000000` | Rows one run may plan, across all its tables. |
| `SYDA_CHAT_REQUESTS_PER_MINUTE` | `30` | Chat requests an account may send per minute. |

## What people see

When a request goes over a limit, Studio refuses it (HTTP 429) and shows the reason where the person acted:

| Limit | Message |
| :--- | :--- |
| Active runs | "You already have 2 runs in progress, the most this server allows at once. Wait for one to finish or cancel it, then try again." |
| Runs per day | "You've started 100 runs in the last 24 hours, the most this server allows. Try again later." |
| Rows per run | "This run would create 1,250,000 rows; this server allows up to 1,000,000 per run. Lower the scenario instances or rows per instance." |
| Chat requests | "You're sending messages faster than this server allows (30 a minute). Wait a moment and try again." |

The row count is worked out from the plan before anything is generated, so a run over the limit never starts. Previews from the scenario editor count as runs too.

## Things to know

- The chat limit is counted per API process. With one backend container, that is per server.
- Requests that use the chat limit include sending a message, attaching a template and turning a check written in words into a check.
- Other limits are fixed: chat attachments up to 100 KB (CSV, JSON, TXT) or 8 MB (document templates), pasted DDL up to 2 MB, and re-testing runs of up to 500,000 rows.
- [Extensions](../../extend/extensions/) can add their own rules, for example a monthly quota, by refusing a run before it is queued.

## Limits that aren't per account

- **Sign-in codes**: `SYDA_SIGN_IN_CODES_PER_HOUR` (default 200) caps the emails the whole server sends in an hour. Each address also gets at most one code every 30 seconds and 5 an hour. See [Sign-in and accounts](../sign-in/#email-codes-in-detail).
- **Throughput**: one worker generates `GENERATION_CONCURRENCY` runs at a time (default 1); other runs wait as **Queued**. See [Configuration](../configuration/#generation-tuning).
- **AI provider limits**: your provider's own rate limits and quotas still apply. A run the provider refuses fails with the provider's reason.
