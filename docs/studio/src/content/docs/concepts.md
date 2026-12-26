---
title: Concepts
description: The words Syda Studio uses, in plain language. Scenarios, instances, workflow, paths, rules, checks, runs, documents, ready-made values and connections.
---

Studio uses a handful of words everywhere. Learn them once and the rest of the docs read easily.

## Scenario

A **scenario** is the plan for a dataset. It says which tables to make, how their rows link, which outcomes happen and how often, and what the finished data must pass. The chat drafts a scenario from your description, and you can change it by asking or in the [scenario editor](../use/scenario-editor/).

Scenarios save themselves as the chat drafts them. They are listed under **Scenarios**, grouped by the chat that made them. One chat can hold several scenarios.

## Instance

An **instance** is one complete story in your data: one patient with their visits and claims, or one customer with their orders and payments. You choose how many instances to make. Studio calls them by your data's own name, so the editor asks "How many members?" or "How many customers?".

One instance usually creates rows in several tables.

## Tables and columns

Each scenario has **tables** (the editor's **Schema** tab), and each table has **columns** (called fields in the editor) with a type such as text, integer, date or email. A column can point at a row of another table. That link is a **foreign key**, and Studio makes sure every link points at a row that exists.

## Workflow

The **workflow** is the order in which an instance's records happen: Patient, then Policy, then Claim, then Payment. Later steps can have several rows per instance, for example "claim lines: 1 to 5 per claim". Dates follow the workflow, so a payment comes after its claim.

A **shared table** is a table every instance picks from instead of owning: products, plans, doctors, stores. It is made once for the whole dataset.

## Paths

A **path** is one outcome an instance can take, with its share of instances. For example, 85% of claims take the `approved` path and 15% take the `denied` path. A path can skip workflow steps (denied claims have no payment) and set values (the claim's status is `denied`). With no paths, every instance goes through the whole workflow.

## Rules

**Rules** are sentences the AI follows while it writes the data, such as "the payment date is within 30 days of approval". Rules guide the AI; they are not tested by themselves. To test a rule on every row, add it as a check.

## Tests and checks

After every run, Studio **tests** the data. There are two kinds:

- **Built-in tests** run on every dataset: links between tables, the scenario mix, column settings, dates and statuses in order, and more.
- **Checks** are your own rules that can be tested on every row: "coverage ends after it starts", "the order total is the sum of its items".

Each built-in test is set to **Must pass**, **Report** or **Off**. Each of your checks is **Must pass** or **Report**, and you can turn all your checks off at once. A failed must-pass test marks the run **Failed**; a failed report-only test marks it **Needs review**. Studio keeps the files either way. See [Tests and checks](../use/tests/).

## Run

A **run** is one generation of a scenario. It has a status (Queued, Generating, Checking, then Complete, Needs review, Failed or Cancelled), the generated tables, any documents, and an evaluation report. Runs are listed on the scenario's **Runs** tab and under **All runs**. See [Runs and results](../use/runs/).

A **preview** is a small run of up to 5 instances, made from the scenario editor to look at real rows before the full run. Previews are not added to the run history.

## Documents

A **document table** turns each row of another table into a PDF or HTML file: an invoice per order, a letter per claim, a clinical note per visit. Pick a built-in layout or upload your own template. See [Documents](../use/documents/).

## Ready-made values

Some columns are hard for an AI to fill well at scale: addresses that are real places, emails that match names, valid diagnosis codes. **Ready-made values** fill them from bundled reference data instead. You choose one for a column in **Values from**. See [Ready-made values](../use/ready-made-values/).

## Connections

**Connections** are the outside services Studio talks to: the **AI models** that draft scenarios and write data, and **databases** whose structure you can start from and that you can export data to. Each account has its own connections. See [Connections](../use/connections/).

## Workspace

Each account is its own **workspace**. Scenarios, chats, runs, downloads, connections and keys are only visible to the account that made them.
