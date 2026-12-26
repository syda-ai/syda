import { defineConfig } from "astro/config";
import { sydaDocs } from "../shared/config.mjs";

export default defineConfig(
  sydaDocs({
    site: "https://docs.studio.syda.ai",
    title: "Syda Studio",
    description: "Design, test and generate realistic synthetic datasets by chatting with an AI agent. Self-hosted.",
    editDir: "studio/src/content/docs",
    other: { label: "Python library", url: "https://python.syda.ai/", combinedPath: "/python/" },
    sidebar: [
      { label: "Start here", items: ["quickstart", "first-dataset", "concepts"] },
      {
        label: "Use Studio",
        items: [
          "use/chat", "use/scenario-editor", "use/tests", "use/runs", "use/documents",
          "use/ready-made-values", "use/connections", "use/from-your-database",
        ],
      },
      {
        label: "Self-host",
        items: [
          "self-host/install", "self-host/configuration", "self-host/sign-in", "self-host/limits",
          "self-host/backups-and-upgrades", "self-host/security", "self-host/troubleshooting",
        ],
      },
      { label: "Extend", items: ["extend/extensions", "extend/api"] },
    ],
  }),
);
