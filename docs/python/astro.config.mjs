import { defineConfig } from "astro/config";
import { sydaDocs } from "../shared/config.mjs";

export default defineConfig(
  sydaDocs({
    site: "https://docs.syda.ai",
    title: "Syda for Python",
    description: "Generate realistic, connected synthetic data and documents from Python with AI models.",
    editDir: "python/src/content/docs",
    other: { label: "Syda Studio", url: "https://docs.syda.ai/studio/", combinedPath: "/studio/" },
    // Pages of the old MkDocs site, so links and search results keep working.
    redirects: {
      "/scenario-engine/": "/guides/scenarios/",
      "/mcp/": "/reference/mcp-server/",
      "/deep_dive/structured_data/": "/guides/schemas/",
      "/deep_dive/foreign_keys/": "/guides/relationships/",
      "/deep_dive/unstructured_documents/": "/guides/documents/",
      "/deep_dive/custom_generators/": "/guides/custom-generators/",
      "/deep_dive/ready_made_generators/": "/guides/ready-made-values/",
      "/deep_dive/combined_data/": "/guides/tables-and-documents/",
      "/deep_dive/large_dataset/": "/guides/large-datasets/",
      "/deep_dive/model_configuration/": "/guides/models/",
      "/deep_dive/output_options/": "/guides/output/",
      "/deep_dive/database_integration/": "/guides/databases/",
      "/deep_dive/cli/": "/reference/cli/",
      "/schema_reference/field_types/": "/reference/field-types/",
      "/schema_reference/special_field_types/": "/reference/special-field-types/",
      "/schema_reference/foreign_keys/": "/reference/foreign-keys/",
      "/examples/model_selection/anthropic/": "/guides/models/",
      "/examples/model_selection/openai/": "/guides/models/",
      "/examples/model_selection/azureopenai/": "/guides/models/",
      "/examples/model_selection/gemini/": "/guides/models/",
      "/examples/model_selection/grok/": "/guides/models/",
      "/examples/model_selection/openai_compatible/": "/guides/models/",
      "/examples/structured_only/dict_schemas/": "/guides/schemas/",
      "/examples/structured_only/yaml_schemas/": "/guides/schemas/",
      "/examples/structured_only/json_schemas/": "/guides/schemas/",
      "/examples/structured_only/sqlalchemy_models/": "/examples/from-sqlalchemy/",
      "/examples/structured_and_unstructured_mixed/yaml_schemas/": "/guides/tables-and-documents/",
      "/examples/structured_and_unstructured_mixed/sqlalchemy_models/": "/guides/tables-and-documents/",
      "/examples/database_integration/sqlite_load_schemas/": "/guides/databases/",
      "/examples/database_integration/sqlite_save_schemas/": "/guides/databases/",
      "/examples/database_integration/postgresql/": "/guides/databases/",
      "/examples/miscellaneous/": "/examples/more/",
    },
    sidebar: [
      { label: "Start here", items: ["install", "quickstart", "how-it-works"] },
      {
        label: "Guides",
        items: [
          "guides/schemas", "guides/relationships", "guides/documents", "guides/tables-and-documents",
          "guides/scenarios", "guides/ready-made-values", "guides/custom-generators", "guides/large-datasets",
          "guides/output", "guides/databases", "guides/models",
        ],
      },
      {
        label: "Reference",
        items: [
          "reference/field-types", "reference/special-field-types", "reference/foreign-keys",
          "reference/scenario-format", "reference/python-api", "reference/cli", "reference/mcp-server",
        ],
      },
      { label: "Examples", items: ["examples/healthcare-claims", "examples/online-shop", "examples/from-sqlalchemy", "examples/more"] },
      { label: "Changelog", link: "/changelog/" },
    ],
  }),
);
