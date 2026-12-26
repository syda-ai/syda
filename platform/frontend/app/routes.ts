import { existsSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { type RouteConfig, type RouteConfigEntry, index, layout, route } from "@react-router/dev/routes";

/** A page an extension adds; see platform/EXTENSIONS.md. */
export type ExtensionRoute = {
  path: string;
  /** Page module, relative to the extension folder. */
  file: string;
  /** Show the page inside the Studio sidebar layout (signed-in users). Default true. */
  studio?: boolean;
};

// Pages from app/extensions/<name>/routes.ts, read when Studio is built.
const extensionsDir = join(import.meta.dirname, "extensions");
const studioPages: RouteConfigEntry[] = [];
const otherPages: RouteConfigEntry[] = [];
for (const name of existsSync(extensionsDir) ? readdirSync(extensionsDir).sort() : []) {
  if (!existsSync(join(extensionsDir, name, "routes.ts"))) continue;
  const pages: ExtensionRoute[] = (await import(`./extensions/${name}/routes.ts`)).default;
  for (const page of pages) {
    const entry = route(page.path, `extensions/${name}/${page.file}`, { id: `extensions/${name}/${page.path}` });
    (page.studio === false ? otherPages : studioPages).push(entry);
  }
}

export default [
  index("routes/landing.tsx"),
  route("ui-preview", "routes/ui-preview.tsx"),
  route("login", "routes/login.tsx"),
  route("register", "routes/register.tsx"),
  layout("routes/studio-layout.tsx", [
    route("app", "routes/home.tsx"),
    route("app/:conversationId", "routes/chat.tsx"),
    route("scenarios", "routes/scenarios.tsx"),
    route("scenarios/:scenarioId", "routes/scenario-editor.tsx"),
    route("connections", "routes/connections.tsx"),
    route("history", "routes/history.tsx"),
    route("runs/:jobId", "routes/run-detail.tsx"),
    route("settings", "routes/settings.tsx"),
    ...studioPages,
  ]),
  ...otherPages,
  route("api/*", "routes/api.ts"),
] satisfies RouteConfig;
