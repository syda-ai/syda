import { type RouteConfig, index, layout, route } from "@react-router/dev/routes";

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
  ]),
  route("api/*", "routes/api.ts"),
] satisfies RouteConfig;
