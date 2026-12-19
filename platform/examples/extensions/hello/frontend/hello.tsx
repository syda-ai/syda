import { useEffect, useState } from "react";

import { AppShell } from "~/components/studio/app-shell";
import { StatusMessage } from "~/components/studio/status";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "~/components/ui/card";

export function meta() {
  return [{ title: "Hello — Syda" }];
}

export default function Hello() {
  const [summary, setSummary] = useState<{ message: string; finishedRuns: number }>();
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/api/hello")
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error(`Request failed (${response.status}).`))))
      .then(setSummary)
      .catch((reason: Error) => setError(reason.message));
  }, []);

  return <AppShell title="Hello">
    <main className="min-h-0 flex-1 overflow-y-auto px-5 py-6 sm:px-8">
      <Card className="mx-auto max-w-3xl">
        <CardHeader>
          <CardTitle>{summary?.message ?? "Hello"}</CardTitle>
          <CardDescription>This page comes from the example extension.</CardDescription>
        </CardHeader>
        <CardContent>
          {error ? <StatusMessage tone="destructive">{error}</StatusMessage> : <p>Finished runs since the extension was installed: <span className="font-mono">{summary?.finishedRuns ?? "…"}</span></p>}
        </CardContent>
      </Card>
    </main>
  </AppShell>;
}
