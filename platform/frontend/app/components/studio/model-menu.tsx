import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router";
import { ChevronDown } from "lucide-react";

import type { WorkspaceSettings } from "~/components/studio/ai-providers";
import { buttonVariants } from "~/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "~/components/ui/dropdown-menu";
import { Spinner } from "~/components/ui/spinner";
import { statusHint } from "~/lib/http-errors";

const OFFLINE = "offline";
type ModelList = { models: string[]; loading: boolean; failed?: boolean };

async function send(url: string, method: string, body?: unknown) {
  const response = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : undefined, body: body ? JSON.stringify(body) : undefined });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : `Request failed. ${statusHint(response.status)}`);
  return payload;
}

/**
 * Chooses the provider and model for chats and runs, like a model menu in a chat app.
 * The choice is saved to the account, so new chats keep it.
 */
export function ModelMenu({ disabled = false, onError }: { disabled?: boolean; onError: (message: string) => void }) {
  const [settings, setSettings] = useState<WorkspaceSettings>();
  const [lists, setLists] = useState<Record<string, ModelList>>({});
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let active = true;
    fetch("/api/settings").then((response) => (response.ok ? response.json() : undefined)).then((body) => { if (active && body) setSettings(body); }).catch(() => {});
    return () => { active = false; };
  }, []);

  const connected = settings?.providers.filter((provider) => provider.configured) ?? [];

  // Model lists come from each provider, so they load only when the menu opens.
  const loadLists = useCallback(() => {
    for (const provider of connected) {
      if (lists[provider.id] && !lists[provider.id].failed) continue;
      setLists((current) => ({ ...current, [provider.id]: { models: [], loading: true } }));
      send(`/api/settings/models/${provider.id}`, "GET")
        .then((body) => setLists((current) => ({ ...current, [provider.id]: { models: body.listed ? body.models : [], loading: false } })))
        .catch(() => setLists((current) => ({ ...current, [provider.id]: { models: [], loading: false, failed: true } })));
    }
  }, [connected, lists]);

  if (!settings) return null;
  if (connected.length === 0) {
    return <Link className={buttonVariants({ size: "sm", variant: "outline" })} to="/connections">Connect a model</Link>;
  }

  const activeId = settings.activeProvider;
  const active = settings.providers.find((provider) => provider.id === activeId);
  const value = activeId === OFFLINE ? OFFLINE : `${activeId}::${settings.activeModel}`;
  const label = activeId === OFFLINE ? "Offline" : settings.activeModel || active?.name || "Choose model";

  const choose = async (next: string) => {
    if (next === value) return;
    onError("");
    setSaving(true);
    try {
      if (next === OFFLINE) {
        setSettings(await send("/api/settings", "PUT", { provider: OFFLINE }));
      } else {
        const [providerId, ...rest] = next.split("::");
        const model = rest.join("::");
        const provider = settings.providers.find((item) => item.id === providerId);
        if (provider && model !== provider.model) await send(`/api/settings/models/${providerId}`, "PUT", { model });
        setSettings(await send("/api/settings", "PUT", { provider: providerId }));
      }
    } catch (chooseError) {
      onError(chooseError instanceof Error ? chooseError.message : "Could not switch the model.");
    } finally {
      setSaving(false);
    }
  };

  return <DropdownMenu onOpenChange={(open) => { if (open) loadLists(); }}>
    <DropdownMenuTrigger
      aria-label={`Model: ${active ? `${active.name} ${settings.activeModel}` : label}. Change model`}
      className={buttonVariants({ size: "sm", variant: "secondary", className: "max-w-[min(18rem,60vw)] gap-1.5 font-mono font-medium" })}
      disabled={disabled || saving}
    >
      {saving ? <Spinner /> : null}<span className="truncate">{label}</span><ChevronDown aria-hidden className="size-4 shrink-0" />
    </DropdownMenuTrigger>
    <DropdownMenuContent align="start" className="max-h-96 w-72 rounded-lg border p-1" side="top">
      <DropdownMenuRadioGroup onValueChange={(next) => void choose(String(next))} value={value}>
        {connected.map((provider) => {
          const list = lists[provider.id];
          const models = Array.from(new Set([provider.model, ...(list?.models ?? [])].filter(Boolean)));
          return <DropdownMenuGroup key={provider.id}>
            <DropdownMenuLabel className="flex items-center gap-2 font-semibold text-foreground">{provider.name}{list?.loading && <Spinner className="size-3" />}</DropdownMenuLabel>
            {models.map((model) => <DropdownMenuRadioItem closeOnClick className="rounded-md font-mono text-[13px]" key={model} value={`${provider.id}::${model}`}>{model}</DropdownMenuRadioItem>)}
            {list?.failed && <p className="px-2 pb-1 text-xs text-muted-foreground">Couldn't load more models.</p>}
          </DropdownMenuGroup>;
        })}
        <DropdownMenuSeparator />
        <DropdownMenuRadioItem closeOnClick className="rounded-md text-[13px]" value={OFFLINE}>Offline · no AI model</DropdownMenuRadioItem>
      </DropdownMenuRadioGroup>
      <DropdownMenuSeparator />
      <DropdownMenuItem className="rounded-md text-[13px] font-semibold text-link" render={<Link to="/connections" />}>Manage AI providers</DropdownMenuItem>
    </DropdownMenuContent>
  </DropdownMenu>;
}
