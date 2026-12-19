import { useState } from "react";
import { Link } from "react-router";
import { ChevronDown } from "lucide-react";

import { loadProfileSchema, useLiveProfiles, type SchemaSource } from "~/components/studio/live-connections";
import { buttonVariants } from "~/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "~/components/ui/dropdown-menu";
import { Spinner } from "~/components/ui/spinner";

/**
 * Picks a saved database connection for the chat. Its table structure (never its rows)
 * is read with the saved password and sent with the next messages as schema context.
 */
export function DatabaseMenu({ disabled = false, label = "Database", side = "top", onSchema, onError }: {
  disabled?: boolean;
  label?: string;
  side?: "top" | "bottom";
  onSchema: (source: SchemaSource) => void;
  onError: (message: string) => void;
}) {
  const { profiles, loaded } = useLiveProfiles();
  const [reading, setReading] = useState(false);

  const choose = async (id: string) => {
    setReading(true); onError("");
    try { onSchema(await loadProfileSchema(id)); }
    catch (cause) { onError(cause instanceof Error ? cause.message : "Could not read this database's tables. Please retry."); }
    finally { setReading(false); }
  };

  return <DropdownMenu>
    <DropdownMenuTrigger
      aria-label={label === "Database" ? "Use tables from a saved database connection" : undefined}
      className={buttonVariants({ size: "sm", variant: "outline", className: "gap-1.5" })}
      disabled={disabled || reading}
    >
      {reading ? <Spinner /> : null}<span>{reading ? "Reading tables…" : label}</span><ChevronDown aria-hidden className="size-4 shrink-0" />
    </DropdownMenuTrigger>
    <DropdownMenuContent align="start" className="max-h-96 w-72 rounded-lg border p-1" side={side}>
      <DropdownMenuGroup>
        <DropdownMenuLabel className="font-semibold text-foreground">Use tables from</DropdownMenuLabel>
        {profiles.map(p => <DropdownMenuItem key={p.id} className="flex-col items-start gap-0 rounded-md" disabled={!p.hasPassword} onClick={() => void choose(p.id)}>
          <span className="w-full truncate text-[13px] font-medium">{p.name}</span>
          <span className="w-full truncate text-xs text-muted-foreground">{p.hasPassword ? `${p.dialect} · ${p.host}/${p.database}` : "Password needed: edit it on Connections"}</span>
        </DropdownMenuItem>)}
        {loaded && !profiles.length && <p className="px-2 py-1.5 text-xs text-muted-foreground">No saved connections yet.</p>}
      </DropdownMenuGroup>
      <DropdownMenuSeparator />
      <DropdownMenuItem className="rounded-md text-[13px] font-semibold text-link" render={<Link to="/connections" />}>{profiles.length ? "Manage connections" : "Add a connection"}</DropdownMenuItem>
    </DropdownMenuContent>
  </DropdownMenu>;
}
