import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useRouteLoaderData } from "react-router";
import { HugeiconsIcon } from "@hugeicons/react";
import { Add01Icon, AiMagicIcon, Logout01Icon } from "@hugeicons/core-free-icons";
import { Database, Ellipsis, MessageSquareText, Moon, Pencil, Puzzle, Sun, Trash2 } from "lucide-react";

import { Alert, AlertDescription } from "~/components/ui/alert";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "~/components/ui/dialog";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "~/components/ui/dropdown-menu";
import { Input } from "~/components/ui/input";
import { Spinner } from "~/components/ui/spinner";
import { Button, buttonVariants } from "~/components/ui/button";
import { Separator } from "~/components/ui/separator";
import { useTheme } from "~/lib/theme-provider";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuAction,
  SidebarMenuItem,
  SidebarProvider,
  SidebarRail,
  SidebarTrigger,
} from "~/components/ui/sidebar";
import { SydaMark } from "~/components/studio/status";
import { extensionNav } from "~/lib/extensions";
import { CHAT_NAME_MAX, chatStarted, renameChat } from "~/lib/chats";
import type { SavedConversationSummary } from "~/lib/studio-types";
import type { StudioAccount } from "~/routes/studio-layout";
import { statusHint } from "~/lib/http-errors";

function RecentChat({ conversation, active, onDeleted }: {
  conversation: SavedConversationSummary;
  active: boolean;
  onDeleted: (id: string) => void;
}) {
  const [dialog, setDialog] = useState<"rename" | "delete">();
  // What the dialog shows; kept while it fades out.
  const [mode, setMode] = useState<"rename" | "delete">("rename");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const nameRef = useRef<HTMLInputElement>(null);
  const started = conversation.startedAt ? chatStarted(conversation.startedAt) : undefined;
  const label = started ? `${conversation.title} (${started})` : conversation.title;

  const open = (next: "rename" | "delete") => {
    setError(undefined);
    setName(conversation.title);
    setMode(next);
    setDialog(next);
  };
  const run = async (action: () => Promise<void>, fallback: string) => {
    setBusy(true);
    setError(undefined);
    try {
      await action();
      setDialog(undefined);
    } catch (actionError) {
      setError(actionError instanceof Error ? actionError.message : fallback);
    } finally {
      setBusy(false);
    }
  };
  const deleteChat = () => run(async () => {
    const response = await fetch(`/api/conversations/${conversation.id}`, { method: "DELETE" });
    if (!response.ok && response.status !== 404) {
      const body = await response.json().catch(() => undefined) as { detail?: string } | undefined;
      throw new Error(typeof body?.detail === "string" ? body.detail : `Could not delete chat. ${statusHint(response.status)}`);
    }
    onDeleted(conversation.id);
  }, "Could not delete chat. Please try again.");
  const rename = () => run(async () => {
    const title = name.trim();
    if (title !== conversation.title) await renameChat(conversation.id, title);
  }, "Could not rename chat. Please try again.");

  return <>
    <SidebarMenuItem>
      <SidebarMenuButton className={started && "h-auto min-h-9"} isActive={active} render={<Link to={`/app/${conversation.id}`} />} title={label} tooltip={label}>
        <MessageSquareText />
        <span className="min-w-0">
          <span className="block truncate">{conversation.title}</span>
          {started && <span className="block truncate text-xs font-normal text-sidebar-muted">{started}</span>}
        </span>
      </SidebarMenuButton>
      <DropdownMenu>
        <DropdownMenuTrigger render={<SidebarMenuAction showOnHover aria-label={`Options for chat: ${label}`} title="Rename or delete" />}>
          <Ellipsis />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-36">
          <DropdownMenuItem onClick={() => open("rename")}><Pencil />Rename</DropdownMenuItem>
          <DropdownMenuItem onClick={() => open("delete")} variant="destructive"><Trash2 />Delete</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </SidebarMenuItem>
    <Dialog open={Boolean(dialog)} onOpenChange={(next) => { if (!next && !busy) setDialog(undefined); }}>
      <DialogContent initialFocus={mode === "rename" ? nameRef : undefined} showCloseButton={!busy}>
        {mode === "rename" ? <form className="contents" onSubmit={(event) => { event.preventDefault(); if (name.trim() && !busy) void rename(); }}>
          <DialogHeader>
            <DialogTitle>Rename chat</DialogTitle>
            <DialogDescription>The new name also shows on its scenarios and runs.</DialogDescription>
          </DialogHeader>
          <Input aria-label="Chat name" maxLength={CHAT_NAME_MAX} onChange={(event) => setName(event.target.value)} onFocus={(event) => event.target.select()} ref={nameRef} value={name} />
          {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
          <DialogFooter>
            <Button disabled={busy} onClick={() => setDialog(undefined)} type="button" variant="outline">Cancel</Button>
            <Button disabled={busy || !name.trim()} type="submit">{busy && <Spinner data-icon="inline-start" />}{busy ? "Renaming…" : "Rename"}</Button>
          </DialogFooter>
        </form> : <>
          <DialogHeader>
            <DialogTitle>Delete chat?</DialogTitle>
            <DialogDescription>Delete “{label}”? Saved scenarios and datasets are kept.</DialogDescription>
          </DialogHeader>
          {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
          <DialogFooter>
            <Button variant="outline" disabled={busy} onClick={() => setDialog(undefined)}>Cancel</Button>
            <Button variant="destructive" disabled={busy} onClick={() => void deleteChat()}>
              {busy && <Spinner data-icon="inline-start" />}{busy ? "Deleting…" : "Delete chat"}
            </Button>
          </DialogFooter>
        </>}
      </DialogContent>
    </Dialog>
  </>;
}

export function AppShell({
  title,
  children,
  headerActions,
  onNewScenario,
}: {
  title: string;
  children: ReactNode;
  headerActions?: ReactNode;
  onNewScenario?: () => void;
}) {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const [recentConversations, setRecentConversations] = useState<SavedConversationSummary[]>([]);
  // The studio layout's loader has already checked the session on the server.
  const displayName = useRouteLoaderData<StudioAccount>("routes/studio-layout")?.displayName ?? "Account";
  const { resolvedTheme, toggleTheme } = useTheme();

  useEffect(() => {
    let active = true;
    const refresh = () => fetch("/api/conversations?limit=30")
      .then((response) => response.ok ? response.json() : [])
      .then((items) => { if (active) setRecentConversations(items); })
      .catch(() => {});
    void refresh();
    window.addEventListener("syda:conversations-changed", refresh);
    return () => { active = false; window.removeEventListener("syda:conversations-changed", refresh); };
  }, [pathname]);

  return (
    <SidebarProvider>
      <Sidebar collapsible="icon">
        <SidebarHeader className="gap-3 p-3">
          <Link className="flex h-8 items-center gap-2 px-1" to="/app" aria-label="Syda workspace">
            <SydaMark className="text-sidebar-primary" />
            <span className="font-heading text-lg font-bold tracking-[-0.03em] group-data-[collapsible=icon]:hidden">Syda</span>
          </Link>
          {onNewScenario ? (
            <Button className="w-full border-sidebar-primary bg-sidebar-primary text-sidebar-primary-foreground hover:bg-sidebar-primary/85 group-data-[collapsible=icon]:px-0" onClick={onNewScenario}>
              <HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} /><span className="group-data-[collapsible=icon]:hidden">New scenario</span>
            </Button>
          ) : (
            <Link className={buttonVariants({ className: "w-full border-sidebar-primary! bg-sidebar-primary! text-sidebar-primary-foreground! hover:bg-sidebar-primary/85! group-data-[collapsible=icon]:px-0" })} to="/app">
              <HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} /><span className="group-data-[collapsible=icon]:hidden">New scenario</span>
            </Link>
          )}
        </SidebarHeader>

        <SidebarContent>
          {/* What you work on sits at the top; Connections, theme and log out stay in the footer. */}
          <SidebarGroup>
            <SidebarGroupContent><SidebarMenu>
              <SidebarMenuItem><SidebarMenuButton isActive={["/scenarios", "/history", "/runs"].some((path) => pathname === path || pathname.startsWith(`${path}/`))} render={<Link to="/scenarios" />} tooltip="Scenarios"><HugeiconsIcon icon={AiMagicIcon} strokeWidth={2} /><span>Scenarios</span></SidebarMenuButton></SidebarMenuItem>
            </SidebarMenu></SidebarGroupContent>
          </SidebarGroup>
          <SidebarGroup>
            <SidebarGroupLabel>Recent chats</SidebarGroupLabel>
            <SidebarGroupContent>
              {recentConversations.length > 0 ? (
                <SidebarMenu>
                  {recentConversations.map((conversation) => <RecentChat
                    key={conversation.id}
                    conversation={conversation}
                    active={pathname === `/app/${conversation.id}`}
                    onDeleted={(id) => {
                      setRecentConversations((current) => current.filter((item) => item.id !== id));
                      if (pathname === `/app/${id}`) {
                        if (onNewScenario) onNewScenario();
                        else navigate("/app", { replace: true });
                      }
                      window.dispatchEvent(new Event("syda:conversations-changed"));
                    }}
                  />)}
                </SidebarMenu>
              ) : (
                <p className="px-2 py-1 text-xs text-sidebar-muted group-data-[collapsible=icon]:hidden">Your chats will appear here.</p>
              )}
            </SidebarGroupContent>
          </SidebarGroup>
        </SidebarContent>

        <SidebarFooter className="border-t border-sidebar-border p-1">
          <SidebarGroup className="p-1">
            <SidebarGroupContent><SidebarMenu>
              <SidebarMenuItem><SidebarMenuButton isActive={pathname === "/connections" || pathname === "/settings"} render={<Link to="/connections" />} tooltip="Connections and settings"><Database /><span>Connections &amp; settings</span></SidebarMenuButton></SidebarMenuItem>
              {extensionNav.map(({ to, label, icon: Icon }) => <SidebarMenuItem key={to}><SidebarMenuButton isActive={pathname === to || pathname.startsWith(`${to}/`)} render={<Link to={to} />} tooltip={label}>{Icon ? <Icon /> : <Puzzle />}<span>{label}</span></SidebarMenuButton></SidebarMenuItem>)}
              <SidebarMenuItem><SidebarMenuButton onClick={toggleTheme} tooltip={resolvedTheme === "dark" ? "Switch to light mode" : "Switch to dark mode"}>{resolvedTheme === "dark" ? <Sun /> : <Moon />}<span>{resolvedTheme === "dark" ? "Light mode" : "Dark mode"}</span></SidebarMenuButton></SidebarMenuItem>
              <SidebarMenuItem><SidebarMenuButton onClick={async () => { await fetch("/api/auth/cookie/logout", { method: "POST" }); navigate("/", { replace: true }); }} tooltip={`Log out ${displayName}`}><HugeiconsIcon icon={Logout01Icon} strokeWidth={2} /><span>Log out</span></SidebarMenuButton></SidebarMenuItem>
            </SidebarMenu></SidebarGroupContent>
          </SidebarGroup>
        </SidebarFooter>
        <SidebarRail />
      </Sidebar>

      <SidebarInset className="h-svh overflow-hidden">
        {/* On narrow screens the actions wrap under the title instead of pushing it (and themselves) off screen. */}
        <header className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b px-4 py-2">
          <div className="flex min-w-0 flex-1 basis-48 items-center gap-2">
            <SidebarTrigger />
            <Separator className="h-4" orientation="vertical" />
            <h1 className="min-w-0 truncate text-base font-semibold">{title}</h1>
          </div>
          {headerActions && <div className="flex max-w-full flex-wrap items-center justify-end gap-2">{headerActions}</div>}
        </header>
        {children}
      </SidebarInset>
    </SidebarProvider>
  );
}
