import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { HugeiconsIcon } from "@hugeicons/react";
import { AiMagicIcon, ArrowLeft01Icon } from "@hugeicons/core-free-icons";

import { Alert, AlertDescription, AlertTitle } from "~/components/ui/alert";
import { Button, buttonVariants } from "~/components/ui/button";
import { Field, FieldDescription, FieldGroup, FieldLabel } from "~/components/ui/field";
import { Input } from "~/components/ui/input";
import { Spinner } from "~/components/ui/spinner";
import { ThemeToggle } from "~/components/ui/theme-toggle";
import { authErrorMessage } from "~/lib/auth-errors";
import { DEFAULT_POLICY, type SignInPolicy } from "~/lib/sign-in-policy";

async function responseError(response: Response, fallback: string, action: "login" | "register" = "login") {
  const result = await response.json().catch(() => ({}));
  return authErrorMessage(response.status, result.detail, fallback, action);
}

const RESEND_SECONDS = 30;

function useDestination() {
  const location = useLocation();
  const search = new URLSearchParams(location.search);
  const nextPath = search.get("next");
  return { search, destination: nextPath?.startsWith("/") && !nextPath.startsWith("//") ? nextPath : "/app" };
}

// The server renders the first form before the page's scripts load. Its inputs
// are uncontrolled so text typed in that window survives hydration, and submit
// stays disabled until the handlers can take over.
function useHydrated() {
  const [hydrated, setHydrated] = useState(false);
  useEffect(() => setHydrated(true), []);
  return hydrated;
}

function ErrorAlert({ error }: { error?: string }) {
  return error ? <Alert className="mb-5" variant="destructive"><AlertTitle>Could not continue</AlertTitle><AlertDescription>{error}</AlertDescription></Alert> : null;
}

function Heading({ eyebrow, title, children }: { eyebrow: string; title: string; children: ReactNode }) {
  return <div className="mb-7 flex flex-col gap-2">
    <p className="text-xs font-medium uppercase tracking-[0.16em] text-primary">{eyebrow}</p>
    <h2 className="text-3xl font-semibold tracking-[-0.04em]">{title}</h2>
    <p className="text-sm leading-6 text-muted-foreground">{children}</p>
  </div>;
}

type CodeStep = "email" | "code" | "details";

// The emailed link may be opened in a new tab, so the invite and the page to
// return to are kept for a while in this browser. Storage can be unavailable;
// the link then still signs in, and the invite can be typed.
const PENDING_KEY = "syda.emailSignIn";
const PENDING_MS = 30 * 60 * 1000;
type Pending = { email: string; invite?: string; next?: string; at: number };

function rememberPending(pending: Pending) {
  try { window.localStorage.setItem(PENDING_KEY, JSON.stringify(pending)); } catch { /* storage unavailable */ }
}

function recallPending(email: string): Pending | undefined {
  try {
    const pending = JSON.parse(window.localStorage.getItem(PENDING_KEY) ?? "null") as Pending | null;
    return pending && pending.email === email && Date.now() - pending.at < PENDING_MS ? pending : undefined;
  } catch {
    return undefined;
  }
}

function forgetPending() {
  try { window.localStorage.removeItem(PENDING_KEY); } catch { /* storage unavailable */ }
}

function safePath(path?: string | null) {
  return path?.startsWith("/") && !path.startsWith("//") ? path : undefined;
}

function EmailCodeForm({ mode, policy, onUsePassword }: { mode: "login" | "register"; policy: SignInPolicy; onUsePassword?: () => void }) {
  const navigate = useNavigate();
  const hydrated = useHydrated();
  const { search, destination } = useDestination();
  const [step, setStep] = useState<CodeStep>("email");
  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");
  const [needsInvite, setNeedsInvite] = useState(policy.registrationMode === "invite");
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [resendIn, setResendIn] = useState(0);
  const [fromLink, setFromLink] = useState(false);
  const [pending, setPending] = useState<Pending>();
  const codeInput = useRef<HTMLInputElement>(null);
  const lastTried = useRef("");

  // A link from the email carries the address and code after "#". Fill them in
  // and wait for a click rather than signing in on load: mail scanners open
  // links too, and would otherwise use the code up.
  useEffect(() => {
    const fragment = new URLSearchParams(window.location.hash.slice(1));
    const linkEmail = (fragment.get("email") ?? "").trim().toLowerCase();
    const linkCode = (fragment.get("code") ?? "").replace(/\D/g, "");
    if (!linkEmail.includes("@") || linkCode.length !== 6) return;
    window.history.replaceState(window.history.state, "", window.location.pathname + window.location.search);
    setEmail(linkEmail);
    setCode(linkCode);
    lastTried.current = linkCode;
    setPending(recallPending(linkEmail));
    setFromLink(true);
    setStep("code");
  }, []);

  useEffect(() => {
    if (resendIn <= 0) return;
    const timer = setTimeout(() => setResendIn((seconds) => seconds - 1), 1000);
    return () => clearTimeout(timer);
  }, [resendIn]);
  useEffect(() => { if (step === "code" && !fromLink) codeInput.current?.focus(); }, [step, fromLink]);

  async function sendCode(address: string) {
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      const response = await fetch("/api/auth/email-code/request", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: address }),
      });
      const tooSoon = response.status === 429 && (await response.clone().json().catch(() => ({}))).detail === "EMAIL_CODE_TOO_SOON";
      if (!response.ok && !tooSoon) throw new Error(await responseError(response, "Could not send a code. Try again."));
      rememberPending({ email: address, invite: search.get("invite") ?? undefined, next: safePath(search.get("next")), at: Date.now() });
      setEmail(address);
      setCode("");
      setFromLink(false);
      lastTried.current = "";
      setStep("code");
      setResendIn(tooSoon ? Number(response.headers.get("Retry-After") ?? RESEND_SECONDS) : RESEND_SECONDS);
      setNotice(tooSoon ? "A code was sent a moment ago. Use that one, or wait to send a new one." : undefined);
    } catch (sendError) {
      setError(sendError instanceof Error ? sendError.message : "Could not send a code. Try again.");
    } finally {
      setBusy(false);
    }
  }

  async function verify(value: string, details?: { display_name: string; invite_code?: string }) {
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      const response = await fetch("/api/auth/email-code/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, code: value, ...details }),
      });
      if (response.status === 409) {
        const body = await response.json().catch(() => ({}));
        setNeedsInvite(Boolean(body.detail?.invite));
        setStep("details");
        return;
      }
      if (!response.ok) throw new Error(await responseError(response, "Could not sign you in.", details ? "register" : "login"));
      forgetPending();
      navigate(safePath(search.get("next")) ?? pending?.next ?? destination, { replace: true });
    } catch (verifyError) {
      setError(verifyError instanceof Error ? verifyError.message : "Could not sign you in.");
    } finally {
      setBusy(false);
    }
  }

  function onCodeChange(value: string) {
    const digits = value.replace(/\D/g, "").slice(0, 6);
    setCode(digits);
    // A pasted or autofilled code goes straight in; each code is tried once automatically.
    if (digits.length === 6 && !busy && lastTried.current !== digits) {
      lastTried.current = digits;
      void verify(digits);
    }
  }

  const closed = policy.registrationMode === "closed";
  const isRegister = mode === "register";

  if (step === "email") {
    return <div key="email">
      <Heading eyebrow={isRegister ? "Get started" : "Welcome"} title={isRegister ? "Create your account" : "Log in to Syda"}>
        {closed && isRegister
          ? "This server isn't taking new accounts. If you already have one, enter its email to get a sign-in code."
          : "Enter your email and we'll send you a 6-digit code. No password needed."}
      </Heading>
      {!policy.emailReady && <Alert className="mb-5"><AlertTitle>Email isn't set up</AlertTitle><AlertDescription>This server can't send sign-in codes yet. Ask its administrator to set up email.</AlertDescription></Alert>}
      <ErrorAlert error={error} />
      <form className="flex flex-col gap-5" method="post" onSubmit={(event: FormEvent<HTMLFormElement>) => {
        event.preventDefault();
        const value = String(new FormData(event.currentTarget).get("email") ?? "").trim().toLowerCase();
        if (value) void sendCode(value);
      }}>
        <FieldGroup>
          <Field>
            <FieldLabel htmlFor="email">Email</FieldLabel>
            <Input autoComplete="email" defaultValue={email || undefined} id="email" name="email" placeholder="you@example.com" required type="email" />
          </Field>
        </FieldGroup>
        <Button className="w-full" disabled={busy || !hydrated} size="lg" type="submit">
          {busy ? <><Spinner data-icon="inline-start" /> Sending code…</> : "Email me a code"}
        </Button>
      </form>
      {onUsePassword && <Button className="mt-3 w-full" onClick={onUsePassword} type="button" variant="ghost">Use a password instead</Button>}
      <p className="mt-6 text-center text-sm text-muted-foreground">
        {closed ? "Only existing accounts can sign in here." : "New here? The same code sets up your account."}
        {isRegister && <> <Link className="font-medium text-primary underline-offset-4 hover:underline" to={`/login${search.toString() ? `?${search}` : ""}`}>Log in</Link></>}
      </p>
    </div>;
  }

  if (step === "details") {
    return <div key="details">
      <Heading eyebrow="One more step" title="Set up your account">
        {needsInvite ? "This server is invite-only. Add your name and the invite code you were given." : "Add the name to show in your workspace."}
      </Heading>
      <ErrorAlert error={error} />
      <form className="flex flex-col gap-5" onSubmit={(event: FormEvent<HTMLFormElement>) => {
        event.preventDefault();
        const form = new FormData(event.currentTarget);
        const name = String(form.get("name") ?? "").trim();
        const invite = String(form.get("invite_code") ?? "").trim();
        void verify(code, { display_name: name, ...(needsInvite ? { invite_code: invite } : {}) });
      }}>
        <FieldGroup>
          <Field>
            <FieldLabel htmlFor="display-name">Name</FieldLabel>
            <Input autoComplete="name" autoFocus id="display-name" maxLength={120} name="name" placeholder="Your name" required />
          </Field>
          {needsInvite && <Field>
            <FieldLabel htmlFor="invite-code">Invite code</FieldLabel>
            <Input autoCapitalize="off" autoComplete="off" defaultValue={search.get("invite") ?? pending?.invite ?? undefined} id="invite-code" maxLength={200} name="invite_code" placeholder="Paste your invite code" required spellCheck={false} />
          </Field>}
        </FieldGroup>
        <Button className="w-full" disabled={busy} size="lg" type="submit">
          {busy ? <><Spinner data-icon="inline-start" /> Creating account…</> : "Create account"}
        </Button>
      </form>
      <p className="mt-6 text-center text-sm text-muted-foreground">Signing up as <span className="font-medium text-foreground">{email}</span></p>
    </div>;
  }

  return <div key="code">
    {fromLink
      ? <Heading eyebrow="Almost there" title="Sign in to Syda">
        {"Signing in as "}<span className="font-medium text-foreground">{email}</span>{". Your code from the email is filled in."}
      </Heading>
      : <Heading eyebrow="Check your email" title="Enter your code">
        {"We sent a 6-digit code to "}<span className="font-medium text-foreground">{email}</span>{". It works for 10 minutes. If it isn't there, check spam."}
      </Heading>}
    {notice && <Alert className="mb-5"><AlertDescription>{notice}</AlertDescription></Alert>}
    <ErrorAlert error={error} />
    <form className="flex flex-col gap-5" onSubmit={(event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      if (code.length === 6) { lastTried.current = code; void verify(code); }
    }}>
      <FieldGroup>
        <Field>
          <FieldLabel htmlFor="code">Code</FieldLabel>
          <Input
            autoComplete="one-time-code"
            className="h-12 text-center font-mono text-2xl tracking-[0.5em]"
            id="code"
            inputMode="numeric"
            maxLength={7}
            name="code"
            onChange={(event) => onCodeChange(event.target.value)}
            pattern="[0-9 ]*"
            placeholder="••••••"
            ref={codeInput}
            value={code}
          />
          {!fromLink && <FieldDescription>Only the newest code works.</FieldDescription>}
        </Field>
      </FieldGroup>
      <Button className="w-full" disabled={busy || code.length !== 6} size="lg" type="submit">
        {busy ? <><Spinner data-icon="inline-start" /> Checking…</> : fromLink ? "Sign in" : "Continue"}
      </Button>
    </form>
    <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-sm">
      <Button className="px-0" onClick={() => { setStep("email"); setFromLink(false); setError(undefined); setNotice(undefined); }} type="button" variant="link">Use a different email</Button>
      <Button className="px-0" disabled={busy || resendIn > 0} onClick={() => void sendCode(email)} type="button" variant="link">
        {resendIn > 0 ? `Send a new code in ${resendIn}s` : "Send a new code"}
      </Button>
    </div>
  </div>;
}

function PasswordForm({ mode, policy, onUseEmailCode }: { mode: "login" | "register"; policy: SignInPolicy; onUseEmailCode?: () => void }) {
  const isRegister = mode === "register";
  const needsInvite = isRegister && policy.registrationMode === "invite";
  const signUpClosed = isRegister && policy.registrationMode === "closed";
  const navigate = useNavigate();
  const hydrated = useHydrated();
  const { search, destination } = useDestination();
  const [error, setError] = useState<string>();
  const [submitting, setSubmitting] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const name = String(form.get("name") ?? "");
    const email = String(form.get("email") ?? "");
    const password = String(form.get("password") ?? "");
    const inviteCode = String(form.get("invite_code") ?? "").trim();
    setSubmitting(true);
    setError(undefined);
    try {
      if (isRegister) {
        const registerResponse = await fetch("/api/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password, display_name: name, ...(needsInvite ? { invite_code: inviteCode } : {}) }),
        });
        if (!registerResponse.ok) throw new Error(await responseError(registerResponse, "Could not create your account.", "register"));
      }

      const loginResponse = await fetch("/api/auth/cookie/login", {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: new URLSearchParams({ username: email, password }),
      });
      if (!loginResponse.ok) throw new Error(await responseError(loginResponse, "Could not sign you in."));
      navigate(destination, { replace: true });
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : "Authentication failed. Try again.");
    } finally {
      setSubmitting(false);
    }
  }

  return <>
    <Heading eyebrow={isRegister ? "Get started" : "Welcome back"} title={signUpClosed ? "Sign-up is closed" : isRegister ? "Create your account" : "Log in to Syda"}>
      {signUpClosed ? "This server isn't accepting new accounts. Ask its administrator for one." : needsInvite ? "Sign-up is by invitation. Enter the invite code you were given." : isRegister ? "Set up your workspace and start shaping a scenario." : "Continue to your scenarios, runs, and data settings."}
    </Heading>

    <ErrorAlert error={error} />

    {signUpClosed ? <Link className={buttonVariants({ size: "lg", className: "w-full" })} to="/login">Log in</Link> : <form className="flex flex-col gap-5" method="post" onSubmit={submit}>
      <FieldGroup>
        {needsInvite && <Field>
          <FieldLabel htmlFor="invite-code">Invite code</FieldLabel>
          <Input autoCapitalize="off" autoComplete="off" defaultValue={search.get("invite") ?? undefined} id="invite-code" maxLength={200} name="invite_code" placeholder="Paste your invite code" required spellCheck={false} />
        </Field>}
        {isRegister && <Field>
          <FieldLabel htmlFor="display-name">Name</FieldLabel>
          <Input autoComplete="name" id="display-name" maxLength={120} name="name" placeholder="Your name" required />
        </Field>}
        <Field>
          <FieldLabel htmlFor="email">Email</FieldLabel>
          <Input autoComplete="email" id="email" name="email" placeholder="you@example.com" required type="email" />
        </Field>
        <Field>
          <FieldLabel htmlFor="password">Password</FieldLabel>
          <Input autoComplete={isRegister ? "new-password" : "current-password"} id="password" minLength={10} name="password" placeholder="At least 10 characters" required type="password" />
          {isRegister && <FieldDescription>Use 10 or more characters.</FieldDescription>}
        </Field>
      </FieldGroup>
      <Button className="w-full" disabled={submitting || !hydrated} size="lg" type="submit">
        {submitting ? <><Spinner data-icon="inline-start" /> {isRegister ? "Creating account…" : "Logging in…"}</> : isRegister ? "Create account" : "Log in"}
      </Button>
    </form>}

    {onUseEmailCode && <Button className="mt-3 w-full" onClick={onUseEmailCode} type="button" variant="ghost">Email me a code instead</Button>}

    {!signUpClosed && !onUseEmailCode && <p className="mt-6 text-center text-sm text-muted-foreground">{isRegister ? "Already have an account?" : "New to Syda?"} <Link className="font-medium text-primary underline-offset-4 hover:underline" to={isRegister ? "/login" : "/register"}>{isRegister ? "Log in" : "Create an account"}</Link></p>}
  </>;
}

export function AuthPage({ mode, policy = DEFAULT_POLICY }: { mode: "login" | "register"; policy?: SignInPolicy }) {
  const emailCode = policy.methods.includes("email_code");
  const password = policy.methods.includes("password");
  // With email codes on, accounts are made through a code, so the register
  // page shows the same form; a password is only for existing accounts.
  const [method, setMethod] = useState<"email_code" | "password">(emailCode ? "email_code" : "password");

  return <main className="grid min-h-svh bg-background lg:grid-cols-[1fr_0.9fr]">
    <section className="relative hidden overflow-hidden bg-primary p-10 text-primary-foreground lg:flex lg:flex-col lg:justify-between xl:p-14">
      <div className="absolute -right-40 -bottom-40 size-[34rem] rounded-full border border-primary-foreground/10" />
      <div className="absolute -right-20 -bottom-20 size-[24rem] rounded-full border border-primary-foreground/10" />
      <Link className="relative z-10 flex items-center gap-2.5" to="/">
        <span className="flex size-8 items-center justify-center rounded-md bg-primary-foreground text-primary"><HugeiconsIcon icon={AiMagicIcon} strokeWidth={2} /></span>
        <span className="text-lg font-semibold tracking-tight">Syda</span>
      </Link>
      <div className="relative z-10 flex max-w-xl flex-col gap-5 pb-12">
        <p className="text-sm font-medium text-primary-foreground/70">Synthetic data, shaped around your workflow</p>
        <h1 className="text-5xl leading-[1.04] font-semibold tracking-[-0.05em] xl:text-6xl">Make every record part of the story.</h1>
        <p className="max-w-md text-base leading-7 text-primary-foreground/75">Design realistic datasets that preserve relationships, business rules, and the paths your systems take.</p>
      </div>
      <p className="relative z-10 text-xs text-primary-foreground/60">Build data you can trust to behave.</p>
    </section>

    <section className="flex min-h-svh flex-col px-5 py-6 sm:px-8 lg:px-12">
      <div className="flex items-center justify-between gap-4 lg:justify-end">
        <Link className="flex items-center gap-2 font-semibold lg:hidden" to="/"><span className="flex size-7 items-center justify-center rounded bg-primary text-primary-foreground"><HugeiconsIcon icon={AiMagicIcon} strokeWidth={2} /></span>Syda</Link>
        <div className="flex items-center gap-2">
          <ThemeToggle />
          <Link className={buttonVariants({ variant: "ghost", size: "sm" })} to="/"><HugeiconsIcon data-icon="inline-start" icon={ArrowLeft01Icon} strokeWidth={2} /> Back to home</Link>
        </div>
      </div>

      <div className="mx-auto flex w-full max-w-sm flex-1 flex-col justify-center py-12">
        {method === "email_code"
          ? <EmailCodeForm mode={mode} onUsePassword={password ? () => setMethod("password") : undefined} policy={policy} />
          : <PasswordForm mode={emailCode ? "login" : mode} onUseEmailCode={emailCode ? () => setMethod("email_code") : undefined} policy={policy} />}
      </div>

      <p className="text-center text-xs text-muted-foreground">By continuing, you agree to use generated data responsibly.</p>
    </section>
  </main>;
}
