import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { cn } from "cn";

import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "~/components/ui/dialog";
import { Field, FieldDescription, FieldLabel } from "~/components/ui/field";
import { Input } from "~/components/ui/input";
import { Select, SelectContent, SelectGroup, SelectItem, SelectTrigger, SelectValue } from "~/components/ui/select";
import { Spinner } from "~/components/ui/spinner";
import { TemplateUpload } from "~/components/studio/template-upload";
import type { DocumentBuild, DocumentCandidate, DocumentTypeInfo, ScenarioConfiguration, SchemaTable } from "~/lib/studio-types";
import { StatusMessage } from "~/components/studio/status";
import { statusHint } from "~/lib/http-errors";

const TABLE_NAME = /^[A-Za-z0-9_-]+$/;
export const FORMAT_LABELS = { pdf: "PDF", html: "HTML" };
/** Document tables made from an upload; they are edited in the schema editor, not rebuilt from the catalog. */
export const UPLOADED_LABELS: Record<string, string> = { uploaded: "Your layout", pdf_form: "Your PDF form" };
const ROLE_LABELS: Record<string, string> = {
  reference: "Reference", party_name: "Name", party_email: "Email", party_phone: "Phone", party_address: "Address",
  attached_date: "Date", item: "Item", quantity: "Quantity", unit_price: "Unit price", subtotal: "Subtotal",
  discount: "Discount", shipping: "Shipping", tax: "Tax", total: "Total", currency: "Currency", status: "Status",
  payment_method_linked: "Payment method", account_number: "Account no.", account_type: "Account type", balance: "Balance",
  credit_limit: "Credit limit", open_date: "Opened", decision: "Decision", amount: "Amount", birth_date: "Date of birth",
  sex: "Sex", record_number: "Record no.", clinician: "Clinician", department: "Department", reason: "Reason",
  diagnosis: "Diagnosis", medications: "Medications", allergies: "Allergies", counterparty: "Counterparty",
  start_date: "Start", end_date: "End", value: "Value", rate: "Rate", term: "Term", plan: "Plan",
};

export function useDocumentTypes(enabled = true) {
  return useQuery<DocumentTypeInfo[], Error>({
    queryKey: ["document-types"],
    enabled,
    staleTime: Infinity,
    queryFn: async ({ signal }) => {
      const response = await fetch("/api/document-templates", { signal });
      if (!response.ok) throw new Error(`Document types are unavailable. ${statusHint(response.status)}`);
      return ((await response.json()) as { types: DocumentTypeInfo[] }).types;
    },
  });
}

export type DocumentSettings = { table: string; type: string; parent: string; fields: string[]; format: "pdf" | "html" };

/** Builder settings of a catalog document table, so "Edit document" reopens the dialog where it left off. */
export function documentSettings(table: string, schema: SchemaTable): DocumentSettings | undefined {
  const type = schema.__document_type__;
  if (typeof type === "string" && type in UPLOADED_LABELS) return undefined;
  const links = Object.values((schema.__foreign_keys__ ?? {}) as Record<string, unknown>).filter((link): link is string => typeof link === "string");
  const parent = links[0]?.split(".")[0];
  if (typeof type !== "string" || !parent) return undefined;
  return { table, type, parent, fields: links, format: schema.__output_file_type__ === "html" ? "html" : "pdf" };
}

/** The scenario without one table: its schema, workflow step, path steps and row range. */
function withoutTable(scenario: ScenarioConfiguration, table?: string): ScenarioConfiguration {
  if (!table) return scenario;
  const schemas = { ...(scenario.schemas ?? {}) };
  delete schemas[table];
  const rowsPerInstance = { ...(scenario.rowsPerInstance ?? {}) };
  delete rowsPerInstance[table];
  return {
    ...scenario,
    schemas,
    rowsPerInstance,
    workflow: scenario.workflow.filter((step) => step !== table),
    paths: scenario.paths?.map((path) => ({ ...path, steps: path.steps.filter((step) => step !== table) })),
  };
}

function groupByTable(candidates: DocumentCandidate[]) {
  const groups = new Map<string, DocumentCandidate[]>();
  for (const candidate of candidates) groups.set(candidate.table, [...(groups.get(candidate.table) ?? []), candidate]);
  return [...groups.entries()];
}

export function DocumentBuilderDialog({
  open,
  onOpenChange,
  scenario,
  editing,
  onSave,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  scenario: ScenarioConfiguration;
  editing?: DocumentSettings;
  onSave: (scenario: ScenarioConfiguration, table: string) => void;
}) {
  const types = useDocumentTypes(open);
  const [type, setType] = useState("invoice");
  const [parent, setParent] = useState<string>();
  const [fields, setFields] = useState<string[]>();
  const [name, setName] = useState("");
  const [nameTouched, setNameTouched] = useState(false);
  const [format, setFormat] = useState<"pdf" | "html">("pdf");
  const [build, setBuild] = useState<DocumentBuild>();
  const [error, setError] = useState<string>();
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState<"catalog" | "upload">("catalog");

  // Each opening starts from the table being edited, or from an invoice on the suggested table.
  useEffect(() => {
    if (!open) return;
    setType(editing?.type ?? "invoice");
    setParent(editing?.parent);
    setFields(editing?.fields);
    setName(editing?.table ?? "");
    setNameTouched(Boolean(editing));
    setFormat(editing?.format ?? "pdf");
    setBuild(undefined);
    setError(undefined);
    setMode("catalog");
  }, [open, editing]);

  const base = useMemo(() => withoutTable(scenario, editing?.table), [scenario, editing?.table]);
  const dataTables = Object.entries(base.schemas ?? {}).filter(([, schema]) => !schema.__template__).map(([table]) => table);
  const nameProblem = nameTouched && !TABLE_NAME.test(name)
    ? "Use only letters, digits, _ and -."
    : nameTouched && name in (base.schemas ?? {}) ? `A table named ${name} already exists.` : undefined;

  useEffect(() => {
    if (!open || nameProblem || mode !== "catalog") return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setLoading(true);
      try {
        const response = await fetch("/api/document-templates/build", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            type, parent, fields, format, name: nameTouched ? name : undefined,
            schemas: base.schemas ?? {}, workflow: base.workflow, paths: base.paths ?? [],
          }),
          signal: controller.signal,
        });
        const body = await response.json().catch(() => undefined) as (DocumentBuild & { detail?: unknown }) | undefined;
        if (!response.ok || !body) throw new Error(typeof body?.detail === "string" ? body.detail : `Could not build the document. ${statusHint(response.status)}`);
        setBuild(body);
        setError(undefined);
      } catch (buildError) {
        if (!controller.signal.aborted) setError(buildError instanceof Error ? buildError.message : "Could not build the document.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }, 250);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [open, type, parent, fields, format, name, nameTouched, nameProblem, base, mode]);

  const chooseType = (next: string) => { setType(next); setFields(undefined); if (!editing) setNameTouched(false); };
  const chooseParent = (next: string) => { setParent(next); setFields(undefined); };
  // Ticks show at once; the rebuilt preview follows.
  const chosen = fields ?? build?.candidates.filter((candidate) => candidate.checked).map((candidate) => candidate.source) ?? [];
  const toggle = (source: string, checked: boolean) => {
    setFields(checked ? [...chosen, source] : chosen.filter((item) => item !== source));
  };
  const selectedType = types.data?.find((item) => item.key === type);
  const ready = Boolean(build) && !error && !nameProblem && !loading;
  const save = () => {
    if (!build) return;
    onSave({ ...base, schemas: { ...(base.schemas ?? {}), [build.table]: build.schema }, workflow: build.workflow, paths: build.paths }, build.table);
    onOpenChange(false);
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[calc(100dvh-1rem)] w-[calc(100%-1rem)] max-w-6xl gap-4 overflow-y-auto p-4 sm:max-w-6xl sm:p-6">
        <DialogHeader>
          <DialogTitle>{editing ? `Edit ${editing.table}` : "Add document"}</DialogTitle>
          <DialogDescription>Generate one styled PDF or HTML document per row, filled with values from that row and the tables it links to.</DialogDescription>
        </DialogHeader>
        {!editing && (
          <div aria-label="How to lay out the document" className="inline-flex self-start rounded-xl bg-secondary p-1 text-sm" role="tablist">
            {([["catalog", "Built-in layouts"], ["upload", "Upload your template"]] as const).map(([key, label]) => (
              <button
                aria-selected={mode === key}
                className={cn("min-h-9 rounded-lg px-4 font-semibold transition-colors", mode === key ? "bg-primary text-primary-foreground" : "hover:bg-card")}
                key={key}
                onClick={() => setMode(key)}
                role="tab"
                type="button"
              >
                {label}
              </button>
            ))}
          </div>
        )}
        {mode === "upload" ? (
          <TemplateUpload
            base={base}
            dataTables={dataTables}
            onCancel={() => onOpenChange(false)}
            onSave={(next, table) => { onSave(next, table); onOpenChange(false); }}
          />
        ) : (<>
        <div className="grid min-w-0 gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
          <div className="flex min-w-0 flex-col gap-5">
            <fieldset className="flex flex-col gap-2">
              <legend className="mb-2 text-sm font-medium">1. Document type</legend>
              {types.isError && <StatusMessage tone="destructive">{types.error.message}</StatusMessage>}
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3" role="radiogroup" aria-label="Document type">
                {(types.data ?? []).map((item) => (
                  <button
                    aria-checked={item.key === type}
                    className={cn(
                      "flex min-h-16 flex-col items-start gap-0.5 rounded-xl border px-3 py-2 text-left text-xs transition-colors",
                      item.key === type ? "border-foreground bg-selected ring-1 ring-foreground" : "hover:bg-muted",
                    )}
                    key={item.key}
                    onClick={() => chooseType(item.key)}
                    role="radio"
                    title={item.description}
                    type="button"
                  >
                    <span className="text-sm font-medium">{item.label}</span>
                    <span className="line-clamp-2 text-muted-foreground">{item.description}</span>
                  </button>
                ))}
                {types.isPending && <p className="col-span-full flex items-center gap-2 text-xs text-muted-foreground"><Spinner /> Loading document types…</p>}
              </div>
            </fieldset>

            <Field>
              <FieldLabel>2. One document per row of</FieldLabel>
              <Select value={build?.parent ?? parent ?? ""} onValueChange={(value) => value && chooseParent(String(value))}>
                <SelectTrigger aria-label="Table the document is attached to" className="w-full sm:w-64"><SelectValue placeholder="Choose a table" /></SelectTrigger>
                <SelectContent><SelectGroup>{dataTables.map((table) => <SelectItem key={table} value={table}>{table}</SelectItem>)}</SelectGroup></SelectContent>
              </Select>
              <FieldDescription>For example, one invoice per order. The document can show fields from this table and every table it links to.</FieldDescription>
            </Field>

            <fieldset className="flex min-w-0 flex-col gap-2">
              <legend className="mb-2 text-sm font-medium">3. Fields to show</legend>
              {!build && !error && <p className="flex items-center gap-2 text-xs text-muted-foreground"><Spinner /> Finding fields…</p>}
              {build && groupByTable(build.candidates).map(([table, candidates]) => (
                <div className="flex flex-col" key={table}>
                  <p className="px-2 pb-1 text-xs font-medium text-muted-foreground">
                    {table}{candidates[0].depth > 0 && <span className="font-normal"> · linked from {build.parent}</span>}
                  </p>
                  {candidates.map((candidate) => (
                    <label className="flex min-h-10 cursor-pointer items-center gap-2.5 rounded-lg px-2 py-1.5 text-sm hover:bg-muted" key={candidate.source}>
                      <input
                        checked={chosen.includes(candidate.source)}
                        className="size-4 shrink-0 accent-primary"
                        onChange={(event) => toggle(candidate.source, event.target.checked)}
                        type="checkbox"
                      />
                      <span className="min-w-0 truncate font-mono text-xs">{candidate.field}</span>
                      <span className="text-xs text-muted-foreground">{candidate.type}</span>
                      {candidate.role && <Badge className="ml-auto" variant="secondary">{ROLE_LABELS[candidate.role] ?? candidate.role}</Badge>}
                    </label>
                  ))}
                </div>
              ))}
              {selectedType && selectedType.ownFields.length > 0 && (
                <FieldDescription>Generated for each {selectedType.label.toLowerCase()}: {selectedType.ownFields.map((own) => own.label.replace(/\.$/, "")).join(", ")}.</FieldDescription>
              )}
            </fieldset>

            <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_8rem]">
              <Field data-invalid={Boolean(nameProblem)}>
                <FieldLabel htmlFor="document-table-name">4. Name</FieldLabel>
                <Input
                  aria-invalid={Boolean(nameProblem)}
                  id="document-table-name"
                  onChange={(event) => { setName(event.target.value); setNameTouched(true); }}
                  value={nameTouched ? name : build?.table ?? ""}
                />
                {nameProblem && <StatusMessage tone="destructive">{nameProblem}</StatusMessage>}
              </Field>
              <Field>
                <FieldLabel>Format</FieldLabel>
                <Select items={FORMAT_LABELS} value={format} onValueChange={(value) => setFormat(value === "html" ? "html" : "pdf")}>
                  <SelectTrigger aria-label="Document format" className="w-full"><SelectValue /></SelectTrigger>
                  <SelectContent><SelectGroup><SelectItem value="pdf">PDF</SelectItem><SelectItem value="html">HTML</SelectItem></SelectGroup></SelectContent>
                </Select>
              </Field>
            </div>
          </div>

          <div className="flex min-w-0 flex-col gap-2 lg:sticky lg:top-0 lg:self-start">
            <div className="flex items-center justify-between gap-2">
              <p className="text-sm font-medium">5. Preview <span className="font-normal text-muted-foreground">with sample values</span></p>
              {loading && <Spinner />}
            </div>
            {error && <StatusMessage tone="destructive">{error}</StatusMessage>}
            {/* Sample values only, but still sandboxed: no scripts, no same-origin access. */}
            <iframe
              className="h-[28rem] w-full rounded-xl border bg-white lg:h-[min(70vh,44rem)]"
              sandbox=""
              srcDoc={build?.previewHtml ?? ""}
              title="Document preview"
            />
          </div>
        </div>
        <DialogFooter>
          <Button onClick={() => onOpenChange(false)} type="button" variant="outline">Cancel</Button>
          <Button disabled={!ready} onClick={save} type="button">{loading ? <Spinner data-icon="inline-start" /> : null}{editing ? "Save document" : "Add document"}</Button>
        </DialogFooter>
        </>)}
      </DialogContent>
    </Dialog>
  );
}
