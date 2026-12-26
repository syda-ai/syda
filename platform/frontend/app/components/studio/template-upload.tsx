import { useEffect, useMemo, useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import { FileUploadIcon } from "@hugeicons/core-free-icons";

import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { DialogFooter } from "~/components/ui/dialog";
import { Field, FieldDescription, FieldLabel } from "~/components/ui/field";
import { Input } from "~/components/ui/input";
import { Select, SelectContent, SelectGroup, SelectItem, SelectTrigger, SelectValue } from "~/components/ui/select";
import { Spinner } from "~/components/ui/spinner";
import type { DocumentImport, ScenarioConfiguration, SchemaTable } from "~/lib/studio-types";
import { StatusMessage } from "~/components/studio/status";
import { statusHint } from "~/lib/http-errors";

const TABLE_NAME = /^[A-Za-z0-9_-]+$/;
const ACCEPT = ".pdf,.png,.jpg,.jpeg,.webp,.docx,.html,.htm,application/pdf,image/png,image/jpeg,image/webp";
const MAX_BYTES = 8 * 1024 * 1024;
const FORMAT_LABELS = { pdf: "PDF", html: "HTML" };
const KIND_LABELS: Record<DocumentImport["kind"], string> = {
  form: "Fillable PDF form: filled as it is",
  pdf: "PDF: layout rebuilt",
  image: "Photo or scan: layout rebuilt",
  docx: "Word file: layout rebuilt",
  html: "HTML: layout rebuilt",
};

function pdfUrl(base64: string): string {
  const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
  return URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
}

/** Where a document field's value comes from, for the summary list. */
function fieldSource(schema: SchemaTable, field: string): string | undefined {
  const links = (schema.__foreign_keys__ ?? {}) as Record<string, unknown>;
  return typeof links[field] === "string" ? (links[field] as string) : undefined;
}

/** The sample as the person sees it: a photo, the PDF itself, or the HTML in a sandbox. */
function SamplePreview({ file }: { file: File }) {
  const url = useMemo(() => URL.createObjectURL(file), [file]);
  const [html, setHtml] = useState<string>();
  useEffect(() => () => URL.revokeObjectURL(url), [url]);
  useEffect(() => {
    if (/\.html?$/i.test(file.name)) void file.text().then(setHtml);
  }, [file]);
  const frame = "h-[24rem] w-full rounded-xl border bg-white lg:h-[min(62vh,40rem)]";
  if (file.type.startsWith("image/")) {
    return <img alt="Your sample" className={`${frame} object-contain`} src={url} />;
  }
  if (file.type === "application/pdf" || /\.pdf$/i.test(file.name)) {
    return <iframe className={frame} src={url} title="Your sample" />;
  }
  if (html !== undefined) return <iframe className={frame} sandbox="" srcDoc={html} title="Your sample" />;
  return (
    <div className={`${frame} flex items-center justify-center p-6 text-center text-sm text-muted-foreground`}>
      {file.name} has no in-browser preview. Compare the rebuilt version with the file on your device.
    </div>
  );
}

export function TemplateUpload({
  base,
  dataTables,
  onCancel,
  onSave,
}: {
  base: ScenarioConfiguration;
  dataTables: string[];
  onCancel: () => void;
  onSave: (scenario: ScenarioConfiguration, table: string) => void;
}) {
  const [file, setFile] = useState<File>();
  const [parent, setParent] = useState<string>(dataTables[dataTables.length - 1] ?? "");
  const [name, setName] = useState("");
  const [format, setFormat] = useState<"pdf" | "html">("pdf");
  const [result, setResult] = useState<DocumentImport>();
  const [error, setError] = useState<string>();
  const [loading, setLoading] = useState(false);
  const formPreview = useMemo(() => (result?.previewPdf ? pdfUrl(result.previewPdf) : undefined), [result]);
  useEffect(() => () => { if (formPreview) URL.revokeObjectURL(formPreview); }, [formPreview]);

  const nameProblem = name && !TABLE_NAME.test(name)
    ? "Use only letters, digits, _ and -."
    : name && name in (base.schemas ?? {}) ? `A table named ${name} already exists.` : undefined;

  const choose = (next?: File) => {
    setResult(undefined);
    setError(undefined);
    if (next && next.size > MAX_BYTES) {
      setFile(undefined);
      setError("Choose a file under 8 MB.");
      return;
    }
    setFile(next);
  };

  const rebuild = async () => {
    if (!file || !parent || nameProblem) return;
    setLoading(true);
    setError(undefined);
    setResult(undefined);
    const body = new FormData();
    body.append("file", file);
    body.append("parent", parent);
    body.append("format", format);
    if (name) body.append("name", name);
    body.append("scenario", JSON.stringify({
      schemas: base.schemas ?? {}, workflow: base.workflow, paths: base.paths ?? [], rowsPerInstance: base.rowsPerInstance ?? {},
    }));
    try {
      const response = await fetch("/api/document-templates/import", { method: "POST", body });
      const payload = await response.json().catch(() => undefined) as (DocumentImport & { detail?: unknown }) | undefined;
      if (!response.ok || !payload) {
        throw new Error(
          typeof payload?.detail === "string" ? payload.detail
            : response.status === 429 ? "Too many requests. Wait a minute and try again."
            : `Could not read the template. ${statusHint(response.status)}`,
        );
      }
      setResult(payload);
    } catch (importError) {
      setError(importError instanceof Error ? importError.message : "Could not read the template.");
    } finally {
      setLoading(false);
    }
  };

  const save = () => {
    if (!result) return;
    onSave({
      ...base, schemas: result.schemas, workflow: result.workflow, paths: result.paths, rowsPerInstance: result.rowsPerInstance,
    }, result.table);
  };

  // The document's own key and its link to the row are bookkeeping, not content.
  const anchor = Object.keys((result?.schema.__foreign_keys__ ?? {}) as Record<string, string>)[0];
  const isKey = (definition: unknown) =>
    Boolean((definition as { constraints?: { primary_key?: boolean } } | null)?.constraints?.primary_key);
  const fields = result
    ? Object.entries(result.schema).filter(([key, definition]) => !key.startsWith("__") && key !== anchor && !isKey(definition)).map(([key]) => key)
    : [];
  const lineItems = result?.schema.__line_items__ as Record<string, { table: string }> | undefined;
  const lineTable = lineItems ? Object.values(lineItems)[0]?.table : undefined;
  const lineRange = lineTable ? result?.rowsPerInstance[lineTable] : undefined;

  return (
    <>
      <div className="grid min-w-0 gap-5 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.3fr)]">
        <div className="flex min-w-0 flex-col gap-5">
          <Field>
            <FieldLabel htmlFor="template-file">1. Your sample document</FieldLabel>
            <label
              className="flex min-h-24 cursor-pointer flex-col items-center justify-center gap-1 rounded-xl border border-dashed px-4 py-4 text-center text-sm hover:bg-muted focus-within:ring-2 focus-within:ring-ring"
              htmlFor="template-file"
            >
              <HugeiconsIcon className="size-5 text-muted-foreground" icon={FileUploadIcon} strokeWidth={2} />
              <span className="font-medium">{file ? file.name : "Choose a file"}</span>
              <span className="text-xs text-muted-foreground">PDF, photo or scan (JPEG, PNG), Word .docx or HTML · up to 8 MB</span>
              <input
                accept={ACCEPT}
                className="sr-only"
                id="template-file"
                onChange={(event) => { choose(event.target.files?.[0]); event.target.value = ""; }}
                type="file"
              />
            </label>
            <FieldDescription>
              Use a blank or redacted sample if you can. It is sent once to your AI model, its values become placeholders,
              and the file itself is not kept. A fillable PDF form is kept as it is and filled for every row.
            </FieldDescription>
          </Field>

          <Field>
            <FieldLabel>2. One document per row of</FieldLabel>
            <Select value={parent} onValueChange={(value) => { if (value) { setParent(String(value)); setResult(undefined); } }}>
              <SelectTrigger aria-label="Table the document is attached to" className="w-full sm:w-64"><SelectValue placeholder="Choose a table" /></SelectTrigger>
              <SelectContent><SelectGroup>{dataTables.map((table) => <SelectItem key={table} value={table}>{table}</SelectItem>)}</SelectGroup></SelectContent>
            </Select>
            <FieldDescription>For example, one receipt per order or one explanation of benefits per claim. Values from this table and the tables it links to are filled in where they fit.</FieldDescription>
          </Field>

          <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_8rem]">
            <Field data-invalid={Boolean(nameProblem)}>
              <FieldLabel htmlFor="template-table-name">3. Name <span className="font-normal text-muted-foreground">(optional)</span></FieldLabel>
              <Input aria-invalid={Boolean(nameProblem)} id="template-table-name" onChange={(event) => setName(event.target.value)} placeholder={result?.table ?? "Named after the document"} value={name} />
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

          <Button className="self-start" disabled={!file || !parent || Boolean(nameProblem) || loading} onClick={rebuild} type="button">
            {loading && <Spinner data-icon="inline-start" />}
            {loading ? "Reading your template…" : result ? "Rebuild again" : "Use this template"}
          </Button>
          {loading && <p className="text-xs text-muted-foreground" role="status">Your AI model is copying the layout. This usually takes 20 to 60 seconds.</p>}
          {error && <StatusMessage tone="destructive">{error}</StatusMessage>}

          {result && (
            <section aria-label="What was found" className="flex flex-col gap-2 rounded-xl border p-3 text-sm">
              <p className="flex flex-wrap items-center gap-2 font-medium">{result.title}<Badge variant="secondary">{KIND_LABELS[result.kind]}</Badge></p>
              <p className="text-xs text-muted-foreground">
                {fields.length} fields: {fields.filter((field) => fieldSource(result.schema, field)).length} from your tables,
                the rest generated for each document.
              </p>
              <ul className="flex max-h-48 flex-col gap-0.5 overflow-y-auto text-xs">
                {fields.map((field) => (
                  <li className="flex min-w-0 items-center gap-2" key={field}>
                    <span className="truncate font-mono">{field}</span>
                    <span className="ml-auto shrink-0 text-muted-foreground">{fieldSource(result.schema, field) ?? "generated"}</span>
                  </li>
                ))}
              </ul>
              {lineTable && (
                <p className="text-xs">
                  Repeating rows come from <span className="font-mono">{lineTable}</span>
                  {result.newTables.includes(lineTable) ? " (a new table)" : ""}
                  {lineRange ? `, ${lineRange.min}${lineRange.max ? ` to ${lineRange.max}` : ""} per ${base.workflow[0] ?? "instance"}` : ""}.
                </p>
              )}
              {result.notes.length > 0 && (
                <ul className="list-disc pl-4 text-xs text-muted-foreground">{result.notes.map((note) => <li key={note}>{note}</li>)}</ul>
              )}
            </section>
          )}
        </div>

        <div className="grid min-w-0 gap-3 md:grid-cols-2 lg:self-start">
          <div className="flex min-w-0 flex-col gap-2">
            <p className="text-sm font-medium">Your sample</p>
            {file ? <SamplePreview file={file} /> : (
              <div className="flex h-40 items-center justify-center rounded-xl border border-dashed text-xs text-muted-foreground md:h-[24rem]">No file chosen</div>
            )}
          </div>
          <div className="flex min-w-0 flex-col gap-2">
            <p className="text-sm font-medium">{result?.kind === "form" ? "Filled" : "Rebuilt"} <span className="font-normal text-muted-foreground">with sample values</span></p>
            {formPreview ? (
              <iframe className="h-[24rem] w-full rounded-xl border bg-white lg:h-[min(62vh,40rem)]" src={formPreview} title="Filled form preview" />
            ) : result?.previewHtml ? (
              // Sample values only, but still sandboxed: no scripts, no same-origin access.
              <iframe className="h-[24rem] w-full rounded-xl border bg-white lg:h-[min(62vh,40rem)]" sandbox="" srcDoc={result.previewHtml} title="Rebuilt template preview" />
            ) : (
              <div className="flex h-40 items-center justify-center rounded-xl border border-dashed text-xs text-muted-foreground md:h-[24rem]">
                {loading ? <Spinner /> : "The rebuilt document appears here"}
              </div>
            )}
          </div>
        </div>
      </div>
      <DialogFooter>
        <Button onClick={onCancel} type="button" variant="outline">Cancel</Button>
        <Button disabled={!result || loading} onClick={save} type="button">Add document</Button>
      </DialogFooter>
    </>
  );
}
