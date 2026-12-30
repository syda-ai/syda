import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowLeft01Icon, ArrowRight01Icon, Download01Icon, LinkSquare02Icon, Pdf01Icon } from "@hugeicons/core-free-icons";
import { cn } from "cn";

import { Badge } from "~/components/ui/badge";
import { Button, buttonVariants } from "~/components/ui/button";
import { Skeleton } from "~/components/ui/skeleton";
import { useDocumentTypes } from "~/components/studio/document-builder";
import type { DatasetPreview, SchemaTable } from "~/lib/studio-types";
import { StatusMessage } from "~/components/studio/status";
import { statusHint } from "~/lib/http-errors";

/** Document tables of a scenario, in schema order. */
export function documentTables(schemas?: Record<string, SchemaTable> | null): string[] {
  return Object.entries(schemas ?? {}).filter(([, schema]) => schema.__template__).map(([table]) => table);
}

/**
 * The documents a run rendered, one at a time.
 *
 * PDFs load in a plain iframe: Chrome's PDF viewer does not run in a
 * sandboxed frame. HTML documents keep the iframe sandbox, on top of the
 * CSP sandbox header the backend sends with them. Browsers that cannot show a
 * PDF inside a page (Chrome on Android, Firefox with its viewer off) get a
 * panel with Open and Download instead of an empty frame.
 */
export function DocumentViewer({ jobId, schemas, compact = false }: { jobId: string; schemas?: Record<string, SchemaTable> | null; compact?: boolean }) {
  const types = useDocumentTypes();
  const [selectedTable, setSelectedTable] = useState<string>();
  const [position, setPosition] = useState(0);
  // Known only in the browser, so the server render assumes the viewer exists.
  const [inlinePdf, setInlinePdf] = useState(true);
  useEffect(() => { if (navigator.pdfViewerEnabled === false) setInlinePdf(false); }, []);
  const query = useQuery<DatasetPreview, Error>({
    queryKey: ["generation-documents", jobId],
    staleTime: 60_000,
    queryFn: async ({ signal }) => {
      const response = await fetch(`/api/preview/${jobId}?limit=1`, { signal });
      if (!response.ok) throw new Error(`Documents are unavailable. ${statusHint(response.status)}`);
      return response.json() as Promise<DatasetPreview>;
    },
  });

  if (query.isPending) return <Skeleton className={cn("w-full rounded-2xl", compact ? "h-40" : "h-96")} />;
  if (query.isError) return <StatusMessage tone="destructive">{query.error.message}</StatusMessage>;
  const documents = query.data.documents ?? [];
  if (!documents.length) return null;

  const tables = [...new Set(documents.map((doc) => doc.table))];
  const table = selectedTable && tables.includes(selectedTable) ? selectedTable : tables[0];
  const docs = documents.filter((doc) => doc.table === table);
  const index = Math.min(position, docs.length - 1);
  const doc = docs[index];
  const pdf = doc.name.endsWith(".pdf");
  const schemaKey = Object.keys(schemas ?? {}).find((name) => name.toLowerCase() === table.toLowerCase());
  const documentType = schemaKey ? schemas?.[schemaKey]?.__document_type__ : undefined;
  const typeLabel = types.data?.find((item) => item.key === documentType)?.label ?? table;
  const label = (offset: number) => `${typeLabel} ${offset + 1}`;
  const go = (next: number) => setPosition(Math.max(0, Math.min(docs.length - 1, next)));

  return (
    <section aria-label="Generated documents" className="flex min-w-0 flex-col gap-3 rounded-2xl border bg-muted/20 p-3 sm:p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="flex flex-wrap items-center gap-2 text-sm font-medium">
          {documents.length.toLocaleString()} {documents.length === 1 ? "document" : "documents"}
          <Badge variant="secondary">{typeLabel}</Badge>
          <Badge variant="outline">{pdf ? "PDF" : "HTML"}</Badge>
        </h3>
        <a className={buttonVariants({ size: "sm", variant: "outline" })} href={`/api/download/${jobId}`}>
          <HugeiconsIcon data-icon="inline-start" icon={Download01Icon} strokeWidth={2} />All, with data (.zip)
        </a>
      </div>
      {tables.length > 1 && (
        <div aria-label="Document tables" className="flex flex-wrap gap-1" role="tablist">
          {tables.map((name) => (
            <button aria-selected={name === table} className={cn("min-h-9 rounded-md border px-3 text-xs", name === table ? "bg-background font-semibold" : "border-transparent text-muted-foreground hover:text-foreground")} key={name} onClick={() => { setSelectedTable(name); setPosition(0); }} role="tab" type="button">
              {name} <span className="font-normal text-muted-foreground">{documents.filter((item) => item.table === name).length}</span>
            </button>
          ))}
        </div>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-1 basis-64 items-center gap-2">
          <Button aria-label="Previous document" disabled={index === 0} onClick={() => go(index - 1)} size="icon-sm" type="button" variant="outline"><HugeiconsIcon icon={ArrowLeft01Icon} strokeWidth={2} /></Button>
          <select aria-label="Document" className="h-8 min-w-0 flex-1 rounded-xl border bg-background px-3 text-sm sm:max-w-56" onChange={(event) => go(Number(event.target.value))} value={index}>
            {docs.map((item, offset) => <option key={item.url} value={offset}>{label(offset)} of {docs.length}</option>)}
          </select>
          <Button aria-label="Next document" disabled={index === docs.length - 1} onClick={() => go(index + 1)} size="icon-sm" type="button" variant="outline"><HugeiconsIcon icon={ArrowRight01Icon} strokeWidth={2} /></Button>
        </div>
        <div className="flex items-center gap-1">
          <a className={buttonVariants({ size: "sm", variant: "secondary" })} href={doc.url} rel="noreferrer" target="_blank">
            <HugeiconsIcon data-icon="inline-start" icon={LinkSquare02Icon} strokeWidth={2} />Open
          </a>
          <a className={buttonVariants({ size: "sm", variant: "secondary" })} href={`${doc.url}?download=true`}>
            <HugeiconsIcon data-icon="inline-start" icon={Download01Icon} strokeWidth={2} />Download
          </a>
        </div>
      </div>
      {pdf && !inlinePdf
        ? (
          <div className={cn("flex w-full flex-col items-center justify-center gap-3 rounded-xl border bg-background p-6 text-center", compact ? "min-h-48" : "min-h-64")} data-testid="pdf-fallback">
            <HugeiconsIcon className="size-10 text-muted-foreground" icon={Pdf01Icon} strokeWidth={1.5} />
            <div className="flex flex-col gap-1">
              <p className="text-sm font-medium">{label(index)}</p>
              <p className="text-sm text-muted-foreground">This browser can't show PDFs inside the page. Open it in the PDF viewer, or download it.</p>
            </div>
            <div className="flex flex-wrap justify-center gap-2">
              <a className={buttonVariants({ size: "default" })} href={doc.url} rel="noreferrer" target="_blank">
                <HugeiconsIcon data-icon="inline-start" icon={LinkSquare02Icon} strokeWidth={2} />Open PDF
              </a>
              <a className={buttonVariants({ size: "default", variant: "outline" })} href={`${doc.url}?download=true`}>
                <HugeiconsIcon data-icon="inline-start" icon={Download01Icon} strokeWidth={2} />Download
              </a>
            </div>
          </div>
        )
        : pdf
        ? <iframe className={cn("w-full rounded-xl border bg-white", compact ? "h-[28rem]" : "h-[75vh] min-h-[28rem]")} key={doc.url} src={doc.url} title={label(index)} />
        : <iframe className={cn("w-full rounded-xl border bg-white", compact ? "h-[28rem]" : "h-[75vh] min-h-[28rem]")} key={doc.url} sandbox="" src={doc.url} title={label(index)} />}
    </section>
  );
}
