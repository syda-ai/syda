import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { HugeiconsIcon } from "@hugeicons/react";
import { Add01Icon, Delete02Icon, FileAddIcon, Key01Icon } from "@hugeicons/core-free-icons";

import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Field, FieldDescription, FieldGroup, FieldLabel } from "~/components/ui/field";
import { Input } from "~/components/ui/input";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "~/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "~/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "~/components/ui/tabs";
import { Textarea } from "~/components/ui/textarea";
import type { ReadyMadeGroup, ScenarioConfiguration, SchemaTable } from "~/lib/studio-types";
import { suggestedGenerator, withGenerator } from "~/lib/ready-made";
import { DocumentBuilderDialog, FORMAT_LABELS, UPLOADED_LABELS, documentSettings, useDocumentTypes, type DocumentSettings } from "~/components/studio/document-builder";
import { StatusMessage } from "~/components/studio/status";
import { statusHint } from "~/lib/http-errors";

const fieldTypes = ["text", "integer", "float", "boolean", "date", "datetime", "email", "foreign_key"];

function fieldType(field: unknown): string {
  if (typeof field === "string") return field;
  if (field && typeof field === "object" && "type" in field && typeof field.type === "string") {
    return field.type;
  }
  return "text";
}

function fieldConstraints(field: unknown): Record<string, string | number | boolean> {
  if (
    field &&
    typeof field === "object" &&
    "constraints" in field &&
    field.constraints &&
    typeof field.constraints === "object"
  ) {
    return field.constraints as Record<string, string | number | boolean>;
  }
  return {};
}

const AI_WRITES = "ai";

function fieldGenerator(field: unknown): string | undefined {
  if (field && typeof field === "object" && "generator" in field && typeof field.generator === "string") return field.generator;
  return undefined;
}

/** Ready-made generators (real places, matching names and emails, valid codes) a field can name. */
function useReadyMade() {
  return useQuery<ReadyMadeGroup[], Error>({
    queryKey: ["ready-made"],
    staleTime: Infinity,
    queryFn: async ({ signal }) => {
      const response = await fetch("/api/ready-made", { signal });
      if (!response.ok) throw new Error(`Ready-made generators are unavailable. ${statusHint(response.status)}`);
      return ((await response.json()) as { generators: ReadyMadeGroup[] }).generators;
    },
  });
}

function starterTemplate(tableName: string, fieldNames: string[]): string {
  const rows = fieldNames.map((name) => `    <tr><th>${name}</th><td>{{ ${name} }}</td></tr>`).join("\n");
  return `<h1>${tableName}</h1>\n<table>\n${rows}\n</table>`;
}

/** The template rendered by the backend with sample values, in syda's sandboxed Jinja. */
function useTemplatePreview(tableName: string, table: SchemaTable, schemas: Record<string, SchemaTable>, enabled = true) {
  const [preview, setPreview] = useState<{ html?: string; problem?: string }>({});
  // Only a document that lists another table's rows needs the other tables.
  const lineTables = JSON.stringify(Object.values((table.__line_items__ ?? {}) as Record<string, { table?: string }>)
    .map((spec) => spec.table && schemas[spec.table]));
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const lines = Object.values((table.__line_items__ ?? {}) as Record<string, { table?: string }>);
        const related = Object.fromEntries(lines.flatMap((spec) => (spec.table && schemas[spec.table] ? [[spec.table, schemas[spec.table]]] : [])));
        const response = await fetch("/api/document-templates/preview", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ table: tableName, schema: table, schemas: related }),
          signal: controller.signal,
        });
        const body = await response.json().catch(() => undefined) as { html?: string; detail?: unknown } | undefined;
        if (response.ok && body?.html !== undefined) setPreview({ html: body.html });
        else setPreview((current) => ({ html: current.html, problem: typeof body?.detail === "string" ? body.detail : `Preview unavailable. ${statusHint(response.status)}` }));
      } catch {
        if (!controller.signal.aborted) setPreview((current) => ({ html: current.html, problem: "Preview unavailable." }));
      }
    }, 400);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [tableName, table, lineTables, enabled]);
  return preview;
}

function DocumentTemplatePanel({ tableName, table, schemas, onChange, onEdit }: { tableName: string; table: SchemaTable; schemas: Record<string, SchemaTable>; onChange: (table: SchemaTable) => void; onEdit?: () => void }) {
  const source = typeof table.__template_source__ === "string" ? table.__template_source__ : "";
  const form = table.__form__ as { fields?: Record<string, unknown> } | undefined;
  const preview = useTemplatePreview(tableName, table, schemas, !form);
  const types = useDocumentTypes();
  const documentType = typeof table.__document_type__ === "string" ? table.__document_type__ : "";
  const typeLabel = UPLOADED_LABELS[documentType] ?? types.data?.find((item) => item.key === documentType)?.label;
  const removeTemplate = () => {
    const next = { ...table };
    for (const key of ["__template__", "__template_source__", "__output_file_type__", "__document_type__", "__form__", "__line_items__"]) delete next[key];
    onChange(next);
  };
  if (form) {
    return (
      <section aria-label={`Document template for ${tableName}`} className="flex flex-col gap-3 rounded-2xl border p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-sm font-medium">Document template<Badge variant="secondary">{typeLabel}</Badge></h3>
          <Button onClick={removeTemplate} size="sm" type="button" variant="secondary">Remove template</Button>
        </div>
        <FieldDescription>
          Each generated {tableName} row fills a copy of your uploaded PDF form ({Object.keys(form.fields ?? {}).length} form fields) and
          saves it as a flattened PDF. Fields linked through a foreign key show the parent row&apos;s values. To change the layout, upload the form again.
        </FieldDescription>
      </section>
    );
  }
  return (
    <section aria-label={`Document template for ${tableName}`} className="flex flex-col gap-3 rounded-2xl border p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="flex items-center gap-2 text-sm font-medium">Document template{typeLabel && <Badge variant="secondary">{typeLabel}</Badge>}</h3>
        <div className="flex flex-wrap items-center gap-2">
          {onEdit && <Button onClick={onEdit} size="sm" type="button" variant="outline">Edit document</Button>}
          <Select items={FORMAT_LABELS} value={table.__output_file_type__ === "html" ? "html" : "pdf"} onValueChange={(value) => onChange({ ...table, __output_file_type__: value ?? "pdf" })}>
            <SelectTrigger className="w-24" aria-label="Document format"><SelectValue /></SelectTrigger>
            <SelectContent><SelectGroup><SelectItem value="pdf">PDF</SelectItem><SelectItem value="html">HTML</SelectItem></SelectGroup></SelectContent>
          </Select>
          <Button onClick={removeTemplate} size="sm" type="button" variant="secondary">Remove template</Button>
        </div>
      </div>
      <FieldDescription>Each generated {tableName} row becomes one document. {onEdit ? "Edit document changes its type, fields and name and rebuilds the HTML. " : ""}Fields linked through a foreign key show the parent row&apos;s values.</FieldDescription>
      {preview.problem && <StatusMessage tone="destructive">{preview.problem}</StatusMessage>}
      <iframe className="h-[28rem] w-full rounded-2xl border bg-white lg:h-[36rem]" sandbox="" srcDoc={preview.html ?? ""} title={`${tableName} template preview`} />
      <details className="group rounded-xl border px-3 py-2" open={!table.__document_type__}>
        <summary className="cursor-pointer text-sm font-medium">Advanced: edit HTML</summary>
        <Field className="mt-3">
          <FieldLabel htmlFor={`${tableName}-template`}>Template HTML</FieldLabel>
          <Textarea className="min-h-64 font-mono text-xs" id={`${tableName}-template`} onChange={(event) => onChange({ ...table, __template_source__: event.target.value })} spellCheck={false} value={source} />
          <FieldDescription>Jinja in syda&apos;s sandbox: use {"{{ field }}"} for this table&apos;s fields and {"{% if field %}…{% endif %}"} for optional ones. Styles must be inline; external files and URLs are not loaded.</FieldDescription>
        </Field>
      </details>
      {!/^[A-Za-z0-9_-]+$/.test(tableName) && <StatusMessage tone="destructive">Document table names may only use letters, digits, _ and -.</StatusMessage>}
    </section>
  );
}

export function SchemaEditor({
  scenario,
  onChange,
}: {
  scenario: ScenarioConfiguration;
  onChange: (scenario: ScenarioConfiguration) => void;
}) {
  const schemas = scenario.schemas ?? {};
  const tableNames = Object.keys(schemas);
  const [activeTable, setActiveTable] = useState<string>();
  const [builderOpen, setBuilderOpen] = useState(false);
  const [editingDocument, setEditingDocument] = useState<DocumentSettings>();
  const openBuilder = (settings?: DocumentSettings) => { setEditingDocument(settings); setBuilderOpen(true); };
  const currentTable = activeTable && activeTable in schemas ? activeTable : tableNames[0];

  const updateTable = (tableName: string, table: SchemaTable) => {
    onChange({ ...scenario, schemas: { ...schemas, [tableName]: table } });
  };

  const renameField = (tableName: string, oldName: string, newName: string) => {
    const cleanName = newName.trim().replace(/\s+/g, "_");
    if (!cleanName || cleanName === oldName || cleanName in schemas[tableName]) return;
    const nextEntries = Object.entries(schemas[tableName]).map(([name, definition]) =>
      name === oldName ? [cleanName, definition] : [name, definition],
    );
    const nextTable = Object.fromEntries(nextEntries) as SchemaTable;
    const foreignKeys = nextTable.__foreign_keys__ as Record<string, string> | undefined;
    if (foreignKeys && oldName in foreignKeys) {
      nextTable.__foreign_keys__ = {
        ...foreignKeys,
        [cleanName]: foreignKeys[oldName],
      };
      delete (nextTable.__foreign_keys__ as Record<string, string>)[oldName];
    }
    updateTable(tableName, nextTable);
  };

  const updateFieldType = (tableName: string, fieldName: string, type: string) => {
    const table = schemas[tableName];
    const current = table[fieldName];
    // Keep the field's description, constraints and ready-made generator.
    const next = current && typeof current === "object" ? { ...(current as Record<string, unknown>), type } : type;
    updateTable(tableName, { ...table, [fieldName]: next } as SchemaTable);
  };

  const readyMade = useReadyMade();
  const readyGroups = readyMade.data ?? [];
  const readyFields = new Map(readyGroups.flatMap((group) => group.fields.map((field) => [field.name, { ...field, group: group.label }] as const)));
  const readyLabel = (name: string) => {
    const field = readyFields.get(name);
    return field ? `${field.group} · ${field.description}` : name;
  };
  const updateFieldGenerator = (tableName: string, fieldName: string, generator: string | undefined) => {
    const table = schemas[tableName];
    const type = generator ? readyFields.get(generator)?.type : undefined;
    updateTable(tableName, { ...table, [fieldName]: withGenerator(table[fieldName], generator, type) } as SchemaTable);
  };

  const addField = (tableName: string) => {
    const table = schemas[tableName];
    let index = Object.keys(table).filter((name) => !name.startsWith("__")).length + 1;
    let name = `field_${index}`;
    while (name in table) name = `field_${++index}`;
    updateTable(tableName, { ...table, [name]: "text" });
  };

  const removeField = (tableName: string, fieldName: string) => {
    const table = { ...schemas[tableName] };
    delete table[fieldName];
    const foreignKeys = table.__foreign_keys__ as Record<string, string> | undefined;
    if (foreignKeys) {
      const nextForeignKeys = { ...foreignKeys };
      delete nextForeignKeys[fieldName];
      table.__foreign_keys__ = nextForeignKeys;
    }
    updateTable(tableName, table);
  };

  if (!tableNames.length) {
    return (
      <p className="text-xs text-muted-foreground">
        No table schemas are defined. Ask the agent to add entities and fields.
      </p>
    );
  }

  return (
    <div className="flex flex-col gap-3">
    <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-dashed p-3">
      <p className="text-xs text-muted-foreground">Turn rows into documents: an invoice per order, a letter per application, a note per visit.</p>
      <Button onClick={() => openBuilder()} size="sm" type="button" variant="outline">
        <HugeiconsIcon data-icon="inline-start" icon={FileAddIcon} strokeWidth={2} />
        Add document
      </Button>
    </div>
    <DocumentBuilderDialog
      editing={editingDocument}
      onOpenChange={setBuilderOpen}
      onSave={(next, table) => { onChange(next); setActiveTable(table); }}
      open={builderOpen}
      scenario={scenario}
    />
    <Tabs value={currentTable} onValueChange={(value) => setActiveTable(String(value))}>
      <TabsList variant="line" className="max-w-full overflow-x-auto">
        {tableNames.map((tableName) => (
          <TabsTrigger key={tableName} value={tableName}>
            {tableName}
            <Badge variant="outline">
              {Object.keys(schemas[tableName]).filter((name) => !name.startsWith("__")).length}
            </Badge>
          </TabsTrigger>
        ))}
      </TabsList>
      {tableNames.map((tableName) => {
        const table = schemas[tableName];
        const foreignKeys = (table.__foreign_keys__ ?? {}) as Record<string, string>;
        const fields = Object.entries(table).filter(([name]) => !name.startsWith("__"));
        return (
          <TabsContent className="flex flex-col gap-3 pt-3" key={tableName} value={tableName}>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Field</TableHead>
                  <TableHead>Type</TableHead>
                  <TableHead>Values from</TableHead>
                  <TableHead>Constraints</TableHead>
                  <TableHead className="w-10"><span className="sr-only">Actions</span></TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {fields.map(([name, definition]) => {
                  const constraints = fieldConstraints(definition);
                  return (
                    <TableRow key={name}>
                      <TableCell>
                        {/* FieldGroup is a size container, so its own width (not the input's) widens the column. */}
                        <FieldGroup className="w-44">
                          <Field>
                            <FieldLabel className="sr-only" htmlFor={`${tableName}-${name}`}>Field name</FieldLabel>
                            <Input
                              defaultValue={name}
                              id={`${tableName}-${name}`}
                              title={name}
                              onBlur={(event) => renameField(tableName, name, event.target.value)}
                            />
                          </Field>
                        </FieldGroup>
                      </TableCell>
                      <TableCell>
                        <Select value={fieldType(definition)} onValueChange={(value) => updateFieldType(tableName, name, value ?? "text")}>
                          <SelectTrigger className="w-36" aria-label={`Type for ${name}`}>
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectGroup>
                              {fieldTypes.map((type) => <SelectItem key={type} value={type}>{type}</SelectItem>)}
                            </SelectGroup>
                          </SelectContent>
                        </Select>
                      </TableCell>
                      <TableCell>
                        {(() => {
                          const generator = fieldGenerator(definition);
                          const suggested = generator ? undefined : suggestedGenerator(readyGroups, name, table as Record<string, unknown>);
                          const locked = Boolean(constraints.primary_key || foreignKeys[name]);
                          if (locked) return <span className="text-muted-foreground">—</span>;
                          return (
                            <div className="flex flex-col items-start gap-1">
                              <Select
                                items={{ [AI_WRITES]: "AI writes it", ...Object.fromEntries([...readyFields.keys()].map((key) => [key, readyLabel(key)])) }}
                                onValueChange={(value) => updateFieldGenerator(tableName, name, !value || value === AI_WRITES ? undefined : String(value))}
                                value={generator ?? AI_WRITES}
                              >
                                <SelectTrigger aria-label={`Values for ${name}`} className="w-52">
                                  <SelectValue />
                                </SelectTrigger>
                                <SelectContent>
                                  <SelectGroup>
                                    <SelectItem value={AI_WRITES}>AI writes it</SelectItem>
                                  </SelectGroup>
                                  {readyGroups.map((group) => (
                                    <SelectGroup key={group.group}>
                                      <SelectLabel>{group.label}</SelectLabel>
                                      {group.fields.map((field) => (
                                        <SelectItem key={field.name} value={field.name}>{field.description}</SelectItem>
                                      ))}
                                    </SelectGroup>
                                  ))}
                                </SelectContent>
                              </Select>
                              {suggested && (
                                <Button className="h-auto px-1 py-0 text-xs" onClick={() => updateFieldGenerator(tableName, name, suggested)} size="sm" type="button" variant="link">
                                  Use ready-made {readyLabel(suggested)}
                                </Button>
                              )}
                            </div>
                          );
                        })()}
                      </TableCell>
                      <TableCell>
                        <div className="flex flex-wrap gap-1">
                          {constraints.primary_key && (
                            <Badge variant="secondary"><HugeiconsIcon data-icon="inline-start" icon={Key01Icon} strokeWidth={2} />Primary key</Badge>
                          )}
                          {foreignKeys[name] && <Badge variant="outline">FK → {foreignKeys[name]}</Badge>}
                          {!constraints.primary_key && !foreignKeys[name] && <span className="text-muted-foreground">—</span>}
                        </div>
                      </TableCell>
                      <TableCell>
                        <Button aria-label={`Remove ${name}`} onClick={() => removeField(tableName, name)} size="icon-sm" type="button" variant="ghost">
                          <HugeiconsIcon icon={Delete02Icon} strokeWidth={2} />
                        </Button>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <FieldDescription>{fields.length} fields in {tableName}</FieldDescription>
              <div className="flex flex-wrap items-center gap-2">
                {!table.__template__ && (
                  <Button onClick={() => updateTable(tableName, { ...table, __template__: true, __template_source__: starterTemplate(tableName, fields.map(([name]) => name)), __output_file_type__: "pdf" })} size="sm" type="button" variant="secondary">
                    Make document table
                  </Button>
                )}
                <Button onClick={() => addField(tableName)} size="sm" type="button" variant="outline">
                  <HugeiconsIcon data-icon="inline-start" icon={Add01Icon} strokeWidth={2} />
                  Add field
                </Button>
              </div>
            </div>
            {Boolean(table.__template__) && (
              <DocumentTemplatePanel
                onChange={(next) => updateTable(tableName, next)}
                schemas={schemas}
                onEdit={documentSettings(tableName, table) && (() => openBuilder(documentSettings(tableName, table)))}
                table={table}
                tableName={tableName}
              />
            )}
          </TabsContent>
        );
      })}
    </Tabs>
    </div>
  );
}
