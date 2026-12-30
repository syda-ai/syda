import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { ArrowRight, Check, Database, FileText, GitBranch, KeyRound, Menu, Plus, X } from "lucide-react";

import type { Route } from "./+types/landing";
import { defaultIndustry, industries, linkedRecords, relationshipChecks, type Industry, type SampleRecord } from "~/lib/landing-industries";
import { buttonVariants } from "~/components/ui/button";
import { ThemeToggle } from "~/components/ui/theme-toggle";

export function meta({}: Route.MetaArgs) {
  return [
    { title: "Syda — Synthetic data. Real-world logic." },
    { name: "description", content: "Generate linked synthetic test datasets from your business rules, for retail, lending, healthcare, SaaS, and any other domain. Use your own AI model, start from your database schema, generate linked PDF or HTML documents, and export without using customer records." },
  ];
}

type RecordEdge = { from: string; to: string; path: string };

function IndustrySwitcher({ value, onChange, label, className }: { value: Industry["key"]; onChange: (key: Industry["key"]) => void; label: string; className?: string }) {
  return <div className={`industry-switcher ${className ?? ""}`} role="group" aria-label={label}>
    {industries.map((industry) => <button key={industry.key} type="button" aria-pressed={industry.key === value} onClick={() => onChange(industry.key)}>{industry.label}</button>)}
  </div>;
}

// Keyed by industry in the parent, so selection state starts fresh per industry.
function DatasetDemo({ industry }: { industry: Industry }) {
  const roots = industry.records.filter((record) => record.level === 0);
  const firstChild = (rootId: string) => industry.records.find((record) => record.level === 1 && record.parentId === rootId)?.id ?? rootId;
  const [rootId, setRootId] = useState(roots[0].id);
  const [selectedId, setSelectedId] = useState(firstChild(roots[0].id));
  const mapRef = useRef<HTMLDivElement>(null);
  const [edges, setEdges] = useState<RecordEdge[]>([]);
  const records = linkedRecords(industry, rootId);
  const root = records.find((record) => record.level === 0) ?? roots[0];
  const kindOf = (record: SampleRecord) => industry.entities[record.level];
  const selected = records.find((record) => record.id === selectedId) ?? records[0];
  const selectRecord = (id: string) => {
    setSelectedId(id);
    if (window.matchMedia("(max-width: 760px)").matches) {
      const inspector = document.getElementById("record-inspector");
      inspector?.focus({ preventScroll: true });
      inspector?.scrollIntoView({ block: "start" });
    }
  };
  const linkCount = records.filter((record) => record.parentId).length;
  const referencesResolve = records.every((record) => !record.parentId || records.some((parent) => parent.id === record.parentId));
  const directChildren = records.filter((record) => record.level === 1);
  const parentKind = (record: SampleRecord) => record.parentId ? kindOf(records.find((parent) => parent.id === record.parentId) ?? root) : undefined;

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    // Connect actual record endpoints, including records whose parent skips a column.
    const draw = () => {
      const bounds = map.getBoundingClientRect();
      const next: RecordEdge[] = [];
      map.querySelectorAll<HTMLElement>("[data-parent-id]").forEach((child) => {
        const parentId = child.dataset.parentId;
        const parent = [...map.querySelectorAll<HTMLElement>("[data-record-id]")].find((node) => node.dataset.recordId === parentId);
        if (!parent || !parentId) return;
        const a = parent.getBoundingClientRect();
        const b = child.getBoundingClientRect();
        const x1 = a.right - bounds.left, y1 = a.top + a.height / 2 - bounds.top;
        const x2 = b.left - bounds.left, y2 = b.top + b.height / 2 - bounds.top;
        const middle = (x1 + x2) / 2;
        next.push({ from: parentId, to: child.dataset.recordId!, path: `M ${x1} ${y1} C ${middle} ${y1}, ${middle} ${y2}, ${x2} ${y2}` });
      });
      setEdges(next);
    };
    draw();
    if (!("ResizeObserver" in window)) return;
    const observer = new ResizeObserver(draw);
    observer.observe(map);
    map.querySelectorAll("[data-record-id]").forEach((node) => observer.observe(node));
    return () => observer.disconnect();
  }, [rootId]);

  const pickerId = `sample-root-${industry.key}`;
  return <div className="dataset-demo" data-ui>
    <div className="dataset-toolbar">
      <div className="dataset-identity"><GitBranch aria-hidden="true" /><div><strong>{industry.name}</strong><span>Interactive synthetic scenario</span></div></div>
      <div className="dataset-patient-picker"><label htmlFor={pickerId}>{industry.entities[0]}</label><select id={pickerId} value={rootId} onChange={(event) => {
        setRootId(event.target.value);
        setSelectedId(firstChild(event.target.value));
      }}>{roots.map((record) => <option key={record.id}>{record.id}</option>)}</select></div>
    </div>
    <div className="record-workbench">
      <div className="record-map" ref={mapRef} data-illustration role="group" aria-label={`Connected records for ${rootId}`}>
        <svg className="record-map-links" aria-hidden="true">{edges.map((edge) => <path key={`${edge.from}-${edge.to}`} d={edge.path} data-active={selected.id === edge.from || selected.id === edge.to} />)}</svg>
        {([0, 1, 2, 3] as const).map((level) => <div className="record-column" key={level}>
          <div className="record-column-title">{industry.columns[level]}</div>
          <div className="record-node-stack">{records.filter((record) => record.level === level).map((record) => <button type="button" className="record-node" key={record.id} data-record-id={record.id} data-parent-id={record.parentId} aria-pressed={selected.id === record.id} aria-label={`Inspect ${kindOf(record).toLowerCase()} ${record.id}: ${record.title}`} aria-controls="record-inspector" onClick={() => selectRecord(record.id)}>
            <strong>{record.title}</strong>
            {record.level !== 0 && <span>{record.id}</span>}
            {record.detail && <span>{record.detail}</span>}
            {record.parentId && <span className="record-mobile-parent">{parentKind(record)} · {record.parentId}</span>}
          </button>)}</div>
        </div>)}
      </div>
      <aside className="record-inspector" id="record-inspector" tabIndex={-1} aria-label="Selected record details" aria-live="polite" aria-atomic="true">
        <div className="record-inspector-heading"><span>Record details</span><Database aria-hidden="true" /></div>
        <h3>{kindOf(selected)}</h3>
        <dl>{selected.fields.map((field) => <div key={field.label}><dt>{field.label}</dt><dd>{field.reference ? <button type="button" className="record-reference" onClick={() => selectRecord(field.reference!)} aria-label={`Inspect linked ${field.label.toLowerCase()} ${field.value}`}>{field.value}<ArrowRight aria-hidden="true" /></button> : field.value}</dd></div>)}</dl>
        <p className="record-inspector-note">{selected.parentId ? `This ${kindOf(selected).toLowerCase()} belongs to ${selected.parentId}.` : `${directChildren.length} ${industry.columns[1].toLowerCase()} linked to this ${industry.entities[0].toLowerCase()}.`}</p>
      </aside>
    </div>
    <div className="dataset-status"><span>{root.path}<span aria-hidden="true"> · </span>{records.length} records<span aria-hidden="true"> · </span>{linkCount} links</span><span><Check aria-hidden="true" />{referencesResolve ? "All references resolve" : "Check references"}</span></div>
  </div>;
}

const HERO_ROTATE_MS = 6000;

function HeroArt({ index }: { index: number }) {
  return <div className="hero-art" aria-live="off">
    {industries.map((industry, i) => <picture key={industry.key} data-active={i === index} aria-hidden={i !== index}>
      <source media="(max-width: 1100px)" srcSet={industry.image.narrow} />
      <img src={industry.image.wide} width="1774" height="887" fetchPriority={i === 0 ? "high" : "low"} loading={i === 0 ? "eager" : "lazy"} alt={i === index ? industry.image.alt : ""} />
    </picture>)}
  </div>;
}

const questions = [
  ["Does this use customer records?", "You can start with a description of your system and its business rules. The generated records are synthetic, so you do not need to upload real customer records to build a scenario."],
  ["Can I edit the scenario?", "Yes. Review and refine the tables, fields, relationships, workflow paths, and constraints before you generate the dataset."],
  ["What makes the data connected?", "Records are generated with relationships across tables. An order references a customer, a loan decision references its application, and an invoice references its subscription, keeping the scenario's context intact."],
  ["How do I check the output?", "Preview the generated tables, inspect quality checks, and review the evaluation report before using your data. Your rules stay visible throughout the workflow."],
  ["Which AI models can I use?", "OpenAI, Anthropic, Google Gemini, xAI, or any OpenAI-compatible API. Add your own API key in settings; it is stored encrypted for your account."],
  ["Can I start from my own database?", "Yes. Connect PostgreSQL, MySQL, Oracle, or SQL Server to import table structure, or paste DDL. Syda reads the structure, comments and approximate table sizes, not your records, unless you switch on example values for a connection. Saved passwords are encrypted. Generated tables can be written back to a database."],
  ["Can it generate documents too?", "Yes. Add a document in the scenario editor, or ask for one in chat. Choose a type (invoice, receipt, account statement, letter, clinical note, or contract summary) and the table it belongs to, and Syda renders one styled PDF or HTML document per record, filled with the same values as the tables. You can also edit the HTML template yourself."],
  ["What can I export?", "Download generated tables as CSV or JSON, write them into a connected database, and download linked documents. You can also export the evaluation report as JSON or HTML for review."],
  ["Is this demo live generation?", "This page uses small, curated synthetic samples from retail, lending, healthcare, and SaaS to demonstrate linked records. Create a workspace to design your own scenario and run generation."],
];

function MobileNavigation() {
  const menuRef = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    const dismissOutside = (event: PointerEvent) => {
      if (event.target instanceof Node && !menuRef.current?.contains(event.target)) {
        menuRef.current?.removeAttribute("open");
      }
    };
    const dismissWithEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && menuRef.current?.open) {
        menuRef.current.open = false;
        menuRef.current.querySelector("summary")?.focus();
      }
    };
    document.addEventListener("pointerdown", dismissOutside);
    document.addEventListener("keydown", dismissWithEscape);
    return () => {
      document.removeEventListener("pointerdown", dismissOutside);
      document.removeEventListener("keydown", dismissWithEscape);
    };
  }, []);

  return <details className="landing-mobile-menu" ref={menuRef}>
    <summary aria-label="Navigation menu"><Menu className="menu-open-icon" aria-hidden="true" /><X className="menu-close-icon" aria-hidden="true" /></summary>
    <nav aria-label="Mobile navigation" onClick={() => menuRef.current?.removeAttribute("open")}>
      <a href="#dataset">Explore the data</a>
      <a href="#workflow">How it works</a>
      <a href="#stack">Models &amp; data</a>
      <Link to="/login">Log in</Link>
      <Link className={buttonVariants()} to="/register">Create workspace <ArrowRight data-icon="inline-end" /></Link>
    </nav>
  </details>;
}

const footerRecords = [
  { label: "Customers", x: 25, y: 20, angle: -12 },
  { label: "Orders", x: 69, y: 34, angle: 9 },
  { label: "Payments", x: 30, y: 54, angle: -7 },
  { label: "Loans", x: 66, y: 76, angle: 12 },
  { label: "Patients", x: 23, y: 84, angle: 8 },
  { label: "Visits", x: 76, y: 11, angle: -10 },
];
const footerLinks = [[0, 1], [1, 2], [2, 3], [4, 5]];

function CreativeFooter() {
  const [selected, setSelected] = useState(0);
  const [positions, setPositions] = useState(footerRecords.map(({ x, y }) => ({ x, y })));
  const fieldRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ index: number; pointerId: number; x: number; y: number; left: number; top: number } | null>(null);
  const related = footerLinks.flatMap(([from, to]) => from === selected ? [to] : to === selected ? [from] : []);
  const moveRecord = (index: number, x: number, y: number) => setPositions((current) => current.map((position, i) => i === index ? { x: Math.max(19, Math.min(81, x)), y: Math.max(11, Math.min(89, y)) } : position));

  return <footer className="landing-footer">
    <div className="footer-layout">
      <Link className="footer-brand" to="/" aria-label="Syda home"><span className="footer-brand-symbol"><span className="syda-mark" aria-hidden="true"><i /><i /><i /></span></span><span className="footer-brand-name">syda</span></Link>
      <nav className="footer-navigation" aria-label="Footer navigation">
        <div><span>Explore Syda</span><a href="#dataset">See the data</a><a href="#workflow">How it works</a><a href="#stack">Models &amp; data</a></div>
        <div><span>Keep building</span><a href="https://docs.syda.ai/python/" target="_blank" rel="noreferrer">Documentation <ArrowRight aria-hidden="true" /></a><a href="https://github.com/syda-ai/syda" target="_blank" rel="noreferrer">GitHub <ArrowRight aria-hidden="true" /></a><Link to="/login">Log in</Link></div>
        <p>Synthetic data.<br />Real-world logic.</p>
        <Link className="footer-start" to="/register">Build your first dataset <span><ArrowRight aria-hidden="true" /></span></Link>
      </nav>
      <div className="footer-playground">
        <div className="footer-playground-heading"><p>Good data has connections.</p><span>Drag a record. Follow a link.</span></div>
        <div className="footer-record-field" ref={fieldRef} role="group" aria-label="Interactive sample record relationships">
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">{footerLinks.map(([from, to]) => <line key={`${from}-${to}`} x1={positions[from].x} y1={positions[from].y} x2={positions[to].x} y2={positions[to].y} data-active={from === selected || to === selected} />)}</svg>
          {footerRecords.map((record, index) => <button key={record.label} className="footer-record" type="button" style={{ left: `${positions[index].x}%`, top: `${positions[index].y}%`, rotate: `${record.angle}deg` }} aria-pressed={selected === index} aria-label={`${record.label}: connected to ${footerLinks.flatMap(([from, to]) => from === index ? [footerRecords[to].label] : to === index ? [footerRecords[from].label] : []).join(", ")}. Drag or use arrow keys to move.`} data-connected={related.includes(index)} onClick={() => setSelected(index)} onPointerDown={(event) => {
            if (event.button !== 0) return;
            setSelected(index);
            dragRef.current = { index, pointerId: event.pointerId, x: event.clientX, y: event.clientY, left: positions[index].x, top: positions[index].y };
            event.currentTarget.setPointerCapture(event.pointerId);
          }} onPointerMove={(event) => {
            const drag = dragRef.current, field = fieldRef.current;
            if (!drag || drag.index !== index || drag.pointerId !== event.pointerId || !field) return;
            moveRecord(index, drag.left + (event.clientX - drag.x) / field.clientWidth * 100, drag.top + (event.clientY - drag.y) / field.clientHeight * 100);
          }} onPointerUp={() => { dragRef.current = null; }} onPointerCancel={() => { dragRef.current = null; }} onLostPointerCapture={() => { dragRef.current = null; }} onKeyDown={(event) => {
            const offsets: Record<string, [number, number]> = { ArrowLeft: [-3, 0], ArrowRight: [3, 0], ArrowUp: [0, -3], ArrowDown: [0, 3] };
            const offset = offsets[event.key];
            if (offset) { event.preventDefault(); setSelected(index); moveRecord(index, positions[index].x + offset[0], positions[index].y + offset[1]); }
          }}><span className="footer-record-dot" aria-hidden="true" />{record.label}</button>)}
        </div>
        <div className="footer-relationship" aria-live="polite" aria-atomic="true"><span>{footerRecords[selected].label}</span><ArrowRight aria-hidden="true" /><span>{related.map((index) => footerRecords[index].label).join(" + ")}</span></div>
      </div>
      <div className="footer-bottom"><span>© {new Date().getFullYear()} Syda</span><a href="https://github.com/syda-ai/syda/blob/main/LICENSE" target="_blank" rel="noreferrer">Open source license <ArrowRight aria-hidden="true" /></a></div>
    </div>
  </footer>;
}

export default function Landing() {
  const pageRef = useRef<HTMLElement>(null);
  const [heroIndex, setHeroIndex] = useState(0);
  const [heroPinned, setHeroPinned] = useState(false);
  const [industryKey, setIndustryKey] = useState<Industry["key"]>(defaultIndustry.key);
  const industry = industries.find((item) => item.key === industryKey) ?? defaultIndustry;
  const checks = relationshipChecks(industry);
  const chooseIndustry = (key: Industry["key"]) => {
    setIndustryKey(key);
    setHeroIndex(industries.findIndex((item) => item.key === key));
    setHeroPinned(true);
  };
  useEffect(() => {
    if (heroPinned || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") setHeroIndex((index) => (index + 1) % industries.length);
    }, HERO_ROTATE_MS);
    return () => window.clearInterval(timer);
  }, [heroPinned]);
  useEffect(() => {
    if (!("IntersectionObserver" in window)) return;
    const observer = new IntersectionObserver((entries) => entries.forEach((entry) => {
      if (entry.isIntersecting) { entry.target.classList.add("is-visible"); observer.unobserve(entry.target); }
    }), { threshold: 0.12 });
    pageRef.current?.querySelectorAll("[data-reveal], [data-illustration]").forEach((element) => observer.observe(element));
    return () => observer.disconnect();
  }, []);

  return <main className="syda-landing" ref={pageRef}>
    <a className="landing-skip" href="#main-content">Skip to content</a>
    <header className="landing-header">
      <Link className="landing-wordmark" to="/" aria-label="Syda home"><span className="syda-mark" aria-hidden="true"><i /><i /><i /></span>syda</Link>
      <nav aria-label="Main navigation"><a href="#dataset">Explore the data</a><a href="#workflow">How it works</a><a href="#stack">Models &amp; data</a></nav>
      <div className="landing-account"><ThemeToggle /><Link to="/login">Log in</Link><Link className={buttonVariants()} to="/register">Create workspace <ArrowRight data-icon="inline-end" /></Link><MobileNavigation /></div>
    </header>

    <section className="landing-hero landing-frame" id="main-content" aria-labelledby="hero-title">
      <HeroArt index={heroIndex} />
      <div className="hero-copy">
        <h1 id="hero-title"><span><span>Synthetic data.</span></span><span><span>Real-world logic.</span></span></h1>
        <p>Describe the world your data lives in, from orders and refunds to loan decisions, patient care, and subscriptions. Syda generates connected records that follow its rules, without using customer data.</p>
        <IndustrySwitcher className="hero-industries" label="Example industry" value={industries[heroIndex].key} onChange={chooseIndustry} />
        <div className="hero-actions"><Link className={buttonVariants({ size: "lg" })} to="/register">Build your first dataset <ArrowRight data-icon="inline-end" /></Link><a className="landing-text-link" href="#dataset">See it in action <ArrowRight aria-hidden="true" /></a></div>
      </div>
    </section>

    <section className="landing-demo landing-frame" id="dataset" aria-labelledby="dataset-title">
      <div className="dataset-copy" data-reveal>
        <h2 id="dataset-title">Follow the connections.</h2>
        <p>{industry.story}</p>
        <p>Select a record to inspect its fields and follow its links. Switch industries, or pick another {industry.entities[0].toLowerCase()} to explore a different path.</p>
      </div>
      <IndustrySwitcher className="demo-industries" label="Sample industry" value={industry.key} onChange={chooseIndustry} />
      <DatasetDemo key={industry.key} industry={industry} />
    </section>

    <section className="landing-workflow landing-frame" id="workflow" aria-labelledby="workflow-title">
      <div className="section-intro" data-reveal><h2 id="workflow-title">From brief<br />to dataset.</h2><p>Real systems have relationships, decisions, and exceptions. Your test data should, too.</p></div>
      <div className="workflow-exchanges" id="built-for">
        <article className="workflow-exchange">
          <div className="exchange-copy" data-reveal><h3>Describe the system.</h3><p>Start with the entities, lifecycle, and edge cases. Syda turns your brief into an editable scenario.</p></div>
          <div className="brief-fragment" data-ui data-reveal><div className="fragment-heading"><span>Your scenario</span><GitBranch aria-hidden="true" /></div><p>“{industry.brief}”</p><div className="schema-response">{industry.entities.map((entity) => <span key={entity}>{entity}</span>)}</div><span className="fragment-caption">Four entities, linked by their IDs.</span></div>
        </article>
        <article className="workflow-exchange">
          <div className="exchange-copy" data-reveal><h3>Keep the logic.</h3><p>Refine schemas, paths, and constraints before generating. Define how records behave together, beyond individual fields.</p></div>
          <div className="rules-fragment" data-ui data-reveal><div className="fragment-heading"><span>Scenario constraints</span><span>{industry.name}</span></div><ul>{industry.constraints.map(([rule, kind]) => <li key={rule}><span>{rule}</span><span>{kind}</span></li>)}</ul></div>
        </article>
        <article className="workflow-exchange">
          <div className="exchange-copy" data-reveal><h3>Inspect. Then export.</h3><p>Preview your tables and review quality checks. Export CSV or JSON when the data is ready for your tests.</p></div>
          <div className="export-fragment" data-ui data-reveal><div className="fragment-heading"><span>Sample relationship checks</span><span>{checks.filter((check) => check.pass).length} / {checks.length} passed</span></div><ul>{checks.map((check) => <li key={check.label}><span>{check.label}</span><span><Check aria-hidden="true" />{check.pass ? "Passed" : "Failed"}</span></li>)}</ul></div>
        </article>
      </div>
    </section>

    <section className="landing-stack landing-frame" id="stack" aria-labelledby="stack-title">
      <div className="section-intro" data-reveal><h2 id="stack-title">Fits the stack<br />you have.</h2><p>Bring your own model, start from your real schema, and generate the documents that go with your records.</p></div>
      <div className="stack-grid">
        <article className="stack-card" data-reveal>
          <div className="stack-card-heading"><KeyRound aria-hidden="true" /><h3>Your AI model</h3></div>
          <p>Pick a provider in settings and use your own API key. Keys are stored encrypted for your account.</p>
          <div className="stack-chips" data-ui>{["OpenAI", "Anthropic", "Google Gemini", "xAI", "Any OpenAI-compatible API"].map((name) => <span key={name}>{name}</span>)}</div>
        </article>
        <article className="stack-card" data-reveal>
          <div className="stack-card-heading"><Database aria-hidden="true" /><h3>Your database</h3></div>
          <p>Import table structure from a live connection or pasted DDL. Syda reads the structure, not your records unless you allow example values. Saved passwords are encrypted.</p>
          <div className="stack-chips" data-ui>{["PostgreSQL", "MySQL", "Oracle", "SQL Server"].map((name) => <span key={name}>{name}</span>)}</div>
          <ol className="stack-flow" data-ui aria-label="Database round trip"><li>Read schema</li><li>Generate</li><li>Write back</li></ol>
        </article>
        <article className="stack-card" data-reveal>
          <div className="stack-card-heading"><FileText aria-hidden="true" /><h3>Linked documents</h3></div>
          <p>Pick a type, such as an invoice, receipt, statement, letter, or clinical note, and Syda renders a styled PDF or HTML document for every {industry.document.per}, filled from the same records as your tables.</p>
          <div className="stack-document" data-ui aria-label={`Sample ${industry.document.title.toLowerCase()} generated from linked records`}>
            <div className="stack-document-title"><strong>{industry.document.title}</strong><span>PDF</span></div>
            <dl>{industry.document.lines.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
          </div>
        </article>
      </div>
    </section>

    <section className="landing-faq landing-frame" aria-labelledby="faq-title"><h2 id="faq-title" data-reveal>Before <br />you build.</h2><div className="faq-list">{questions.map(([question, answer]) => <details name="landing-faq" key={question} data-reveal><summary>{question}<Plus aria-hidden="true" /></summary><p>{answer}</p></details>)}</div></section>

    <CreativeFooter />
  </main>;
}
