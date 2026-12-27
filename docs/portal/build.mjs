// Puts both sites under one folder, dist/: /python/, /studio/ and a front page.
import { cpSync, mkdirSync, rmSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const here = (path) => fileURLToPath(new URL(path, import.meta.url));
const out = here("../dist/");
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
cpSync(here("../python/dist/"), `${out}python/`, { recursive: true });
cpSync(here("../studio/dist/"), `${out}studio/`, { recursive: true });
// Pages that don't exist: the server shows /studio/404.html under /studio/ and
// this one everywhere else.
cpSync(here("../python/dist/404.html"), `${out}404.html`);
cpSync(here("../shared/favicon.svg"), `${out}favicon.svg`);
cpSync(here("../shared/mark-dark.svg"), `${out}mark.svg`);
// The front page and robots.txt follow the same settings as the two sites.
const site = (process.env.DOCS_SITE || "https://docs.syda.ai").replace(/\/$/, "");
const noindex = process.env.DOCS_NOINDEX === "1";
const robotsMeta = noindex ? '  <meta name="robots" content="noindex">\n' : "";
writeFileSync(`${out}index.html`, readFileSync(here("./index.html"), "utf8").replace("<!--robots-->\n", robotsMeta));
writeFileSync(`${out}robots.txt`, noindex
  ? "User-agent: *\nDisallow: /\n"
  : `User-agent: *\nAllow: /\n\nSitemap: ${site}/python/sitemap-index.xml\nSitemap: ${site}/studio/sitemap-index.xml\n`);
console.log(`Docs in ${out}`);
