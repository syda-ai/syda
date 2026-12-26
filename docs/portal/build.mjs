// Puts both sites under one folder, dist/: /python/, /studio/ and a front page.
import { cpSync, mkdirSync, rmSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const here = (path) => fileURLToPath(new URL(path, import.meta.url));
const out = here("../dist/");
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
cpSync(here("../python/dist/"), `${out}python/`, { recursive: true });
cpSync(here("../studio/dist/"), `${out}studio/`, { recursive: true });
cpSync(here("../shared/favicon.svg"), `${out}favicon.svg`);
cpSync(here("../shared/mark-dark.svg"), `${out}mark.svg`);
writeFileSync(`${out}index.html`, readFileSync(here("./index.html"), "utf8"));
console.log(`Docs in ${out}`);
