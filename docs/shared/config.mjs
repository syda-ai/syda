// One place for what both Syda docs sites share: brand, header, base path.
import starlight from "@astrojs/starlight";
import { fileURLToPath } from "node:url";

const shared = (file) => fileURLToPath(new URL(file, import.meta.url));

/**
 * DOCS_BASE serves a site under a path, as in the combined build (/python and
 * /studio on one host, docs.syda.ai). Without it each site is built for the
 * root of its own address (local preview). DOCS_SITE overrides the host the
 * combined build is for (a staging host); DOCS_NOINDEX=1 keeps search engines
 * out. `redirects` maps old page addresses to new ones.
 */
export function sydaDocs({ site, title, description, other, sidebar, editDir, redirects = {}, starlight: extra = {} }) {
  const base = process.env.DOCS_BASE || "/";
  const combined = base !== "/";
  const otherUrl = combined ? other.combinedPath : other.url;
  const noindex = process.env.DOCS_NOINDEX === "1";
  return {
    site: process.env.DOCS_SITE || site,
    base,
    trailingSlash: "always",
    // Astro adds the base to the old addresses but not to the targets.
    redirects: Object.fromEntries(Object.entries(redirects).map(([from, to]) => [from, base.replace(/\/$/, "") + to])),
    vite: {
      define: {
        "import.meta.env.SYDA_OTHER_URL": JSON.stringify(otherUrl || ""),
        "import.meta.env.SYDA_OTHER_LABEL": JSON.stringify(other.label),
        // The combined build has a front page listing both sites; link back to it.
        "import.meta.env.SYDA_HOME_URL": JSON.stringify(combined ? "/" : ""),
      },
    },
    integrations: [
      starlight({
        title,
        description,
        logo: { light: shared("./mark.svg"), dark: shared("./mark-dark.svg") },
        favicon: "/favicon.svg",
        customCss: [shared("./brand.css")],
        components: { SocialIcons: shared("./SiteSwitch.astro"), Hero: shared("./Hero.astro") },
        social: [{ icon: "github", label: "GitHub", href: "https://github.com/syda-ai/syda" }],
        editLink: { baseUrl: `https://github.com/syda-ai/syda/edit/main/docs/${editDir}/` },
        lastUpdated: false,
        sidebar,
        head: noindex ? [{ tag: "meta", attrs: { name: "robots", content: "noindex" } }] : [],
        ...extra,
      }),
    ],
  };
}
