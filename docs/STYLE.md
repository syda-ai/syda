# Writing the Syda docs

Two sites live here, both built with [Astro Starlight](https://starlight.astro.build):

| Folder    | Site                         | For                                         |
|-----------|------------------------------|---------------------------------------------|
| `python/` | Syda for Python (docs.syda.ai/python/) | Developers using the `syda` library, CLI and MCP server |
| `studio/` | Syda Studio (docs.syda.ai/studio/) | People who run Studio and use it in a browser |

`shared/` holds the brand (colours, fonts, logo) and the configuration both sites use.

## Run them

```bash
cd docs
npm install
npm run dev:python      # or dev:studio, then open the printed address
npm run build           # both sites, each for the root of its own address
npm run build:combined  # what docs.syda.ai serves: /python/ and /studio/, plus a front page (in dist/)
```

## Pages

- One page answers one question or does one task. Its title says which, in sentence case: "Link tables", not "Foreign Keys".
- Every page has `title` and `description` (one sentence, under 160 characters) in its frontmatter.
- Open with one or two sentences saying what the reader will be able to do. No "In this guide we will…".
- The sidebar order is set in each site's `astro.config.mjs`. Adding a page means adding it there too.
- Use `.mdx` when a page needs components; plain `.md` otherwise.

## Words

- Plain words and short sentences. Say "you". Write for someone who has never seen Syda.
- Name things the way the product does: the button is "Review plan", the tab is "Documents".
- No marketing words (seamless, powerful, effortless, cutting-edge, leverage).
- US English. Numbers as digits.
- Explain a term the first time it appears, or link to where it is explained.

## Code

- Every example must work with the current code. Check names, arguments and defaults in the source before writing them down; run the example when it needs no API key.
- Show the shortest example that does the job, then the options.
- Give code blocks a `title` when the file name matters: ` ```python title="generate.py" `.
- Never put a real API key, password or token in an example. Use `sk-ant-...` style placeholders or environment variables.

## Links

- Link between pages with **relative** paths ending in `/`, so the site works under any base path: from `guides/schemas/` to `guides/relationships/` write `../relationships/`; from the home page write `guides/schemas/`.
- Link to the other site with its full address.

## Components

```mdx
import { Steps, Tabs, TabItem, Aside, Card, CardGrid, LinkCard, Badge } from "@astrojs/starlight/components";
```

- `Steps` around a numbered list for procedures.
- `Tabs` for the same thing done different ways (dict, YAML, JSON; macOS, Linux, Windows). Add `syncKey` so the choice sticks across the page.
- `Aside` (`note`, `tip`, `caution`, `danger`) at most twice a page, for something the reader would otherwise get wrong.
- `CardGrid` with `LinkCard`s to point to the next pages.

## What never goes in these docs

- How or where Syda's own hosted service is deployed: cloud providers, accounts, servers, internal hostnames.
- Anything about private repositories or unreleased commercial features.
