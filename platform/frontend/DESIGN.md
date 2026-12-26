# Studio design language: Linked

Studio's look is built from the Syda mark: three tilted capsules joined like linked records.
The rules below say what each thing on screen is and what state it is in. Follow them in every
new screen; the tokens live in `app/app.css` and the shared pieces in `app/components/ui/` and
`app/components/studio/status.tsx`.

## Shape says what it is

| Shape | Meaning | Use |
|---|---|---|
| Solid block | The main action on the screen. Use one per screen or panel. | `<Button>` |
| Bordered block | Another action. | `<Button variant="outline">` |
| Tinted block | A quiet action: Cancel, Back, Replace. | `<Button variant="secondary">` |
| Red bordered block | Removes or deletes something. | `<Button variant="destructive">` |
| Dashed, striped block | Can't be used yet. Applied automatically to disabled buttons. | `disabled` |
| Borderless | Only icon buttons and rows inside a list or menu. Never for words. | `variant="ghost"` |
| Capsule | A label you read. Never pressable. | `<Badge>`, `<StatusBadge>` |
| Underlined text | Goes somewhere. | `text-link underline` |
| Tinted row with an arrow | Opens more options. | see Settings → Advanced options |
| Bordered field | Type here. | `<Input>`, `<Select>`, `<Textarea>` |

## Colour says how it went

One colour per job, so no colour has to mean two things.

| Token | Means |
|---|---|
| `primary` | Press me. Forest in light mode, pale mint in dark mode. |
| `link` | Takes you somewhere. |
| `selected` | The chosen row or item. |
| `success` | Done. |
| `warning` | Done, but needs your review. |
| `destructive` | Failed, or removes something. |
| `neutral` | Waiting, working, or not set up yet. |

Each status token has `-soft` (background) and `-fill` (graphics) variants. Every text pair passes WCAG AA
(4.5:1) and every graphic passes 3:1, in light and dark.

## Status signs

A status is always the capsule sign **and** a word, so it never depends on colour alone.

| Sign | Status |
|---|---|
| Filled capsule | Done, complete, connected |
| Broken capsule | Failed |
| Half-filled capsule | Needs review |
| Hollow capsule | Waiting, queued, cancelled |
| Dashed capsule | Needs setup (for example, a key) |
| Pulsing hollow capsule | Working |

Use `<StatusBadge tone sign>` for a tag, `<StatusMessage tone>` for a message after an action, and
`<JobStatusBadge job>` for a generation run.

## Progress mark

`<RunMark job>` draws the Syda mark with one capsule per step of a run: design, generate, check.
A step is filled when done, outlined and moving while it runs, broken in red when it failed, and amber
when the run finished but needs review.

## Type

- Headings: Bricolage Grotesque.
- Everything else: Figtree.
- Facts from the user's data (model names, IDs, row counts, addresses): Red Hat Mono, via `font-mono`.

## Shape and spacing

Buttons and fields have 12 px corners (`rounded-lg`) and a 1.5 px edge; cards have 22 px corners and a hairline
border, with no shadow. The sidebar is forest in both modes, and its main button is mint.

The public home page (`.syda-landing`) keeps its own styles and pill-shaped buttons.
