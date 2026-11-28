# UI primitives

Components in this directory were generated from the
[shadcn-vue registry](https://www.shadcn-vue.com/) and use Reka UI, Tailwind CSS,
and Lucide icons. Keep application logic in the surrounding components.

Local adaptations:

- Buttons default to the compact size. The `domain` variant preserves custom
  number-grid sizing and semantic selection states.
- Cards support a semantic `as` element and compact spacing.
- Native Select preserves numeric/null values and marks selected slotted options
  during server rendering.
- Command accepts a custom filter function so the application can retain its
  existing fuzzy search and keyword matching.
- All primitives import `cn` from `@/lib/utils`.

Theme tokens and domain layouts are defined in `src/design-system.css`.
