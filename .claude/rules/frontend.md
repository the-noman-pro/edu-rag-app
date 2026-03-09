---
applyTo: "frontend/**"
---

# Frontend Conventions (Next.js 16 + shadcn/ui v4)

## Stack

Next.js 16 (App Router), React 19, TypeScript 5 (strict), Tailwind CSS v4 (CSS-native config), shadcn/ui v4 (radix-nova style), lucide-react icons, next-themes (dark mode).

## Imports

- Always use `@/` path alias for all imports — never relative paths (`../../`).
- Type-only imports: `import type { ... } from "@/types"`.
- shadcn/ui components: `import { Button } from "@/components/ui/button"`.
- Icons: `import { IconName } from "lucide-react"` — no other icon library.
- Class merging: `import { cn } from "@/lib/utils"`.

## Components

- **All pages and components are client components** (`"use client"` directive). Only the root `app/layout.tsx` is a server component.
- Page components: `export default function XxxPage() { ... }` with a standard header:
  ```tsx
  <div>
    <h1 className="text-3xl font-bold tracking-tight">Title</h1>
    <p className="mt-1 text-muted-foreground">Description.</p>
  </div>
  ```
- Layout/shared components: named exports (`export function Sidebar()`), not default.
- Sub-components may be co-located in the same file below the main export, preceded by a `/* ---- Name ---- */` comment.
- Helper functions go at the top of the file between imports and the component.

## State Management

- React hooks only: `useState`, `useEffect`, `useCallback`, `useRef`.
- Cross-cutting concerns (auth, theme) use React Context with a provider + `useXxx` consumer hook.
- Provider files in `src/providers/`, exporting both the provider component and hook. Hook throws if used outside provider.
- No global state libraries (Redux, Zustand, etc.).

## API Calls

- All API calls go through `src/lib/api.ts` — never call `fetch()` directly in components.
- Each endpoint is a separate exported async function.
- In components: wrap calls in `try/catch/finally` with local `loading` state.
- Set empty fallback on error — no toast notifications.
- Polling uses `setInterval` with `useRef` for cleanup.

## Types

- All TypeScript interfaces live in `src/types/index.ts`.
- Use `interface` (not `type`) for object shapes.
- Optional fields: `field?: Type`. Nullable fields: `field: Type | null`.
- Keep in sync with `api/schemas.py` on the backend.

## Styling

- Utility-first Tailwind classes inline on JSX.
- Use semantic color tokens: `text-muted-foreground`, `bg-primary/10`, `text-destructive`, `border-border/50` — never raw color values (`text-gray-500`).
- Opacity via Tailwind slash notation: `primary/10`.
- Tailwind v4: no `tailwind.config.ts` — theming is done in `globals.css` via `@theme inline { }` with `oklch` color space.
- Dark mode: class-based via `next-themes`, default theme is `dark`.

## File Organization

```
frontend/src/
  app/layout.tsx               # Root layout (server component only)
  app/login/page.tsx           # Public page
  app/(dashboard)/layout.tsx   # Auth-guarded layout
  app/(dashboard)/*/page.tsx   # Dashboard pages
  components/layout/           # Sidebar, Header, ThemeToggle
  components/ui/               # shadcn primitives (do not edit manually)
  lib/api.ts                   # Centralized API client
  lib/utils.ts                 # cn() utility
  providers/                   # Context providers
  types/index.ts               # All interfaces
```
