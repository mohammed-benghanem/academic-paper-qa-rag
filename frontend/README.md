# Frontend

React + TypeScript + Vite SPA for the Academic Paper Q&A backend. See the [repo-level README](../README.md) for the full project overview, architecture, and setup instructions.

## Scripts

```bash
npm run dev           # start the Vite dev server (http://localhost:5173)
npm run build          # type-check and build for production
npm run preview        # preview the production build locally
npm test               # run the Vitest suite
npm run lint           # oxlint
npm run format:check   # Prettier check (npm run format to auto-fix)
```

## Environment

Copy `.env.example` to `.env.local` and set `VITE_API_URL` if the backend isn't on `http://localhost:8000`. Vite bakes this in at build time, so for Docker builds it's passed as a build arg instead (see the root `docker-compose.yml`).
