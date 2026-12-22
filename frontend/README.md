# GridPulse AI — Frontend

Dependency-free single-page application served by the FastAPI backend at `/`.

- `index.html` — app shell (sidebar, topbar, modal/toast roots).
- `assets/app.css` — dark navy/teal theme, responsive layout.
- `assets/api.js` — fetch client, formatting, toast/confirm helpers.
- `assets/charts.js` — hand-rolled SVG line/bar/rank charts (no external libs).
- `assets/pages.js` — all ten modules: Overview, Data Explorer, Forecasting Centre, Forecast Analysis, Model Centre, Feeder Intelligence, Explainability, Anomaly Detection, Reports, System Health.
- `assets/app.js` — hash router and layout.

No build step or Node.js required. If a React/Vite migration is desired later, the API contract under `/api/v1` is unchanged.
