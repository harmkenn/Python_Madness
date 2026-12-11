# React Madness 2027

Unified React + Vite navigation shell modeled after `Dash_Madness_2026/app.py`, serving all pages from one app against the local CSVs in `React_Madness_2027/data/`.

## Pages included
- **All Games** (`/all-games`) — Filterable, sortable table of all NCAA tournament games since 2008 (`FUHistory.csv`).
- **All Brackets** (`/all-brackets`) — Interactive year-by-year tournament bracket with mirrored regions, Final Four/Championship panel, team highlighting, and click-to-inspect matchup stats (`AllSchoolStats.csv`).
- **Update Data** (`/update-data`) — Sports-Reference Basic & Advanced stats importer, cleaner, per-game converter, and one-click combiner (`AllSchoolStats.csv` & `FUStats.csv`).

## Adding new pages
1. Create a component in `src/pages/`.
2. Add an entry to `PAGE_MODULES` in `src/App.jsx` (`{ title: "...", Component: ... }`).

## Run locally

```powershell
$env:Path = "C:\Program Files\nodejs;" + $env:Path
cd React_Madness_2027
npm.cmd run dev
```

Then open `http://localhost:5175`.
