# React Madness 2027 · All Brackets

React + Vite port of `Dash_Madness_2026/subapps/all_brackets.py`, reading directly from `React_Madness_2027/data/FUHistory.csv` (and optionally showing per-game team stats from `AllSchoolStats.csv` when you click any game card).

## Run locally

```powershell
$env:Path = "C:\Program Files\nodejs;" + $env:Path
cd React_Madness_2027\all_brackets
npm.cmd install
npm.cmd run dev
```

Then open `http://localhost:5174`.
