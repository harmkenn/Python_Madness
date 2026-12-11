# React Madness 2027 · School Stats Collector

React + Vite app in `React_Madness_2027/apps` for fetching, importing, cleaning, and saving Sports-Reference Men's CBB Basic and Advanced school stats CSVs into `React_Madness_2027/data`.

## Run locally

```powershell
cd React_Madness_2027\apps
npm install
npm run dev
```

Then open `http://localhost:5173`.

## Notes
- **Direct Fetch** uses a standard HTTP request via Vite's local dev middleware. If Sports-Reference returns a Cloudflare `403` challenge, open the direct link in your browser, save the HTML (`Ctrl+S`) or click **Share & Export → Get table as CSV**, and drop/paste it into Step 2.
- Cleaning automatically drops the 5 blank spacer columns, renames duplicate `W`/`L` headers to `Conf_W`, `Conf_L`, `Home_W`, `Home_L`, `Away_W`, `Away_L`, removes repeated mid-table headers, and optionally extracts `Made_NCAA`.
