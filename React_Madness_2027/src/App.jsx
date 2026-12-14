/**
 * React entry point and navigation shell for React Madness 2027
 * (modeled after Dash_Madness_2026/app.py).
 */
import React, { useEffect, useState } from "react";
import AllGamesPage from "./pages/AllGamesPage.jsx";
import AllBracketsPage from "./pages/AllBracketsPage.jsx";
import SeedHistoryPage from "./pages/SeedHistoryPage.jsx";
import TeamStatsPage from "./pages/TeamStatsPage.jsx";
import PredictBracketPage from "./pages/PredictBracketPage.jsx";
import BracketMakerPage from "./pages/BracketMakerPage.jsx";
import SchoolStatsPage from "./pages/SchoolStatsPage.jsx";

const PAGE_MODULES = [
  { title: "All Games", Component: AllGamesPage },
  { title: "All Brackets", Component: AllBracketsPage },
  { title: "Seed History", Component: SeedHistoryPage },
  { title: "Team Stats", Component: TeamStatsPage },
  { title: "Predict Bracket", Component: PredictBracketPage },
  { title: "Bracket Maker", Component: BracketMakerPage },
  { title: "Update Data", Component: SchoolStatsPage },
];

function toPath(title) {
  return `/${title.toLowerCase().replace(/\s+/g, "-").replace(/·/g, "").replace(/^-+|-+$/g, "")}`;
}

const PAGES = PAGE_MODULES.map((mod) => ({
  ...mod,
  path: toPath(mod.title),
}));

const DEFAULT_PATH = PAGES[0].path;

function resolvePage(pathname) {
  const clean = (pathname || "/").replace(/\/+$/, "") || "/";
  if (clean === "/") return PAGES[0];
  return PAGES.find((p) => p.path === clean) || PAGES[0];
}

export default function App() {
  const [pathname, setPathname] = useState(() => window.location.pathname);

  useEffect(() => {
    const onPopState = () => setPathname(window.location.pathname);
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const currentPage = resolvePage(pathname);
  const ActiveComponent = currentPage.Component;

  useEffect(() => {
    document.title = `${currentPage.title} · React Madness 2027`;
  }, [currentPage.title]);

  function navigate(e, targetPath) {
    e.preventDefault();
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, "", targetPath);
      setPathname(targetPath);
      window.scrollTo(0, 0);
    }
  }

  return (
    <div className="shell">
      <aside className="sidebar">
        <h2 className="sidebar-title">React Madness 2027</h2>
        <p className="sidebar-author">by Ken Harmon</p>
        <nav className="nav-list" aria-label="Main navigation">
          {PAGES.map((page) => {
            const active = page.path === currentPage.path;
            return (
              <a
                key={page.path}
                href={page.path}
                className={`nav-link ${active ? "active" : ""}`}
                onClick={(e) => navigate(e, page.path)}
              >
                {page.title}
              </a>
            );
          })}
        </nav>
        <hr className="sidebar-rule" />
        <small className="sidebar-footer">React edition · local data files</small>
      </aside>

      <main className="main-pane">
        <ActiveComponent />
      </main>
    </div>
  );
}
