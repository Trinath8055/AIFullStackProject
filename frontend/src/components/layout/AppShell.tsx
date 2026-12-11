import { useEffect, useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { Sidebar } from "./Sidebar";
import { Topbar } from "./Topbar";

const PAGE_TITLES: Array<[string, string]> = [
  ["/chat", "Assistant"],
  ["/history", "History"],
  ["/models", "Models"],
  ["/system", "System"],
  ["/settings", "Settings"],
  ["/", "Overview"],
];

function titleForPath(pathname: string): string {
  const match = PAGE_TITLES.find(
    ([path]) => path !== "/" && pathname.startsWith(path),
  );
  if (match) {
    return match[1];
  }
  if (pathname === "/") {
    return "Overview";
  }
  return "Not found";
}

export function AppShell() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    document.title = `${titleForPath(location.pathname)} · VJ Assist AI`;
  }, [location.pathname]);

  useEffect(() => {
    if (!mobileOpen) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMobileOpen(false);
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen]);

  return (
    <div className="shell">
      <div
        className={`shell__sidebar${mobileOpen ? " shell__sidebar--open" : ""}`}
      >
        <Sidebar onNavigate={() => setMobileOpen(false)} />
      </div>

      {mobileOpen ? (
        <button
          type="button"
          className="shell__overlay"
          aria-label="Close navigation"
          onClick={() => setMobileOpen(false)}
        />
      ) : null}

      <div className="shell__main">
        <Topbar onOpenMenu={() => setMobileOpen(true)} />
        <main className="shell__content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
