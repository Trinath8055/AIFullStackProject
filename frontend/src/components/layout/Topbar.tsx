import { Link, useLocation } from "react-router-dom";
import { BookOpen, Menu, Plus } from "lucide-react";
import { useAppStatus } from "../../context/AppStatusContext";
import { StatusDot } from "../ui/Badge";

const SECTION_TITLES: Record<string, string> = {
  "/": "Overview",
  "/chat": "Assistant",
  "/history": "History",
  "/models": "Models",
  "/system": "System",
  "/settings": "Settings",
};

function sectionTitle(pathname: string): string {
  if (pathname.startsWith("/chat")) {
    return "Assistant";
  }
  for (const [path, title] of Object.entries(SECTION_TITLES)) {
    if (path !== "/" && pathname.startsWith(path)) {
      return title;
    }
  }
  return SECTION_TITLES[pathname] ?? "Workspace";
}

interface TopbarProps {
  onOpenMenu: () => void;
}

export function Topbar({ onOpenMenu }: TopbarProps) {
  const location = useLocation();
  const { status, apiReachable } = useAppStatus();
  const title = sectionTitle(location.pathname);

  const tone = !apiReachable
    ? "danger"
    : status?.status === "ok"
      ? "success"
      : "warning";
  const label = !apiReachable
    ? "API offline"
    : status?.status === "ok"
      ? "All systems normal"
      : "Degraded";

  return (
    <header className="topbar">
      <div className="topbar__left">
        <button
          type="button"
          className="topbar__menu"
          onClick={onOpenMenu}
          aria-label="Open navigation"
        >
          <Menu size={20} />
        </button>
        <div className="topbar__crumb">
          <span className="topbar__crumb-root">VJ Assist</span>
          <span className="topbar__crumb-separator" aria-hidden="true">
            /
          </span>
          <span className="topbar__crumb-current">{title}</span>
        </div>
      </div>

      <div className="topbar__right">
        <Link to="/system" className={`status-pill status-pill--${tone}`}>
          <StatusDot tone={tone} pulse={apiReachable} />
          <span>{label}</span>
        </Link>
        <a
          className="topbar__icon-link"
          href="/docs"
          target="_blank"
          rel="noreferrer"
          aria-label="Open API documentation"
          title="API documentation"
        >
          <BookOpen size={18} />
        </a>
        <Link to="/chat" className="btn btn--primary btn--sm topbar__cta">
          <Plus size={15} aria-hidden="true" />
          <span className="topbar__cta-label">New chat</span>
        </Link>
      </div>
    </header>
  );
}
