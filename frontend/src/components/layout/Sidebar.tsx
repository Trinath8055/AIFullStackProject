import { Link, NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  Boxes,
  ChevronRight,
  History,
  LayoutDashboard,
  MessageSquareText,
  Plus,
  Settings,
  Sparkles,
} from "lucide-react";
import { useAppStatus } from "../../context/AppStatusContext";
import { useConversations } from "../../context/ConversationsContext";
import { formatRelativeTime } from "../../lib/format";
import { StatusDot } from "../ui/Badge";

const PRIMARY_NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/chat", label: "Assistant", icon: MessageSquareText, end: false },
  { to: "/history", label: "History", icon: History, end: false },
] as const;

const PLATFORM_NAV = [
  { to: "/models", label: "Models", icon: Boxes, end: false },
  { to: "/system", label: "System", icon: Activity, end: false },
  { to: "/settings", label: "Settings", icon: Settings, end: false },
] as const;

interface SidebarProps {
  onNavigate?: () => void;
}

export function Sidebar({ onNavigate }: SidebarProps) {
  const { status, llmConfig, apiReachable } = useAppStatus();
  const { conversations } = useConversations();
  const location = useLocation();
  const recent = conversations.slice(0, 4);

  const assistantReady = Boolean(llmConfig?.configured);
  const apiTone = !apiReachable
    ? "danger"
    : status?.status === "ok"
      ? "success"
      : "warning";

  return (
    <aside className="sidebar">
      <Link to="/" className="brand" onClick={onNavigate}>
        <span className="brand__mark" aria-hidden="true">
          VJ
        </span>
        <span className="brand__copy">
          <span className="brand__name">VJ Assist</span>
          <span className="brand__tagline">Support intelligence</span>
        </span>
      </Link>

      <Link
        to="/chat"
        className="sidebar__new-chat"
        onClick={onNavigate}
      >
        <Plus size={16} aria-hidden="true" />
        New conversation
      </Link>

      <nav className="sidebar__nav" aria-label="Primary navigation">
        <p className="sidebar__label">Workspace</p>
        {PRIMARY_NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={onNavigate}
            className={({ isActive }) =>
              `sidebar__link${isActive ? " sidebar__link--active" : ""}`
            }
          >
            <Icon size={17} aria-hidden="true" />
            <span>{label}</span>
          </NavLink>
        ))}

        <p className="sidebar__label sidebar__label--spaced">Platform</p>
        {PLATFORM_NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={onNavigate}
            className={({ isActive }) =>
              `sidebar__link${isActive ? " sidebar__link--active" : ""}`
            }
          >
            <Icon size={17} aria-hidden="true" />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>

      {recent.length > 0 ? (
        <div className="sidebar__recent">
          <div className="sidebar__recent-head">
            <p className="sidebar__label">Recent</p>
            <Link
              to="/history"
              className="sidebar__see-all"
              onClick={onNavigate}
            >
              View all
            </Link>
          </div>
          {recent.map((conversation) => {
            const active = location.pathname === `/chat/${conversation.id}`;
            return (
              <Link
                key={conversation.id}
                to={`/chat/${conversation.id}`}
                onClick={onNavigate}
                className={`sidebar__thread${
                  active ? " sidebar__thread--active" : ""
                }`}
              >
                <MessageSquareText size={14} aria-hidden="true" />
                <span className="sidebar__thread-body">
                  <span className="sidebar__thread-title">
                    {conversation.title}
                  </span>
                  <span className="sidebar__thread-meta">
                    {formatRelativeTime(conversation.updatedAt)}
                  </span>
                </span>
              </Link>
            );
          })}
        </div>
      ) : null}

      <div className="sidebar__spacer" />

      <Link to="/system" className="sidebar__status" onClick={onNavigate}>
        <div className="sidebar__status-top">
          <StatusDot tone={apiTone} pulse={apiReachable} />
          <span className="sidebar__status-title">
            {!apiReachable
              ? "API unreachable"
              : assistantReady
                ? "Assistant connected"
                : "Assistant not configured"}
          </span>
          <ChevronRight size={14} aria-hidden="true" />
        </div>
        <p className="sidebar__status-detail">
          {llmConfig?.model ?? "Waiting for API"} · v
          {status?.application.version ?? "0.8.0"}
        </p>
      </Link>

      <div className="sidebar__footer">
        <Sparkles size={13} aria-hidden="true" />
        <span>Day 8 · Secure LLM workspace</span>
      </div>
    </aside>
  );
}
