import { Link } from "react-router-dom";
import { Compass, MessageSquareText } from "lucide-react";
import { EmptyState } from "../components/ui/Feedback";

export function NotFoundPage() {
  return (
    <div className="not-found">
      <EmptyState
        icon={<Compass size={22} />}
        title="Page not found"
        description="The page you followed does not exist in this workspace. Head back to the overview or start a conversation."
        action={
          <div style={{ display: "flex", gap: 8 }}>
            <Link to="/" className="btn btn--secondary btn--md">
              Go to overview
            </Link>
            <Link to="/chat" className="btn btn--primary btn--md">
              <MessageSquareText size={15} aria-hidden="true" />
              Open assistant
            </Link>
          </div>
        }
      />
    </div>
  );
}
