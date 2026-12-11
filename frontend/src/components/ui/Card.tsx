import type { ReactNode } from "react";

interface CardProps {
  children: ReactNode;
  className?: string;
  padded?: boolean;
}

export function Card({ children, className = "", padded = true }: CardProps) {
  return (
    <section
      className={`card${padded ? " card--padded" : ""}${
        className ? ` ${className}` : ""
      }`}
    >
      {children}
    </section>
  );
}

interface CardHeaderProps {
  title: string;
  description?: string;
  action?: ReactNode;
  icon?: ReactNode;
}

export function CardHeader({
  title,
  description,
  action,
  icon,
}: CardHeaderProps) {
  return (
    <div className="card-header">
      <div className="card-header__copy">
        <div className="card-header__title-row">
          {icon ? (
            <span className="card-header__icon" aria-hidden="true">
              {icon}
            </span>
          ) : null}
          <h2 className="card-title">{title}</h2>
        </div>
        {description ? (
          <p className="card-description">{description}</p>
        ) : null}
      </div>
      {action ? <div className="card-header__action">{action}</div> : null}
    </div>
  );
}
