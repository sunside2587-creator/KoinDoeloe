import { cn } from "@/lib/utils/cn";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Link } from "react-router-dom";

interface PillButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  children: ReactNode;
  variant?: "light" | "dark";
  to?: string;
}

export function PillButton({
  children,
  variant = "light",
  to,
  className,
  ...props
}: PillButtonProps) {
  const styles = cn(
    "inline-flex min-h-[44px] items-center justify-center rounded-full border px-5 py-2 font-mono text-[11px] font-medium uppercase tracking-[0.14em] transition-colors",
    variant === "light"
      ? "border-ink/40 text-ink hover:border-ink hover:bg-ink hover:text-paper disabled:opacity-40"
      : "border-paper/40 text-paper hover:border-paper hover:bg-paper hover:text-ink disabled:opacity-40",
    className
  );

  if (to) {
    return (
      <Link to={to} className={styles}>
        {children}
      </Link>
    );
  }

  return (
    <button type="button" className={styles} {...props}>
      {children}
    </button>
  );
}

interface ActionButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  children: ReactNode;
  variant?: "white" | "ink" | "signal";
  to?: string;
}

export function ActionButton({
  children,
  variant = "ink",
  to,
  className,
  ...props
}: ActionButtonProps) {
  const styles = cn(
    "inline-flex min-h-[48px] items-center justify-center px-7 py-3 font-mono text-xs font-bold uppercase tracking-[0.16em] transition-colors",
    variant === "white" &&
      "bg-white text-ink hover:bg-signal hover:text-white disabled:opacity-40",
    variant === "ink" &&
      "bg-ink text-paper hover:bg-signal-strong hover:text-white disabled:opacity-40",
    variant === "signal" &&
      "bg-signal-strong text-white hover:bg-ink disabled:opacity-40",
    className
  );

  if (to) {
    return (
      <Link to={to} className={styles}>
        {children}
      </Link>
    );
  }

  return (
    <button type="button" className={styles} {...props}>
      {children}
    </button>
  );
}
