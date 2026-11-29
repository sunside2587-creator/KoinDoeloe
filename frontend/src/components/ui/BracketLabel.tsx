import { cn } from "@/lib/utils/cn";
import type { ReactNode } from "react";

interface BracketLabelProps {
  children: ReactNode;
  variant?: "default" | "signal" | "invert";
  className?: string;
}

export function BracketLabel({
  children,
  variant = "default",
  className,
}: BracketLabelProps) {
  const color =
    variant === "signal"
      ? "text-signal-strong"
      : variant === "invert"
        ? "text-paper/80"
        : "text-muted";

  return (
    <span
      className={cn(
        "font-mono text-[11px] font-medium uppercase tracking-[0.14em]",
        color,
        className
      )}
    >
      [{children}]
    </span>
  );
}
