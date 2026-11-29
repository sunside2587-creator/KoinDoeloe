import { cn } from "@/lib/utils/cn";

interface SlashMarkProps {
  animated?: boolean;
  invert?: boolean;
  className?: string;
}

export function SlashMark({
  animated = false,
  invert = false,
  className,
}: SlashMarkProps) {
  const barColor = invert ? "bg-paper" : "bg-ink";
  return (
    <span
      aria-hidden="true"
      className={cn("inline-flex items-center gap-1.5 select-none", className)}
    >
      <span
        className={cn(
          "inline-block h-2.5 w-4 -skew-x-[22deg]",
          barColor,
          animated && "animate-slash-1"
        )}
      />
      <span
        className={cn(
          "inline-block h-2.5 w-4 -skew-x-[22deg]",
          barColor,
          animated && "animate-slash-2"
        )}
      />
      <span
        className={cn(
          "inline-block h-2.5 w-4 -skew-x-[22deg]",
          barColor,
          animated && "animate-slash-3"
        )}
      />
    </span>
  );
}
