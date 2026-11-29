import { cn } from "@/lib/utils/cn";

interface HashLine {
  text: string;
  accent?: boolean;
  indent?: 0 | 1 | 2;
}

interface HashHeadingProps {
  lines: HashLine[];
  as?: "h1" | "h2" | "h3";
  size?: "sm" | "md" | "lg";
  className?: string;
}

const SIZE_CLASSES: Record<"sm" | "md" | "lg", string> = {
  sm: "text-[clamp(1.15rem,1.8vw,1.65rem)]",
  md: "text-[clamp(1.3rem,2.2vw,2.15rem)]",
  lg: "text-[clamp(1.5rem,3vw,2.85rem)]",
};

export function HashHeading({
  lines,
  as: Tag = "h2",
  size = "md",
  className,
}: HashHeadingProps) {
  return (
    <Tag
      className={cn(
        "max-w-full min-w-0 font-display font-black uppercase leading-[0.98] tracking-tight break-words [overflow-wrap:anywhere]",
        SIZE_CLASSES[size],
        className
      )}
    >
      {lines.map((line, idx) => (
        <span
          key={idx}
          className={cn(
            "block min-w-0",
            line.accent ? "text-signal" : "text-current",
            line.indent === 1 && (size === "sm" ? "pl-3 sm:pl-5" : "pl-4 md:pl-8"),
            line.indent === 2 && (size === "sm" ? "pl-6 sm:pl-10" : "pl-8 md:pl-14")
          )}
        >
          {line.text}
        </span>
      ))}
    </Tag>
  );
}
