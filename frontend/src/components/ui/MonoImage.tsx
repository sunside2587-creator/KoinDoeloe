import { useState } from "react";
import { cn } from "@/lib/utils/cn";

interface MonoImageProps {
  src: string;
  alt: string;
  width: number;
  height: number;
  className?: string;
  imgClassName?: string;
  allowToggle?: boolean;
  defaultColor?: boolean;
  priority?: boolean;
}

export function MonoImage({
  src,
  alt,
  width,
  height,
  className,
  imgClassName,
  allowToggle = true,
  defaultColor = true,
  priority = false,
}: MonoImageProps) {
  const [isColor, setIsColor] = useState(defaultColor);

  return (
    <div className={cn("relative overflow-hidden bg-ink/10", className)}>
      <img
        src={src}
        alt={alt}
        width={width}
        height={height}
        fetchPriority={priority ? "high" : undefined}
        loading={priority ? undefined : "lazy"}
        style={{
          filter: isColor ? "none" : "grayscale(100%) contrast(1.25)",
        }}
        className={cn(
          "h-full w-full object-cover transition-all duration-300",
          imgClassName
        )}
      />
      {allowToggle && (
        <button
          type="button"
          onClick={() => setIsColor((v) => !v)}
          aria-pressed={!isColor}
          className={cn(
            "absolute right-2.5 bottom-2.5 border px-2.5 py-1.5 font-mono text-[10px] font-medium uppercase tracking-[0.12em] transition-colors",
            isColor
              ? "border-paper/40 bg-ink/85 text-paper hover:bg-signal-strong"
              : "border-white/50 bg-signal-strong text-white hover:bg-ink"
          )}
        >
          {isColor ? "MODE HITAM PUTIH" : "LIHAT WARNA ASLI"}
        </button>
      )}
    </div>
  );
}
