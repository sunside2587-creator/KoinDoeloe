import { useEffect, useState } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { Menu, X } from "lucide-react";
import { PillButton } from "@/components/ui/Buttons";
import { cn } from "@/lib/utils/cn";

const NAV_ITEMS = [
  { to: "/identifikasi", label: "IDENTIFIKASI" },
  { to: "/katalog", label: "KATALOG" },
  { to: "/metodologi", label: "METODOLOGI" },
  { to: "/riwayat", label: "RIWAYAT" },
] as const;

export function BrandMark({ invert = false }: { invert?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2.5 select-none">
      <svg
        width="26"
        height="26"
        viewBox="0 0 26 26"
        fill="none"
        aria-hidden="true"
        className={invert ? "text-paper" : "text-ink"}
      >
        <path
          d="M2 5H13L2 21H13M13 5L24 21H13"
          stroke="currentColor"
          strokeWidth="3.2"
          strokeLinecap="square"
          strokeLinejoin="miter"
        />
      </svg>
      <span
        className={cn(
          "font-display text-sm font-black uppercase tracking-[0.12em]",
          invert ? "text-paper" : "text-ink"
        )}
      >
        KoinDoeloe
      </span>
    </span>
  );
}

export function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    setMenuOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    if (!menuOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [menuOpen]);

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-paper/95 backdrop-blur-xs">
      <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between border-x border-line px-4 md:px-8">
        <Link to="/" aria-label="KoinDoeloe Beranda" className="py-2">
          <BrandMark />
        </Link>

        <nav aria-label="Navigasi Utama" className="hidden items-center gap-6 lg:flex">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                cn(
                  "py-2 font-mono text-[11px] font-medium uppercase tracking-[0.14em] transition-colors",
                  isActive
                    ? "text-signal-strong underline underline-offset-4"
                    : "text-ink/80 hover:text-ink"
                )
              }
            >
              [{item.label}]
            </NavLink>
          ))}
        </nav>

        <div className="flex items-center gap-3">
          <div className="hidden lg:block">
            <PillButton to="/identifikasi">MULAI IDENTIFIKASI</PillButton>
          </div>
          <button
            type="button"
            onClick={() => setMenuOpen(true)}
            aria-label="Buka menu navigasi"
            aria-expanded={menuOpen}
            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center border border-line text-ink lg:hidden"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {menuOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Menu Navigasi"
          className="fixed inset-0 z-50 flex flex-col justify-between bg-ink p-6 text-paper lg:hidden"
        >
          <div className="flex items-center justify-between border-b border-paper/20 pb-4">
            <BrandMark invert />
            <button
              type="button"
              onClick={() => setMenuOpen(false)}
              aria-label="Tutup menu navigasi"
              className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center border border-paper/30 text-paper"
            >
              <X className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>

          <nav aria-label="Menu Mobile" className="flex flex-col gap-4 py-8">
            <NavLink
              to="/"
              className="font-display text-3xl font-black uppercase tracking-tight text-paper hover:text-signal"
            >
              #BERANDA
            </NavLink>
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  cn(
                    "font-display text-3xl font-black uppercase tracking-tight",
                    isActive ? "text-signal" : "text-paper hover:text-signal"
                  )
                }
              >
                #{item.label}
              </NavLink>
            ))}
          </nav>

          <div className="border-t border-paper/20 pt-4">
            <PillButton variant="dark" to="/identifikasi" className="w-full">
              IDENTIFIKASI KOIN SEKARANG
            </PillButton>
          </div>
        </div>
      )}
    </header>
  );
}
