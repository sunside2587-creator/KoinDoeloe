import type { ReactNode } from "react";
import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";

export function PageShell({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col bg-paper text-ink">
      <Navbar />
      <main className="mx-auto w-full max-w-[1440px] flex-1 border-x border-line">
        {children}
      </main>
      <Footer />
    </div>
  );
}
