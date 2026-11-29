import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { ActionButton, PillButton } from "@/components/ui/Buttons";
import { MonoImage } from "@/components/ui/MonoImage";
import { SlashMark } from "@/components/ui/SlashMark";
import { CoinInfoSections } from "@/features/coins/CoinInfoSections";
import { fetchCoinDetail } from "@/lib/api/endpoints";
import type { CoinInfo } from "@/lib/schemas/api";

export function CoinDetailPage() {
  const { slug } = useParams<{ slug: string }>();
  const [coin, setCoin] = useState<CoinInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!slug) return;
    setLoading(true);
    setError("");
    fetchCoinDetail(slug)
      .then((data) => {
        setCoin(data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Koin tidak ditemukan.");
        setLoading(false);
      });
  }, [slug]);

  if (loading) {
    return (
      <div className="px-4 py-24 text-center font-mono text-xs uppercase tracking-[0.14em] text-muted">
        MEMUAT DETAIL KOIN...
      </div>
    );
  }

  if (error || !coin) {
    return (
      <div className="px-4 py-20 md:px-8">
        <BracketLabel variant="signal">404 / TIDAK DITEMUKAN</BracketLabel>
        <p className="mt-4 text-base text-ink">{error || "Koin tidak ditemukan."}</p>
        <div className="mt-6">
          <PillButton to="/katalog">KEMBALI KE KATALOG</PillButton>
        </div>
      </div>
    );
  }

  return (
    <div>
      <section className="px-4 py-12 md:px-8 md:py-16">
        <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <SlashMark />
            <BracketLabel variant="signal">
              ARSIP NUMISMATIK / {coin.identity.series}
            </BracketLabel>
          </div>
          <PillButton to="/katalog">SEMUA KOIN</PillButton>
        </div>

        <div className="grid grid-cols-1 items-center gap-8 overflow-hidden border border-line p-6 md:p-10 lg:grid-cols-12">
          <div className="min-w-0 lg:col-span-7">
            <div className="font-display-wide select-none text-[clamp(4.25rem,12vw,10rem)] font-black leading-[0.84] tracking-tighter text-signal">
              {coin.identity.denomination}
            </div>
            <h1 className="mt-4 font-display text-[clamp(1.65rem,3.4vw,3rem)] font-black uppercase leading-[0.98] tracking-tight break-words">
              {coin.identity.name}
            </h1>
            <p className="mt-3 font-mono text-xs uppercase tracking-[0.14em] text-muted">
              {coin.identity.official_name} / {coin.story.origin_region}
            </p>
            <div className="mt-6 flex flex-wrap gap-3">
              <ActionButton variant="ink" to={`/identifikasi?sample=${coin.slug}`}>
                UJI DETEKSI KOIN INI
              </ActionButton>
            </div>
          </div>

          <div className="lg:col-span-5">
            <MonoImage
              src={coin.design.obverse.image_url}
              alt={coin.identity.name}
              width={480}
              height={480}
              priority
              className="aspect-square w-full border border-ink"
            />
          </div>
        </div>
      </section>

      <CoinInfoSections coin={coin} />
    </div>
  );
}
