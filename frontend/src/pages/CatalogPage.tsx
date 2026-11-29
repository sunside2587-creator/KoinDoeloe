import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { PillButton } from "@/components/ui/Buttons";
import { HashHeading } from "@/components/ui/HashHeading";
import { MonoImage } from "@/components/ui/MonoImage";
import { SlashMark } from "@/components/ui/SlashMark";
import { fetchCoins } from "@/lib/api/endpoints";
import type { CoinSummary } from "@/lib/schemas/api";

export function CatalogPage() {
  const [coins, setCoins] = useState<CoinSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [denomFilter, setDenomFilter] = useState<"all" | 50 | 1000>("all");

  useEffect(() => {
    fetchCoins()
      .then((data) => {
        setCoins(data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Gagal memuat katalog koin.");
        setLoading(false);
      });
  }, []);

  const filtered = coins.filter((c) =>
    denomFilter === "all" ? true : c.denomination === denomFilter
  );

  return (
    <div className="px-4 py-12 md:px-8 md:py-16">
      <div className="flex flex-col justify-between gap-6 border-b border-line pb-10 md:flex-row md:items-end">
        <div>
          <div className="mb-3 flex items-center gap-3">
            <SlashMark />
            <BracketLabel variant="signal">ENSIKLOPEDIA NUMISMATIK</BracketLabel>
          </div>
          <HashHeading
            as="h1"
            lines={[
              { text: "#KATALOG" },
              { text: "KOIN_JADUL", accent: true, indent: 1 },
            ]}
          />
        </div>

        <div className="flex flex-wrap gap-2" role="group" aria-label="Filter nominal koin">
          <PillButton
            onClick={() => setDenomFilter("all")}
            className={denomFilter === "all" ? "bg-ink text-paper" : ""}
          >
            SEMUA ({coins.length})
          </PillButton>
          <PillButton
            onClick={() => setDenomFilter(50)}
            className={denomFilter === 50 ? "bg-ink text-paper" : ""}
          >
            RP 50
          </PillButton>
          <PillButton
            onClick={() => setDenomFilter(1000)}
            className={denomFilter === 1000 ? "bg-ink text-paper" : ""}
          >
            RP 1000
          </PillButton>
        </div>
      </div>

      {loading && (
        <div className="py-16 text-center font-mono text-xs uppercase tracking-[0.14em] text-muted">
          MEMUAT KATALOG KOIN...
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="my-10 border border-signal-strong bg-signal-strong/10 p-6 font-mono text-xs text-signal-strong"
        >
          {error}
        </div>
      )}

      {!loading && !error && (
        <div className="mt-10 grid grid-cols-1 gap-8 lg:grid-cols-2">
          {filtered.map((coin) => (
            <article
              key={coin.slug}
              className="grid grid-cols-1 gap-6 overflow-hidden border border-line bg-paper p-6 sm:grid-cols-12"
            >
              <div className="min-w-0 sm:col-span-5">
                <MonoImage
                  src={coin.thumbnail_url}
                  alt={coin.name}
                  width={360}
                  height={360}
                  className="aspect-square w-full border border-line"
                />
              </div>

              <div className="flex min-w-0 flex-col justify-between sm:col-span-7">
                <div>
                  <div className="flex items-center justify-between">
                    <BracketLabel variant="signal">
                      RP {coin.denomination}
                    </BracketLabel>
                    <span className="font-mono text-[11px] uppercase tracking-[0.12em] text-muted">
                      EMISI {coin.emission_year}
                    </span>
                  </div>
                  <h2 className="mt-3 font-display text-2xl font-black uppercase tracking-tight text-ink">
                    {coin.name}
                  </h2>
                  <dl className="mt-4 space-y-2 border-t border-line pt-3 text-xs">
                    <div className="flex justify-between">
                      <dt className="font-mono uppercase text-muted">Material</dt>
                      <dd className="font-medium text-ink">{coin.material}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="font-mono uppercase text-muted">Warna</dt>
                      <dd className="font-medium text-ink">{coin.color}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="font-mono uppercase text-muted">Asal</dt>
                      <dd className="text-right font-medium text-ink">
                        {coin.origin_region}
                      </dd>
                    </div>
                  </dl>
                </div>

                <div className="mt-6 flex flex-wrap gap-3 border-t border-line pt-4">
                  <PillButton to={`/katalog/${coin.slug}`}>
                    BACA INFO LENGKAP
                  </PillButton>
                  <Link
                    to={`/identifikasi?sample=${coin.slug}`}
                    className="inline-flex min-h-[44px] items-center px-3 font-mono text-[11px] font-bold uppercase tracking-[0.14em] text-signal-strong hover:underline"
                  >
                    UJI FOTO INI
                  </Link>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
