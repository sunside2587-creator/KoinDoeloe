import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { ActionButton, PillButton } from "@/components/ui/Buttons";
import { HashHeading } from "@/components/ui/HashHeading";
import { MonoImage } from "@/components/ui/MonoImage";
import { SlashMark } from "@/components/ui/SlashMark";
import { fetchCoins, fetchModelInfo } from "@/lib/api/endpoints";
import type { CoinSummary, ModelInfo } from "@/lib/schemas/api";
import { formatPercent } from "@/lib/utils/cn";

export function HomePage() {
  const [coins, setCoins] = useState<CoinSummary[]>([]);
  const [model, setModel] = useState<ModelInfo | null>(null);

  useEffect(() => {
    fetchCoins().then(setCoins).catch(() => { });
    fetchModelInfo().then(setModel).catch(() => { });
  }, []);

  const totalImages = model?.dataset.valid_images ?? 245;
  const accuracy = model?.test.accuracy;

  return (
    <div>
      {/* Hero Editorial ala design-web.jpg */}
      <section className="px-4 pt-10 pb-12 md:px-8 md:pt-14 md:pb-16">
        <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <SlashMark />
            <BracketLabel variant="signal">
              SISTEM KLASIFIKASI UANG KOIN JADUL INDONESIA
            </BracketLabel>
          </div>
          <div className="flex flex-wrap gap-3">
            <BracketLabel>KNN</BracketLabel>
            <BracketLabel>HSV + GLCM</BracketLabel>
            <BracketLabel>LBP + ORB + ROOTSIFT</BracketLabel>
          </div>
        </div>

        <div className="relative overflow-hidden border border-ink bg-ink p-6 text-paper md:p-10">
          <h1 className="font-display-wide max-w-full select-none text-[clamp(1.65rem,7.2vw,7.1rem)] font-black uppercase leading-[0.86] tracking-tighter text-signal">
            KoinDoeloe
          </h1>

          <div className="mt-8 grid grid-cols-1 items-end gap-8 lg:grid-cols-12">
            <div className="min-w-0 lg:col-span-5">
              <div className="mb-4 flex items-center gap-3">
                <SlashMark invert />
                <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-paper/75">
                  KOLEKSI TERDUKUNG
                </span>
              </div>
              <div className="flex items-baseline gap-4">
                <span className="font-display-wide text-[clamp(4rem,9vw,6.5rem)] font-black leading-none text-signal">
                  {coins.length || 3}
                </span>
                <span className="font-mono text-xs uppercase tracking-[0.14em] text-paper/80">
                  JENIS KOIN JADUL INDONESIA (RP 50 &amp; RP 1000 BIMETAL)
                </span>
              </div>

              <div className="mt-6 flex flex-wrap gap-3">
                <ActionButton variant="white" to="/identifikasi">
                  IDENTIFIKASI KOIN
                </ActionButton>
                <PillButton variant="dark" to="/katalog">
                  LIHAT KATALOG
                </PillButton>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:col-span-7">
              {(coins.length > 0
                ? coins
                : [
                  { slug: "50-komodo", name: "50 Rupiah - Komodo", thumbnail_url: "/api/samples/50-komodo" },
                  { slug: "50-cendrawasih", name: "50 Rupiah - Cendrawasih", thumbnail_url: "/api/samples/50-cendrawasih" },
                  { slug: "1000-kelapa-sawit", name: "1000 Rupiah - Kelapa Sawit", thumbnail_url: "/api/samples/1000-kelapa-sawit" },
                ]
              ).map((c) => (
                <Link
                  key={c.slug}
                  to={`/katalog/${c.slug}`}
                  className="group block border border-paper/20 bg-paper/5 p-2 transition-colors hover:border-signal"
                >
                  <MonoImage
                    src={c.thumbnail_url}
                    alt={c.name}
                    width={220}
                    height={220}
                    allowToggle={false}
                    className="aspect-square w-full border border-paper/15"
                  />
                  <span className="mt-2 block truncate font-mono text-[10px] uppercase tracking-[0.1em] text-paper/85 group-hover:text-signal">
                    {c.name}
                  </span>
                </Link>
              ))}
            </div>
          </div>

          <div className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-paper/20 pt-5">
            <p className="font-display text-lg font-black uppercase tracking-tight md:text-2xl">
              <span className="text-signal">KOIN</span> ADALAH SEJARAH YANG BISA DIPELAJARI
            </p>
            <Link
              to="/metodologi"
              className="font-mono text-[11px] uppercase tracking-[0.14em] text-paper/80 hover:text-signal"
            >
              [PELAJARI PIPELINE KNN]
            </Link>
          </div>
        </div>
      </section>

      {/* Bar Fitur & CTA Cepat */}
      <section className="flex flex-wrap items-center justify-between gap-4 border-t border-line px-4 py-4 md:px-8">
        <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] uppercase tracking-[0.14em] text-muted">
          <span>[WARNA HSV]</span>
          <span>[GLCM + CINCIN RADIAL BIMETAL]</span>
          <span>[UNIFORM LBP]</span>
          <span>[ORB + ROOTSIFT]</span>
        </div>
        <PillButton to="/identifikasi">MULAI UJI FOTO</PillButton>
      </section>

      {/* Manifesto Bertingkat */}
      <section className="overflow-hidden border-t border-line px-4 py-14 md:px-8 md:py-20">
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
          <div className="min-w-0 lg:col-span-4">
            <BracketLabel variant="signal">TENTANG SISTEM</BracketLabel>
            <p className="mt-4 max-w-sm text-sm leading-relaxed text-muted">
              Unggah atau potret sekeping uang koin jadul Indonesia. Sistem memotong area
              koin, membaca karakteristik logam, lalu menyajikan 16 blok ensiklopedia
              numismatik secara instan.
            </p>
          </div>
          <div className="min-w-0 lg:col-span-8">
            <HashHeading
              size="lg"
              lines={[
                { text: "#KAMI_MEMBACA" },
                { text: "KOIN_JADUL", accent: true, indent: 1 },
                { text: "LEWAT WARNA, TEKSTUR", indent: 0 },
                { text: "& RELIEF LOGAM", indent: 2 },
              ]}
            />
          </div>
        </div>
      </section>

      {/* Statistik Dataset & Akurasi Raksasa */}
      <section className="overflow-hidden border-t border-line px-4 py-14 md:px-8 md:py-20">
        <div className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12">
          <div className="min-w-0 lg:col-span-7">
            <BracketLabel>SKALA DATASET & VALIDASI</BracketLabel>
            <div className="mt-3 font-display-wide text-[clamp(3.5rem,9vw,7.5rem)] font-black leading-[0.88] tracking-tighter text-signal">
              {totalImages}+
            </div>
            <p className="mt-3 max-w-md text-sm leading-relaxed text-ink">
              Citra koin asli dipelajari dalam {model?.dataset.unique_coins ?? 60} grup{" "}
              <code className="font-mono text-xs">coin_id</code> bebas kebocoran data
              {accuracy != null ? ` dengan akurasi uji ${formatPercent(accuracy)}` : ""}.
            </p>

            {model && (
              <div className="mt-6 space-y-3">
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                  {[
                    { label: "Akurasi", val: model.test.accuracy },
                    { label: "Presisi", val: model.test.macro_precision },
                    { label: "Recall", val: model.test.macro_recall },
                    { label: "Spesifisitas", val: model.test.macro_specificity },
                    { label: "F1-Score", val: model.test.macro_f1 },
                  ].map((m) => (
                    <div
                      key={m.label}
                      className="border border-line bg-paper p-3"
                    >
                      <span className="block font-mono text-[10px] uppercase tracking-[0.08em] text-muted">
                        {m.label}
                      </span>
                      <span className="mt-1 block font-display text-lg font-black text-ink">
                        {m.val != null ? formatPercent(m.val) : "-"}
                      </span>
                    </div>
                  ))}
                </div>
                <div>
                  <Link
                    to="/metodologi"
                    className="inline-flex min-h-[40px] items-center font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-signal-strong hover:underline"
                  >
                    [LIHAT MATRIKS EVALUASI &amp; CONFUSION MATRIX LENGKAP]
                  </Link>
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-4 lg:col-span-5">
            <MonoImage
              src="/api/samples/50-komodo"
              alt="Sampel koin 50 Rupiah Komodo warna kuning keemasan"
              width={280}
              height={280}
              className="aspect-square w-full border border-ink"
            />
            <MonoImage
              src="/api/samples/1000-kelapa-sawit"
              alt="Sampel koin 1000 Rupiah Kelapa Sawit dwi-logam"
              width={280}
              height={280}
              className="aspect-square w-full border border-ink"
            />
          </div>
        </div>
      </section>

      {/* Section Hitam 3 Kolom */}
      <section className="border-t border-paper/20 bg-ink px-4 py-16 text-paper md:px-8 md:py-20">
        <div className="mb-10 flex flex-wrap items-center justify-between gap-4 border-b border-paper/20 pb-6">
          <div>
            <SlashMark invert className="mb-3" />
            <BracketLabel variant="invert">ARSITEKTUR EKSTRAKSI FITUR</BracketLabel>
          </div>
          <div className="flex flex-wrap gap-3">
            <PillButton variant="dark" to="/metodologi">
              CARA KERJA MODEL
            </PillButton>
            <PillButton variant="dark" to="/katalog">
              ENSIKLOPEDIA KOIN
            </PillButton>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-8 md:grid-cols-3">
          <div className="border-t border-paper/25 pt-5">
            <SlashMark invert className="mb-3" />
            <h2 className="font-display text-2xl font-black uppercase">WARNA (HSV)</h2>
            <p className="mt-3 text-xs leading-relaxed text-paper/75">
              Membedakan koin kuningan aluminium-perunggu (50 Komodo), kupronikel perak
              (50 Cendrawasih), dan koin dwi-logam bimetal (1000 Kelapa Sawit) lewat
              sebaran Hue sirkular serta deviasi saturasi di dalam mask koin.
            </p>
          </div>
          <div className="border-t border-paper/25 pt-5">
            <SlashMark invert className="mb-3" />
            <h2 className="font-display text-2xl font-black uppercase">
              TEKSTUR &amp; CINCIN RADIAL
            </h2>
            <p className="mt-3 text-xs leading-relaxed text-paper/75">
              Menggabungkan matriks GLCM 4 sudut, histogram mikro-tekstur Uniform LBP, dan
              profil 3 cincin radial konsentris untuk membaca kontras inti tengah terhadap
              cincin luar koin.
            </p>
          </div>
          <div className="border-t border-paper/25 pt-5">
            <SlashMark invert className="mb-3" />
            <h2 className="font-display text-2xl font-black uppercase">
              RELIEF & KNN
            </h2>
            <p className="mt-3 text-xs leading-relaxed text-paper/75">
              Titik kunci ORB dan RootSIFT Bag-of-Visual-Words digabung dengan pembobotan
              Fisher sebelum voting tetangga terdekat KNN serta gerbang penolak gambar
              non-koin.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
