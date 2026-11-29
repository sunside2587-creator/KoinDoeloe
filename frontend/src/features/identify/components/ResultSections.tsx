import { useState } from "react";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { ActionButton, PillButton } from "@/components/ui/Buttons";
import { MonoImage } from "@/components/ui/MonoImage";
import { SlashMark } from "@/components/ui/SlashMark";
import { CoinInfoSections } from "@/features/coins/CoinInfoSections";
import type { PredictResponse } from "@/lib/schemas/api";
import { formatPercent } from "@/lib/utils/cn";

const JUMP_LINKS = [
  { href: "#ringkasan", label: "RINGKASAN" },
  { href: "#identitas", label: "IDENTITAS" },
  { href: "#spesifikasi", label: "SPESIFIKASI" },
  { href: "#desain", label: "DESAIN" },
  { href: "#cerita", label: "CERITA" },
  { href: "#sejarah", label: "SEJARAH" },
  { href: "#status", label: "STATUS" },
  { href: "#nilai", label: "NILAI" },
  { href: "#perawatan", label: "PERAWATAN" },
  { href: "#analisis-knn", label: "MODEL KNN" },
] as const;

async function downloadResultPoster(
  result: PredictResponse,
  previewUrl: string
): Promise<void> {
  if (!result.prediction || !result.coin) return;
  const canvas = document.createElement("canvas");
  canvas.width = 1080;
  canvas.height = 1350;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Latar abu Swiss editorial
  ctx.fillStyle = "#E6E6E6";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Bingkai border
  ctx.strokeStyle = "rgba(10, 10, 10, 0.25)";
  ctx.lineWidth = 2;
  ctx.strokeRect(40, 40, 1000, 1270);

  ctx.fillStyle = "#0A0A0A";
  ctx.font = "bold 24px monospace";
  ctx.fillText("KOINDOELOE // HASIL KLASIFIKASI KOIN JADUL", 80, 100);

  // Angka nominal raksasa merah
  ctx.fillStyle = "#EF3B24";
  ctx.font = "900 280px sans-serif";
  ctx.fillText(String(result.coin.identity.denomination), 75, 390);

  // Gambar koin pengguna
  try {
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject();
      img.src = previewUrl;
    });
    const size = 340;
    const minSide = Math.min(img.width, img.height);
    const sx = (img.width - minSide) / 2;
    const sy = (img.height - minSide) / 2;
    ctx.drawImage(img, sx, sy, minSide, minSide, 640, 140, size, size);
    ctx.strokeStyle = "#0A0A0A";
    ctx.lineWidth = 3;
    ctx.strokeRect(640, 140, size, size);
  } catch {
    // Abaikan jika gambar gagal dimuat di kanvas
  }

  ctx.fillStyle = "#0A0A0A";
  ctx.font = "900 56px sans-serif";
  ctx.fillText(result.coin.identity.name.toUpperCase(), 80, 560);

  ctx.fillStyle = "#5A5A5A";
  ctx.font = "bold 24px monospace";
  ctx.fillText(
    `CONFIDENCE: ${formatPercent(result.prediction.confidence)}  |  EMISI: ${result.coin.identity.emission_year}`,
    80,
    615
  );

  // Kotak hitam ringkasan teknis & sejarah
  ctx.fillStyle = "#0A0A0A";
  ctx.fillRect(80, 670, 920, 560);

  ctx.fillStyle = "#EF3B24";
  ctx.font = "bold 22px monospace";
  ctx.fillText("SPESIFIKASI & STATUS", 120, 735);

  ctx.fillStyle = "#E6E6E6";
  ctx.font = "24px sans-serif";
  const lines = [
    `Material   : ${result.coin.specs.material}`,
    `Diameter   : ${result.coin.specs.diameter_mm ?? "-"} mm   |   Berat: ${result.coin.specs.weight_g ?? "-"} g`,
    `Asal Relief: ${result.coin.story.origin_region}`,
    `Status     : ${result.coin.legal_status.status === "ditarik" ? "Ditarik dari Peredaran" : "Berlaku"}`,
    `Model      : KNN (k=${result.model?.k ?? "-"}, ${result.model?.metric ?? "-"}, ${result.model?.weights ?? "-"})`,
    `Keypoints  : ${result.features?.orb.keypoints ?? 0} fitur ORB terdeteksi`,
  ];
  lines.forEach((line, i) => {
    ctx.fillText(line, 120, 795 + i * 52);
  });

  ctx.fillStyle = "#999999";
  ctx.font = "18px monospace";
  ctx.fillText(
    `Dicetak oleh KoinDoeloe pada ${new Date().toLocaleDateString("id-ID")}`,
    120,
    1180
  );

  const link = document.createElement("a");
  link.download = `koindoeloe-${result.coin.slug}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

export function IdentifyResultView({
  result,
  previewUrl,
  onReset,
}: {
  result: PredictResponse;
  previewUrl: string;
  onReset: () => void;
}) {
  const [shareMsg, setShareMsg] = useState("");

  if (!result.prediction || !result.coin) return null;

  const { prediction, coin, neighbors, features, artifacts, model, timing_ms } =
    result;
  const isMediumConfidence = prediction.confidence_level === "medium";
  const runnerUp = prediction.probabilities[1];

  const handleShare = async () => {
    const shareUrl = `${window.location.origin}/katalog/${coin.slug}`;
    if (navigator.share) {
      try {
        await navigator.share({
          title: coin.identity.name,
          text: `Hasil identifikasi KoinDoeloe: ${coin.identity.name} (${formatPercent(prediction.confidence)})`,
          url: shareUrl,
        });
        return;
      } catch {
        // Fallback ke salin tautan
      }
    }
    await navigator.clipboard.writeText(shareUrl);
    setShareMsg("TAUTAN DISALIN");
    window.setTimeout(() => setShareMsg(""), 2500);
  };

  return (
    <div id="hasil-identifikasi" className="animate-reveal">
      {/* Peringatan confidence sedang */}
      {isMediumConfidence && runnerUp && (
        <div
          role="status"
          className="border-t border-b border-signal-strong bg-ink px-4 py-4 text-paper md:px-8"
        >
          <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
            <p className="text-sm">
              <strong className="font-mono text-xs uppercase tracking-[0.12em] text-signal">
                [KEYAKINAN SEDANG]
              </strong>{" "}
              Model mendeteksi kemiripan mendekati dengan{" "}
              <strong>{runnerUp.name}</strong> ({formatPercent(runnerUp.probability)}).
              Periksa relief koin untuk memastikan.
            </p>
            <PillButton variant="dark" to={`/katalog/${runnerUp.slug}`}>
              BANDINGKAN {runnerUp.name.split(" ")[0]}
            </PillButton>
          </div>
        </div>
      )}

      {/* Blok 1: Hero Hasil */}
      <section
        id="ringkasan"
        className="border-t border-line px-4 pt-8 pb-12 md:px-8 md:pt-12 md:pb-16"
      >
        <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <SlashMark />
            <BracketLabel variant="signal">
              {isMediumConfidence
                ? "TERIDENTIFIKASI (KEYAKINAN SEDANG)"
                : "TERIDENTIFIKASI (KEYAKINAN TINGGI)"}
            </BracketLabel>
          </div>
          <span className="font-mono text-[11px] uppercase tracking-[0.12em] text-muted">
            WAKTU PROSES: {Math.round(timing_ms?.total ?? 0)} MS
          </span>
        </div>

        <div className="relative overflow-hidden border border-line bg-paper p-6 md:p-10">
          <div className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
            <div className="min-w-0 lg:col-span-7">
              <div className="font-display-wide select-none text-[clamp(4.25rem,12vw,10rem)] font-black leading-[0.84] tracking-tighter text-signal">
                {coin.identity.denomination}
              </div>
              <h1 className="mt-4 font-display text-[clamp(1.65rem,3.4vw,3rem)] font-black uppercase leading-[0.98] tracking-tight break-words text-ink">
                {coin.identity.name}
              </h1>
              <p className="mt-3 font-mono text-xs uppercase tracking-[0.14em] text-muted">
                {coin.identity.official_name} / {coin.story.origin_region}
              </p>
            </div>

            <div className="min-w-0 lg:col-span-5">
              <MonoImage
                src={previewUrl}
                alt={`Foto koin yang diidentifikasi sebagai ${coin.identity.name}`}
                width={500}
                height={500}
                priority
                className="aspect-square w-full border border-ink"
              />
            </div>
          </div>
        </div>
      </section>

      {/* Blok 2: Confidence & Probabilitas 3 Kelas */}
      <section className="overflow-hidden border-t border-line px-4 py-10 md:px-8 md:py-12">
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
          <div className="min-w-0 lg:col-span-4">
            <BracketLabel>TINGKAT KEYAKINAN KNN</BracketLabel>
            <div className="mt-3 font-display-wide text-[clamp(2.5rem,5vw,4.5rem)] font-black leading-none text-signal">
              {formatPercent(prediction.confidence)}
            </div>
            <p className="mt-2 font-mono text-[11px] uppercase tracking-[0.12em] text-muted">
              VOTING {String(model?.k ?? "-")} TETANGGA TERDEKAT ({String(model?.weights ?? "distance").toUpperCase()})
            </p>
          </div>

          <div className="min-w-0 space-y-4 lg:col-span-8">
            <BracketLabel>DISTRIBUSI PROBABILITAS SEMUA KELAS</BracketLabel>
            {prediction.probabilities.map((item) => (
              <div key={item.slug} className="space-y-1.5">
                <div className="flex items-center justify-between font-mono text-xs">
                  <span className="font-bold uppercase tracking-[0.08em] text-ink">
                    {item.name}
                  </span>
                  <span className="text-ink">{formatPercent(item.probability)}</span>
                </div>
                <div className="h-3 w-full border border-line bg-paper">
                  <div
                    className={
                      item.slug === prediction.slug
                        ? "h-full bg-signal transition-all duration-500"
                        : "h-full bg-ink/40 transition-all duration-500"
                    }
                    style={{ width: `${Math.max(2, item.probability * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Sticky Section Jump Nav */}
      <nav
        aria-label="Navigasi Bagian Informasi Koin"
        className="sticky top-16 z-30 border-y border-line bg-paper/95 px-4 py-3 backdrop-blur-xs md:px-8"
      >
        <div className="flex items-center gap-4 overflow-x-auto whitespace-nowrap">
          {JUMP_LINKS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="py-1 font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-ink/75 hover:text-signal-strong"
            >
              [{item.label}]
            </a>
          ))}
        </div>
      </nav>

      {/* Blok 3-13 & 15: Informasi Lengkap Koin (komponen bersama Katalog) */}
      <CoinInfoSections coin={coin} />

      {/* Blok 14: Section Hitam Analisis Teknis Model KNN & Tetangga Terdekat */}
      <section
        id="analisis-knn"
        className="scroll-mt-28 border-t border-paper/20 bg-ink px-4 py-14 text-paper md:px-8 md:py-20"
      >
        <div className="mb-10 flex flex-col justify-between gap-4 border-b border-paper/20 pb-8 md:flex-row md:items-end">
          <div>
            <SlashMark invert className="mb-3" />
            <BracketLabel variant="invert">
              BLOK 14 / TRANSPARANSI MODEL LAZY LEARNING (KNN)
            </BracketLabel>
            <h2 className="mt-3 font-display text-[clamp(2rem,4vw,3.5rem)] font-black uppercase leading-none">
              BAGAIMANA MODEL MEMBACA KOIN INI
            </h2>
          </div>
          <div className="font-mono text-xs uppercase tracking-[0.12em] text-paper/75">
            K={String(model?.k ?? "-")} / {String(model?.metric ?? "manhattan").toUpperCase()} /{" "}
            {String(model?.weights ?? "distance").toUpperCase()}
          </div>
        </div>

        {/* Artefak Segmentasi */}
        {artifacts && (artifacts.mask_png_base64 || artifacts.crop_jpg_base64) && (
          <div className="mb-12 grid grid-cols-1 gap-6 border-b border-paper/20 pb-10 sm:grid-cols-3">
            {artifacts.crop_jpg_base64 && (
              <div className="border border-paper/20 p-4">
                <BracketLabel variant="invert">1. CROP BOUNDING BOX (1:1)</BracketLabel>
                <img
                  src={`data:image/jpeg;base64,${artifacts.crop_jpg_base64}`}
                  alt="Hasil crop otomatis area koin"
                  width={128}
                  height={128}
                  className="mt-3 aspect-square w-full max-w-[180px] border border-paper/20 object-contain"
                />
              </div>
            )}
            {artifacts.mask_png_base64 && (
              <div className="border border-paper/20 p-4">
                <BracketLabel variant="invert">2. BINARY MASK (CIE LAB)</BracketLabel>
                <img
                  src={`data:image/png;base64,${artifacts.mask_png_base64}`}
                  alt="Mask biner area koin hasil segmentasi CIE Lab"
                  width={128}
                  height={128}
                  className="mt-3 aspect-square w-full max-w-[180px] border border-paper/20 object-contain"
                />
              </div>
            )}
            {artifacts.masked_jpg_base64 && (
              <div className="border border-paper/20 p-4">
                <BracketLabel variant="invert">3. AREA KOIN TERISOLASI</BracketLabel>
                <img
                  src={`data:image/jpeg;base64,${artifacts.masked_jpg_base64}`}
                  alt="Area koin terisolasi bebas latar belakang"
                  width={128}
                  height={128}
                  className="mt-3 aspect-square w-full max-w-[180px] border border-paper/20 object-contain"
                />
              </div>
            )}
          </div>
        )}

        {/* 3 Kolom Fitur: HSV / GLCM / ORB */}
        {features && (
          <div className="grid grid-cols-1 gap-8 border-b border-paper/20 pb-12 md:grid-cols-3">
            <div>
              <SlashMark invert className="mb-3" />
              <h3 className="font-display text-2xl font-black uppercase">WARNA (HSV)</h3>
              <dl className="mt-4 space-y-2 font-mono text-xs">
                {Object.entries(features.hsv).map(([k, v]) => (
                  <div key={k} className="flex justify-between border-b border-paper/15 py-1.5">
                    <dt className="text-paper/70">{k}</dt>
                    <dd className="font-bold text-paper">{v.toFixed(2)}</dd>
                  </div>
                ))}
              </dl>
            </div>

            <div>
              <SlashMark invert className="mb-3" />
              <h3 className="font-display text-2xl font-black uppercase">TEKSTUR (GLCM)</h3>
              <dl className="mt-4 space-y-2 font-mono text-xs">
                {Object.entries(features.glcm).map(([k, v]) => (
                  <div key={k} className="flex justify-between border-b border-paper/15 py-1.5">
                    <dt className="text-paper/70">{k}</dt>
                    <dd className="font-bold text-paper">{v.toFixed(4)}</dd>
                  </div>
                ))}
              </dl>
            </div>

            <div>
              <SlashMark invert className="mb-3" />
              <h3 className="font-display text-2xl font-black uppercase">RELIEF (ORB)</h3>
              <div className="mt-4 font-display-wide text-5xl font-black text-signal">
                {features.orb.keypoints}
              </div>
              <p className="mt-2 font-mono text-xs uppercase tracking-[0.12em] text-paper/75">
                TITIK KUNCI TERDETEKSI DI DALAM MASK
              </p>
              <p className="mt-3 text-sm leading-relaxed text-paper/70">
                Descriptor biner ORB dipetakan ke histogram Bag of Visual Words lalu
                digabungkan dengan fitur HSV dan GLCM untuk mencari koin latih paling mirip.
              </p>
            </div>
          </div>
        )}

        {/* Grid k Tetangga Terdekat */}
        {neighbors.length > 0 && (
          <div className="mt-12">
            <BracketLabel variant="invert">
              {neighbors.length} TETANGGA TERDEKAT DI RUANG FITUR KNN
            </BracketLabel>
            <div className="mt-5 grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-5 lg:grid-cols-7">
              {neighbors.slice(0, 7).map((nb) => (
                <div
                  key={`${nb.rank}-${nb.coin_id}`}
                  className="border border-paper/20 p-3"
                >
                  <div className="mb-2 flex items-center justify-between font-mono text-[10px] text-paper/70">
                    <span>#{nb.rank}</span>
                    <span>d={nb.distance.toFixed(2)}</span>
                  </div>
                  {nb.thumbnail_url ? (
                    <img
                      src={nb.thumbnail_url}
                      alt={`Tetangga #${nb.rank}: ${nb.name}`}
                      width={160}
                      height={160}
                      loading="lazy"
                      className="aspect-square w-full border border-paper/15 object-cover"
                    />
                  ) : (
                    <div className="flex aspect-square w-full items-center justify-center border border-paper/15 font-mono text-[10px] text-paper/60">
                      NO IMG
                    </div>
                  )}
                  <p className="mt-2 truncate font-mono text-[11px] font-bold text-paper">
                    {nb.name}
                  </p>
                  <p className="font-mono text-[10px] text-paper/60">{nb.coin_id}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Blok 16: Aksi Footer Hasil */}
      <section className="border-t border-line bg-paper px-4 py-10 md:px-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap gap-3">
            <ActionButton variant="ink" onClick={onReset}>
              IDENTIFIKASI KOIN LAGI
            </ActionButton>
            <PillButton onClick={() => downloadResultPoster(result, previewUrl)}>
              UNDUH KARTU HASIL (PNG)
            </PillButton>
            <PillButton to={`/katalog/${coin.slug}`}>LIHAT DI KATALOG</PillButton>
            <PillButton onClick={handleShare}>
              {shareMsg || "BAGIKAN TAUTAN"}
            </PillButton>
          </div>
          <span className="font-mono text-[11px] uppercase tracking-[0.12em] text-muted">
            ID REQUEST: {result.request_id.slice(0, 8)}
          </span>
        </div>
      </section>
    </div>
  );
}
