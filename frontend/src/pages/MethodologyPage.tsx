import { useEffect, useState } from "react";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { PillButton } from "@/components/ui/Buttons";
import { HashHeading } from "@/components/ui/HashHeading";
import { SlashMark } from "@/components/ui/SlashMark";
import { fetchModelInfo } from "@/lib/api/endpoints";
import type { ModelInfo } from "@/lib/schemas/api";
import { formatPercent } from "@/lib/utils/cn";

function F1CurveChart({
  data,
}: {
  data: { k: number; train_f1: number; val_f1: number }[];
}) {
  if (data.length === 0) return null;
  const w = 620;
  const h = 230;
  const padX = 48;
  const padY = 24;
  const innerW = w - padX * 2;
  const innerH = h - padY * 2;
  const minY = 0.5;
  const maxY = 1.02;

  const toX = (idx: number) =>
    padX + (idx / Math.max(1, data.length - 1)) * innerW;
  const toY = (val: number) =>
    padY + ((maxY - Math.max(minY, Math.min(maxY, val))) / (maxY - minY)) * innerH;

  const trainPoints = data
    .map((d, i) => `${toX(i).toFixed(1)},${toY(d.train_f1).toFixed(1)}`)
    .join(" ");
  const valPoints = data
    .map((d, i) => `${toX(i).toFixed(1)},${toY(d.val_f1).toFixed(1)}`)
    .join(" ");

  return (
    <div className="border border-line bg-paper p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <BracketLabel>KURVA BIAS-VARIANCE: MACRO-F1 VS K</BracketLabel>
        <div className="flex items-center gap-4 font-mono text-[11px]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2 w-4 bg-ink" /> Train F1
          </span>
          <span className="inline-flex items-center gap-1.5 text-signal-strong">
            <span className="inline-block h-2 w-4 bg-signal" /> Group-CV F1
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label="Grafik kurva Macro-F1 train dan validasi terhadap nilai k KNN"
        className="w-full"
      >
        {[0.6, 0.7, 0.8, 0.9, 1.0].map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line
                x1={padX}
                y1={y}
                x2={w - padX}
                y2={y}
                stroke="rgba(10,10,10,0.15)"
                strokeDasharray="4 4"
              />
              <text
                x={padX - 8}
                y={y + 4}
                textAnchor="end"
                fontSize="10"
                fontFamily="monospace"
                fill="#5A5A5A"
              >
                {tick.toFixed(1)}
              </text>
            </g>
          );
        })}

        <polyline
          fill="none"
          stroke="#0A0A0A"
          strokeWidth="2.5"
          points={trainPoints}
        />
        <polyline
          fill="none"
          stroke="#EF3B24"
          strokeWidth="2.5"
          points={valPoints}
        />

        {data.map((d, i) => (
          <g key={d.k}>
            <circle cx={toX(i)} cy={toY(d.train_f1)} r="3.5" fill="#0A0A0A" />
            <circle cx={toX(i)} cy={toY(d.val_f1)} r="4" fill="#EF3B24" />
            <text
              x={toX(i)}
              y={h - 4}
              textAnchor="middle"
              fontSize="10"
              fontFamily="monospace"
              fill="#0A0A0A"
            >
              k={d.k}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export function MethodologyPage() {
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchModelInfo()
      .then((data) => {
        setModel(data);
        setLoading(false);
      })
      .catch((err) => {
        setError(
          err instanceof Error ? err.message : "Gagal memuat metrik model."
        );
        setLoading(false);
      });
  }, []);

  return (
    <div>
      {/* Header */}
      <section className="px-4 py-12 md:px-8 md:py-16">
        <div className="mb-3 flex items-center gap-3">
          <SlashMark />
          <BracketLabel variant="signal">ARSITEKTUR & EVALUASI MODEL</BracketLabel>
        </div>
        <HashHeading
          as="h1"
          size="lg"
          lines={[
            { text: "#METODOLOGI" },
            { text: "KNN_DAN_ORB", accent: true, indent: 1 },
            { text: "ADAPTASI_SERENDIBCOINS" },
          ]}
        />
        <p className="mt-5 max-w-2xl text-sm leading-relaxed text-muted">
          Sistem klasifikasi memadukan Hybrid SVM-RBF dan K-Nearest Neighbors (KNN)
          dengan fitur warna HSV (6D), tekstur GLCM (4D), geometri tepi (3D),
          3 cincin radial konsentris (9D), Uniform LBP (10D), serta descriptor ORB
          dan RootSIFT Bag-of-Visual-Words dengan pembobotan diskriminan Fisher.
        </p>
      </section>

      {/* Pipeline 4 Tahap */}
      <section className="border-t border-paper/20 bg-ink px-4 py-16 text-paper md:px-8">
        <BracketLabel variant="invert">ALUR PIPELINE SISTEM</BracketLabel>
        <div className="mt-8 grid grid-cols-1 gap-8 md:grid-cols-4">
          <div className="border-t border-paper/25 pt-5">
            <span className="font-display text-3xl font-black text-signal">01</span>
            <h2 className="mt-2 font-display text-lg font-black uppercase">
              SEGMENTASI CIE LAB &amp; CLAHE
            </h2>
            <p className="mt-2 text-xs leading-relaxed text-paper/75">
              Segmentasi CIE Lab + ekspansi cincin dwi-logam memisahkan koin bulat bebas
              vignette dan mendukung crop dekat, diikuti CLAHE pada channel V untuk meratakan kilau.
            </p>
          </div>
          <div className="border-t border-paper/25 pt-5">
            <span className="font-display text-3xl font-black text-signal">02</span>
            <h2 className="mt-2 font-display text-lg font-black uppercase">
              MULTI-BLOK + BOVW
            </h2>
            <p className="mt-2 text-xs leading-relaxed text-paper/75">
              Ekstraksi 32 fitur padat (HSV, GLCM, geometri tepi, 3 cincin radial
              konsentris, Uniform LBP) plus histogram ORB-BoVW (16D) dan RootSIFT-BoVW
              (32D) pada resolusi 256x256 px.
            </p>
          </div>
          <div className="border-t border-paper/25 pt-5">
            <span className="font-display text-3xl font-black text-signal">03</span>
            <h2 className="mt-2 font-display text-lg font-black uppercase">
              ANTI DATA LEAKAGE
            </h2>
            <p className="mt-2 text-xs leading-relaxed text-paper/75">
              Foto burst dikelompokkan dalam coin_id yang sama. Hold-out split dan
              5-fold StratifiedGroupKFold menjaga foto satu koin tidak terpecah.
            </p>
          </div>
          <div className="border-t border-paper/25 pt-5">
            <span className="font-display text-3xl font-black text-signal">04</span>
            <h2 className="mt-2 font-display text-lg font-black uppercase">
              FISHER SCALING & KNN
            </h2>
            <p className="mt-2 text-xs leading-relaxed text-paper/75">
              StandardScaler, bobot blok, dan rasio Fisher memfilter derau pencahayaan
              sebelum voting KNN dan gerbang OOD menolak foto non-koin secara otomatis.
            </p>
          </div>
        </div>
      </section>

      {/* Metrik Live dari Backend */}
      <section className="border-t border-line px-4 py-14 md:px-8">
        {loading && (
          <p className="font-mono text-xs uppercase tracking-[0.14em] text-muted">
            MEMUAT LAPORAN EVALUASI MODEL...
          </p>
        )}

        {error && (
          <div
            role="alert"
            className="border border-signal-strong bg-signal-strong/10 p-6 font-mono text-xs text-signal-strong"
          >
            {error}
          </div>
        )}

        {model && (
          <div className="space-y-14">
            {/* Ringkasan Angka */}
            <div>
              <BracketLabel variant="signal">HASIL EVALUASI TERKINI</BracketLabel>
              <div className="mt-6 grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
                <div className="min-w-0 overflow-hidden border border-line p-5">
                  <span className="font-mono text-[11px] uppercase text-muted">
                    AKURASI HOLD-OUT TEST
                  </span>
                  <div className="mt-2 font-display-wide text-[clamp(2rem,4vw,3rem)] font-black leading-tight text-signal">
                    {formatPercent(model.test.accuracy ?? 0)}
                  </div>
                  <span className="font-mono text-[10px] text-muted">
                    n = {model.test.test_size ?? "-"} citra uji
                  </span>
                </div>
                <div className="min-w-0 overflow-hidden border border-line p-5">
                  <span className="font-mono text-[11px] uppercase text-muted">
                    MACRO-F1 HOLD-OUT
                  </span>
                  <div className="mt-2 font-display-wide text-[clamp(2rem,4vw,3rem)] font-black leading-tight text-ink">
                    {formatPercent(model.test.macro_f1 ?? 0)}
                  </div>
                  <span className="font-mono text-[10px] text-muted">
                    Target PRD &gt;= 85%
                  </span>
                </div>
                <div className="min-w-0 overflow-hidden border border-line p-5">
                  <span className="font-mono text-[11px] uppercase text-muted">
                    GROUP-CV MACRO-F1
                  </span>
                  <div className="mt-2 font-display-wide text-[clamp(2rem,4vw,3rem)] font-black leading-tight text-ink">
                    {formatPercent(model.cv_macro_f1 ?? 0)}
                  </div>
                  <span className="font-mono text-[10px] text-muted">
                    5-Fold StratifiedGroupKFold
                  </span>
                </div>
                <div className="min-w-0 overflow-hidden border border-line p-5">
                  <span className="font-mono text-[11px] uppercase text-muted">
                    PARAMETER KNN TERBAIK
                  </span>
                  <div className="mt-2 font-display text-2xl font-black uppercase text-ink">
                    k = {String(model.best_params.n_neighbors ?? "-")}
                  </div>
                  <span className="font-mono text-[11px] uppercase text-signal-strong">
                    {String(model.best_params.metric ?? "-")} /{" "}
                    {String(model.best_params.weights ?? "-")}
                  </span>
                </div>
              </div>
            </div>

            {/* Per-Class & Confusion Matrix */}
            <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
              <div className="border border-line p-6 lg:col-span-6">
                <BracketLabel>METRIK PER KELAS (HOLD-OUT TEST)</BracketLabel>
                <div className="mt-5 overflow-x-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-line font-mono text-[11px] uppercase text-muted">
                        <th className="py-2 pr-3">Kelas</th>
                        <th className="py-2 px-2">Prec</th>
                        <th className="py-2 px-2">Rec</th>
                        <th className="py-2 px-2">F1</th>
                        <th className="py-2 pl-2 text-right">Support</th>
                      </tr>
                    </thead>
                    <tbody>
                      {model.test.per_class.map((row) => (
                        <tr key={row.label} className="border-b border-line">
                          <td className="py-3 pr-3 font-medium">{row.name}</td>
                          <td className="py-3 px-2 font-mono">{row.precision.toFixed(2)}</td>
                          <td className="py-3 px-2 font-mono">{row.recall.toFixed(2)}</td>
                          <td className="py-3 px-2 font-mono font-bold text-signal-strong">
                            {row.f1.toFixed(2)}
                          </td>
                          <td className="py-3 pl-2 text-right font-mono">{row.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="border border-line p-6 lg:col-span-6">
                <BracketLabel>CONFUSION MATRIX (BARIS=AKTUAL, KOLOM=PREDIKSI)</BracketLabel>
                <div className="mt-5 overflow-x-auto">
                  <table className="w-full border-collapse text-center font-mono text-xs">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-[10px] text-muted">
                          Aktual \ Pred
                        </th>
                        {model.test.confusion_matrix.labels.map((lbl) => (
                          <th key={lbl} className="p-2 text-[10px] uppercase text-muted">
                            {lbl.replace(" Rupiah", "")}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {model.test.confusion_matrix.matrix.map((row, rIdx) => (
                        <tr key={rIdx} className="border-t border-line">
                          <th className="p-2 text-left text-[10px] uppercase text-ink">
                            {model.test.confusion_matrix.labels[rIdx]?.replace(
                              " Rupiah",
                              ""
                            )}
                          </th>
                          {row.map((val, cIdx) => {
                            const isDiag = rIdx === cIdx;
                            return (
                              <td
                                key={cIdx}
                                className={
                                  isDiag
                                    ? "bg-ink p-3 font-bold text-paper"
                                    : val > 0
                                      ? "bg-signal p-3 font-bold text-white"
                                      : "p-3 text-muted"
                                }
                              >
                                {val}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {/* Kurva Bias-Variance F1 vs k */}
            <F1CurveChart data={model.f1_vs_k} />

            {/* Benchmark Multi-Level (Replikasi Struktur Jurnal SerendibCoins) */}
            {model.benchmarks.length > 0 && (
              <div className="border border-line p-6">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                  <BracketLabel variant="signal">
                    BENCHMARK BERTINGKAT: KNN VS SVM VS RANDOM FOREST
                  </BracketLabel>
                  <span className="font-mono text-[11px] text-muted">
                    MENGADOPSI STRUKTUR EKSPERIMEN JURNAL SERENDIBCOINS
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-line bg-ink font-mono text-[11px] uppercase text-paper">
                        <th className="px-4 py-3">Level</th>
                        <th className="px-4 py-3">Set Fitur</th>
                        <th className="px-4 py-3">Klasifier</th>
                        <th className="px-4 py-3">Group-CV F1</th>
                        <th className="px-4 py-3">Test Akurasi</th>
                        <th className="px-4 py-3">Test Macro-F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {model.benchmarks.map((b, idx) => {
                        const isMain = b.level === "Level 3" && b.classifier === "KNN";
                        return (
                          <tr
                            key={idx}
                            className={
                              isMain
                                ? "border-b border-line bg-signal/10 font-bold"
                                : "border-b border-line"
                            }
                          >
                            <td className="px-4 py-3 font-mono">{b.level}</td>
                            <td className="px-4 py-3">{b.features}</td>
                            <td className="px-4 py-3 font-mono">
                              {b.classifier}
                              {isMain && " [MODEL AKTIF]"}
                            </td>
                            <td className="px-4 py-3 font-mono">
                              {(b.cv_macro_f1 * 100).toFixed(2)}%
                            </td>
                            <td className="px-4 py-3 font-mono">
                              {(b.test_accuracy * 100).toFixed(2)}%
                            </td>
                            <td className="px-4 py-3 font-mono">
                              {(b.test_macro_f1 * 100).toFixed(2)}%
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="flex flex-wrap gap-3">
              <PillButton to="/identifikasi">COBA DETEKSI KOIN</PillButton>
              <PillButton to="/katalog">LIHAT KATALOG KOIN</PillButton>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
