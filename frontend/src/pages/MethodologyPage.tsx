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
  const [evalMode, setEvalMode] = useState<"holdout" | "cv_oof">("holdout");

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

        {model && (() => {
          const activeEval =
            evalMode === "cv_oof" && model.cv_oof ? model.cv_oof : model.test;
          const cmMatrix = activeEval.confusion_matrix.matrix;
          const cmLabels = activeEval.confusion_matrix.labels;
          const colTotals =
            cmMatrix.length > 0
              ? cmMatrix[0].map((_, cIdx) =>
                  cmMatrix.reduce((acc, r) => acc + (r[cIdx] ?? 0), 0)
                )
              : [];
          const grandTotal = colTotals.reduce((a, b) => a + b, 0);

          const scoreCards = [
            {
              label: "AKURASI (ACCURACY)",
              value: activeEval.accuracy ?? 0,
              formula: "(TP + TN) / Total",
              highlight: true,
            },
            {
              label: "PRESISI (PRECISION)",
              value: activeEval.macro_precision ?? 0,
              formula: "TP / (TP + FP)",
              highlight: false,
            },
            {
              label: "RECALL (SENSITIVITAS)",
              value: activeEval.macro_recall ?? 0,
              formula: "TP / (TP + FN)",
              highlight: false,
            },
            {
              label: "SPESIFISITAS (TNR)",
              value: activeEval.macro_specificity ?? 0,
              formula: "TN / (TN + FP)",
              highlight: false,
            },
            {
              label: "F1-SCORE (MACRO)",
              value: activeEval.macro_f1 ?? 0,
              formula: "2 * (P * R) / (P + R)",
              highlight: true,
            },
          ];

          return (
            <div className="space-y-14">
              {/* Pemilih Mode Evaluasi & 5 Skor Utama */}
              <div>
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <BracketLabel variant="signal">
                    MATRIKS &amp; SKOR EVALUASI LENGKAP
                  </BracketLabel>

                  {model.cv_oof && (
                    <div
                      className="flex flex-wrap gap-2"
                      role="group"
                      aria-label="Pilih skema evaluasi"
                    >
                      <button
                        type="button"
                        onClick={() => setEvalMode("holdout")}
                        className={
                          evalMode === "holdout"
                            ? "min-h-[40px] border border-ink bg-ink px-3.5 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.1em] text-paper"
                            : "min-h-[40px] border border-line bg-paper px-3.5 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.1em] text-ink hover:border-ink"
                        }
                      >
                        HOLD-OUT TEST (N={model.test.test_size ?? "-"})
                      </button>
                      <button
                        type="button"
                        onClick={() => setEvalMode("cv_oof")}
                        className={
                          evalMode === "cv_oof"
                            ? "min-h-[40px] border border-ink bg-ink px-3.5 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.1em] text-paper"
                            : "min-h-[40px] border border-line bg-paper px-3.5 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.1em] text-ink hover:border-ink"
                        }
                      >
                        5-FOLD GROUP-CV OOF (N={model.cv_oof.test_size ?? "-"})
                      </button>
                    </div>
                  )}
                </div>

                {/* 5 Kartu Skor Evaluasi: Akurasi, Presisi, Recall, Spesifisitas, F1-Score */}
                <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
                  {scoreCards.map((card) => (
                    <div
                      key={card.label}
                      className="min-w-0 overflow-hidden border border-line bg-paper p-5"
                    >
                      <span className="block font-mono text-[11px] uppercase tracking-[0.08em] text-muted">
                        {card.label}
                      </span>
                      <div
                        className={
                          card.highlight
                            ? "mt-2 font-display-wide text-[clamp(1.85rem,3.2vw,2.75rem)] font-black leading-tight text-signal"
                            : "mt-2 font-display-wide text-[clamp(1.85rem,3.2vw,2.75rem)] font-black leading-tight text-ink"
                        }
                      >
                        {formatPercent(card.value)}
                      </div>
                      <span className="mt-1 block font-mono text-[10px] text-muted">
                        Rumus: {card.formula}
                      </span>
                    </div>
                  ))}
                </div>

                {/* Info Ringkas Parameter & Dataset */}
                <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border border-line bg-paper px-5 py-3 font-mono text-[11px] uppercase tracking-[0.1em] text-muted">
                  <span>
                    SKEMA:{" "}
                    <strong className="text-ink">
                      {evalMode === "cv_oof"
                        ? `OUT-OF-FOLD 5-FOLD GROUP-CV (N=${activeEval.test_size ?? "-"})`
                        : `HOLD-OUT TEST BEBAS BOCORAN (N=${activeEval.test_size ?? "-"})`}
                    </strong>
                  </span>
                  <span>
                    PARAMETER KNN:{" "}
                    <strong className="text-ink">
                      K={String(model.best_params.n_neighbors ?? "-")} /{" "}
                      {String(model.best_params.metric ?? "-")} /{" "}
                      {String(model.best_params.weights ?? "-")}
                    </strong>
                  </span>
                  <span>
                    DIMENSI FITUR:{" "}
                    <strong className="text-signal-strong">
                      {model.total_feature_dims}D HYBRID SVM + KNN
                    </strong>
                  </span>
                </div>
              </div>

              {/* Tabel Matriks Evaluasi Lengkap Per Kelas + Rata-rata */}
              <div className="border border-line bg-paper p-6">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                  <BracketLabel variant="signal">
                    TABEL MATRIKS EVALUASI PER KELAS (ONE-VS-REST)
                  </BracketLabel>
                  <span className="font-mono text-[11px] text-muted">
                    TP, TN, FP, FN, AKURASI, PRESISI, RECALL, SPESIFISITAS, DAN F1-SCORE
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-line bg-ink font-mono text-[11px] uppercase text-paper">
                        <th scope="col" className="px-3 py-3">Kelas Koin</th>
                        <th scope="col" className="px-2.5 py-3 text-right">TP</th>
                        <th scope="col" className="px-2.5 py-3 text-right">TN</th>
                        <th scope="col" className="px-2.5 py-3 text-right">FP</th>
                        <th scope="col" className="px-2.5 py-3 text-right">FN</th>
                        <th scope="col" className="px-3 py-3 text-right">Akurasi</th>
                        <th scope="col" className="px-3 py-3 text-right">Presisi</th>
                        <th scope="col" className="px-3 py-3 text-right">Recall</th>
                        <th scope="col" className="px-3 py-3 text-right">Spesifisitas</th>
                        <th scope="col" className="px-3 py-3 text-right">F1-Score</th>
                        <th scope="col" className="px-3 py-3 text-right">Support</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeEval.per_class.map((row) => (
                        <tr key={row.label} className="border-b border-line">
                          <th scope="row" className="px-3 py-3 font-medium text-ink">
                            {row.name}
                          </th>
                          <td className="px-2.5 py-3 text-right font-mono font-bold text-ink">
                            {row.tp ?? "-"}
                          </td>
                          <td className="px-2.5 py-3 text-right font-mono text-muted">
                            {row.tn ?? "-"}
                          </td>
                          <td className="px-2.5 py-3 text-right font-mono text-muted">
                            {row.fp ?? "-"}
                          </td>
                          <td className="px-2.5 py-3 text-right font-mono text-muted">
                            {row.fn ?? "-"}
                          </td>
                          <td className="px-3 py-3 text-right font-mono">
                            {row.accuracy != null ? `${(row.accuracy * 100).toFixed(2)}%` : "-"}
                          </td>
                          <td className="px-3 py-3 text-right font-mono">
                            {(row.precision * 100).toFixed(2)}%
                          </td>
                          <td className="px-3 py-3 text-right font-mono">
                            {(row.recall * 100).toFixed(2)}%
                          </td>
                          <td className="px-3 py-3 text-right font-mono">
                            {row.specificity != null ? `${(row.specificity * 100).toFixed(2)}%` : "-"}
                          </td>
                          <td className="px-3 py-3 text-right font-mono font-bold text-signal-strong">
                            {(row.f1 * 100).toFixed(2)}%
                          </td>
                          <td className="px-3 py-3 text-right font-mono">{row.support}</td>
                        </tr>
                      ))}
                    </tbody>
                    <tfoot>
                      <tr className="border-t-2 border-ink bg-signal/10 font-bold">
                        <th scope="row" className="px-3 py-3 font-mono text-[11px] uppercase text-ink">
                          Rata-rata Makro (Macro Avg)
                        </th>
                        <td className="px-2.5 py-3 text-right font-mono">-</td>
                        <td className="px-2.5 py-3 text-right font-mono">-</td>
                        <td className="px-2.5 py-3 text-right font-mono">-</td>
                        <td className="px-2.5 py-3 text-right font-mono">-</td>
                        <td className="px-3 py-3 text-right font-mono">
                          {formatPercent(activeEval.accuracy ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono">
                          {formatPercent(activeEval.macro_precision ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono">
                          {formatPercent(activeEval.macro_recall ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono">
                          {formatPercent(activeEval.macro_specificity ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono text-signal-strong">
                          {formatPercent(activeEval.macro_f1 ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono">
                          {activeEval.test_size ?? grandTotal}
                        </td>
                      </tr>
                      <tr className="border-t border-line font-medium">
                        <th scope="row" className="px-3 py-3 font-mono text-[11px] uppercase text-muted">
                          Rata-rata Tertimbang (Weighted Avg)
                        </th>
                        <td className="px-2.5 py-3 text-right font-mono text-muted">-</td>
                        <td className="px-2.5 py-3 text-right font-mono text-muted">-</td>
                        <td className="px-2.5 py-3 text-right font-mono text-muted">-</td>
                        <td className="px-2.5 py-3 text-right font-mono text-muted">-</td>
                        <td className="px-3 py-3 text-right font-mono">
                          {formatPercent(activeEval.accuracy ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono">
                          {formatPercent(activeEval.weighted_precision ?? activeEval.macro_precision ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono">
                          {formatPercent(activeEval.weighted_recall ?? activeEval.macro_recall ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono">
                          {formatPercent(activeEval.weighted_specificity ?? activeEval.macro_specificity ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono font-bold">
                          {formatPercent(activeEval.weighted_f1 ?? activeEval.macro_f1 ?? 0)}
                        </td>
                        <td className="px-3 py-3 text-right font-mono">
                          {activeEval.test_size ?? grandTotal}
                        </td>
                      </tr>
                    </tfoot>
                  </table>
                </div>
              </div>

              {/* Confusion Matrix & Kurva Bias-Variance */}
              <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
                <div className="border border-line bg-paper p-6 lg:col-span-6">
                  <BracketLabel>
                    CONFUSION MATRIX (BARIS = AKTUAL, KOLOM = PREDIKSI)
                  </BracketLabel>
                  <div className="mt-5 overflow-x-auto">
                    <table className="w-full border-collapse text-center font-mono text-xs">
                      <thead>
                        <tr>
                          <th scope="col" className="p-2 text-left text-[10px] text-muted">
                            Aktual \ Prediksi
                          </th>
                          {cmLabels.map((lbl) => (
                            <th key={lbl} scope="col" className="p-2 text-[10px] uppercase text-muted">
                              {lbl.replace(" Rupiah", "")}
                            </th>
                          ))}
                          <th scope="col" className="p-2 text-[10px] uppercase text-muted">
                            Total Aktual
                          </th>
                        </tr>
                      </thead>
                      <tbody>
                        {cmMatrix.map((row, rIdx) => {
                          const rowSum = row.reduce((a, b) => a + b, 0);
                          return (
                            <tr key={rIdx} className="border-t border-line">
                              <th scope="row" className="p-2 text-left text-[10px] uppercase text-ink">
                                {cmLabels[rIdx]?.replace(" Rupiah", "")}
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
                              <td className="border-l border-line p-3 font-bold text-ink">
                                {rowSum}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                      {colTotals.length > 0 && (
                        <tfoot>
                          <tr className="border-t-2 border-ink bg-paper font-bold">
                            <th scope="row" className="p-2 text-left text-[10px] uppercase text-muted">
                              Total Prediksi
                            </th>
                            {colTotals.map((tot, idx) => (
                              <td key={idx} className="p-2.5 text-ink">
                                {tot}
                              </td>
                            ))}
                            <td className="border-l border-line p-2.5 text-signal-strong">
                              {grandTotal}
                            </td>
                          </tr>
                        </tfoot>
                      )}
                    </table>
                  </div>
                </div>

                <div className="lg:col-span-6">
                  <F1CurveChart data={model.f1_vs_k} />
                </div>
              </div>

              {/* Benchmark Multi-Level */}
              {model.benchmarks.length > 0 && (
                <div className="border border-line bg-paper p-6">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <BracketLabel variant="signal">
                      BENCHMARK BERTINGKAT: KNN VS SVM VS RANDOM FOREST VS HYBRID
                    </BracketLabel>
                    <span className="font-mono text-[11px] text-muted">
                      PERBANDINGAN SEMUA SKOR PADA SET UJI HOLD-OUT
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-line bg-ink font-mono text-[11px] uppercase text-paper">
                          <th scope="col" className="px-3 py-3">Level</th>
                          <th scope="col" className="px-3 py-3">Set Fitur</th>
                          <th scope="col" className="px-3 py-3">Klasifier</th>
                          <th scope="col" className="px-3 py-3 text-right">Group-CV F1</th>
                          <th scope="col" className="px-3 py-3 text-right">Akurasi</th>
                          <th scope="col" className="px-3 py-3 text-right">Presisi</th>
                          <th scope="col" className="px-3 py-3 text-right">Recall</th>
                          <th scope="col" className="px-3 py-3 text-right">Spesifisitas</th>
                          <th scope="col" className="px-3 py-3 text-right">F1-Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {model.benchmarks.map((b, idx) => {
                          const isMain =
                            b.level === "Level 3" &&
                            b.classifier === "Hybrid (SVM + KNN)";
                          return (
                            <tr
                              key={idx}
                              className={
                                isMain
                                  ? "border-b border-line bg-signal/10 font-bold"
                                  : "border-b border-line"
                              }
                            >
                              <td className="px-3 py-3 font-mono">{b.level}</td>
                              <td className="px-3 py-3">{b.features}</td>
                              <td className="px-3 py-3 font-mono">
                                {b.classifier}
                                {isMain && " [MODEL AKTIF]"}
                              </td>
                              <td className="px-3 py-3 text-right font-mono">
                                {(b.cv_macro_f1 * 100).toFixed(2)}%
                              </td>
                              <td className="px-3 py-3 text-right font-mono">
                                {(b.test_accuracy * 100).toFixed(2)}%
                              </td>
                              <td className="px-3 py-3 text-right font-mono">
                                {b.test_precision != null
                                  ? `${(b.test_precision * 100).toFixed(2)}%`
                                  : "-"}
                              </td>
                              <td className="px-3 py-3 text-right font-mono">
                                {b.test_recall != null
                                  ? `${(b.test_recall * 100).toFixed(2)}%`
                                  : "-"}
                              </td>
                              <td className="px-3 py-3 text-right font-mono">
                                {b.test_specificity != null
                                  ? `${(b.test_specificity * 100).toFixed(2)}%`
                                  : "-"}
                              </td>
                              <td className="px-3 py-3 text-right font-mono text-signal-strong">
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
          );
        })()}
      </section>
    </div>
  );
}
