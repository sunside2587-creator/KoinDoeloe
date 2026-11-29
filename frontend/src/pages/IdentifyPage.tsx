import { useCallback, useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Camera, Upload, X } from "lucide-react";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { ActionButton, PillButton } from "@/components/ui/Buttons";
import { HashHeading } from "@/components/ui/HashHeading";
import { SlashMark } from "@/components/ui/SlashMark";
import { CONFIDENCE_THRESHOLDS } from "@/config/thresholds";
import { ImageCropper } from "@/features/identify/components/ImageCropper";
import { IdentifyResultView } from "@/features/identify/components/ResultSections";
import { fetchCoins, predictCoin } from "@/lib/api/endpoints";
import { ApiError } from "@/lib/api/client";
import {
  createThumbnailDataUrl,
  loadSourceForCrop,
  prepareImageForUpload,
  validateImageFile,
  type CropRect,
  type RotationDeg,
} from "@/lib/image/process";
import type { CoinSummary, PredictResponse } from "@/lib/schemas/api";
import { saveHistoryItem } from "@/lib/storage/history";
import { formatPercent } from "@/lib/utils/cn";

interface CropSource {
  sourceUrl: string;
  width: number;
  height: number;
  filename: string;
  lastCrop?: CropRect;
  lastRotation?: RotationDeg;
}

type IdentifyState =
  | { kind: "idle"; error?: string }
  | { kind: "cropping"; source: CropSource }
  | { kind: "preview"; blob: Blob; filename: string; previewUrl: string; dims: string }
  | { kind: "uploading"; blob: Blob; filename: string; previewUrl: string; dims: string }
  | { kind: "result"; previewUrl: string; response: PredictResponse }
  | { kind: "uncertain"; previewUrl: string; response: PredictResponse }
  | { kind: "not_a_coin"; previewUrl: string; message: string }
  | { kind: "error"; blob: Blob; filename: string; previewUrl: string; dims: string; message: string };

const PHOTO_TIPS = [
  "Letakkan koin di atas latar polos yang kontras (putih, abu, atau hitam matte).",
  "Pastikan bentuk bulat koin terlihat utuh dan jelas di dalam frame.",
  "Gunakan cahaya merata untuk meminimalkan pantulan tajam pada logam.",
  "Foto satu koin saja per gambar; foto selain uang koin akan ditolak otomatis.",
];

export function IdentifyPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [state, setState] = useState<IdentifyState>({ kind: "idle" });
  const [samples, setSamples] = useState<CoinSummary[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState("");

  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const cropSourceRef = useRef<CropSource | null>(null);

  useEffect(() => {
    fetchCoins()
      .then(setSamples)
      .catch(() => {});
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
      abortRef.current?.abort();
    };
  }, [stopCamera]);

  const submitBlob = useCallback(
    async (blob: Blob, filename: string, previewUrl: string, dims: string) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setState({ kind: "uploading", blob, filename, previewUrl, dims });

      try {
        const res = await predictCoin(blob, filename, controller.signal);
        if (
          res.status === "not_a_coin" ||
          res.status === "segmentation_failed"
        ) {
          setState({
            kind: "not_a_coin",
            previewUrl,
            message:
              res.message ||
              "Peringatan: Foto yang dimasukkan bukan uang koin jadul yang valid.",
          });
          return;
        }
        if (res.status === "error") {
          setState({
            kind: "error",
            blob,
            filename,
            previewUrl,
            dims,
            message: res.message || "Terjadi kesalahan saat memproses gambar.",
          });
          return;
        }
        const conf = res.prediction?.confidence ?? 0;
        if (
          res.status === "unrecognized" ||
          conf < CONFIDENCE_THRESHOLDS.MEDIUM ||
          !res.coin
        ) {
          setState({ kind: "uncertain", previewUrl, response: res });
          return;
        }

        // Simpan ke riwayat lokal
        const thumb = await createThumbnailDataUrl(previewUrl, 96);
        saveHistoryItem({
          id: res.request_id,
          timestamp: new Date().toISOString(),
          slug: res.coin.slug,
          name: res.coin.identity.name,
          confidence: conf,
          thumbnailDataUrl: thumb,
        });

        setState({ kind: "result", previewUrl, response: res });
        window.setTimeout(() => {
          document
            .getElementById("hasil-identifikasi")
            ?.scrollIntoView({ behavior: "smooth" });
        }, 80);
      } catch (err) {
        if (err instanceof ApiError && err.code === "ABORTED") {
          setState({ kind: "preview", blob, filename, previewUrl, dims });
          return;
        }
        const msg =
          err instanceof Error
            ? err.message
            : "Gagal terhubung ke server klasifikasi.";
        setState({ kind: "error", blob, filename, previewUrl, dims, message: msg });
      }
    },
    []
  );

  const handleFile = useCallback(async (file: File) => {
    const check = validateImageFile(file);
    if (!check.ok) {
      setState({ kind: "idle", error: check.error });
      return;
    }
    try {
      const loaded = await loadSourceForCrop(file);
      if (cropSourceRef.current?.sourceUrl) {
        URL.revokeObjectURL(cropSourceRef.current.sourceUrl);
      }
      const source: CropSource = {
        sourceUrl: loaded.sourceUrl,
        width: loaded.width,
        height: loaded.height,
        filename: file.name,
      };
      cropSourceRef.current = source;
      setState({ kind: "cropping", source });
    } catch (err) {
      setState({
        kind: "idle",
        error: err instanceof Error ? err.message : "Gambar tidak valid.",
      });
    }
  }, []);

  const handleRunSample = useCallback(
    async (slug: string) => {
      try {
        const res = await fetch(`/api/samples/${encodeURIComponent(slug)}`);
        if (!res.ok) throw new Error("Sampel gagal dimuat dari server.");
        const rawBlob = await res.blob();
        const prep = await prepareImageForUpload(rawBlob);
        await submitBlob(
          prep.blob,
          `sample-${slug}.jpg`,
          prep.previewUrl,
          `${prep.width}x${prep.height} px`
        );
      } catch (err) {
        setState({
          kind: "idle",
          error: err instanceof Error ? err.message : "Gagal memuat sampel.",
        });
      }
    },
    [submitBlob]
  );

  // Dukung tautan langsung /identifikasi?sample=50-komodo
  useEffect(() => {
    const sampleSlug = searchParams.get("sample");
    if (sampleSlug) {
      setSearchParams({}, { replace: true });
      handleRunSample(sampleSlug);
    }
  }, [searchParams, setSearchParams, handleRunSample]);

  const openCamera = async () => {
    setCameraError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      fileInputRef.current?.click();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
      });
      streamRef.current = stream;
      setCameraOpen(true);
      window.setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      }, 50);
    } catch {
      setCameraError(
        "Kamera tidak dapat diakses. Berikan izin kamera di browser atau gunakan unggah berkas."
      );
    }
  };

  const captureFromCamera = async () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 720;
    canvas.height = video.videoHeight || 720;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    stopCamera();

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.92)
    );
    if (!blob) return;
    const file = new File([blob], "kamera-koin.jpg", { type: "image/jpeg" });
    await handleFile(file);
  };

  const resetAll = () => {
    abortRef.current?.abort();
    if (cropSourceRef.current?.sourceUrl) {
      URL.revokeObjectURL(cropSourceRef.current.sourceUrl);
      cropSourceRef.current = null;
    }
    setState({ kind: "idle" });
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const reopenCropper = () => {
    if (cropSourceRef.current) {
      setState({ kind: "cropping", source: cropSourceRef.current });
    }
  };

  return (
    <div>
      {/* Bagian Input */}
      <section className="px-4 py-12 md:px-8 md:py-16">
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12">
          <div className="min-w-0 lg:col-span-5">
            <div className="mb-3 flex items-center gap-3">
              <SlashMark />
              <BracketLabel variant="signal">MODUL DETEKSI KOIN</BracketLabel>
            </div>
            <HashHeading
              as="h1"
              size="lg"
              lines={[
                { text: "#IDENTIFIKASI" },
                { text: "KOIN_JADUL", accent: true, indent: 1 },
                { text: "SECARA_OTOMATIS" },
              ]}
            />
            <p className="mt-5 max-w-md text-sm leading-relaxed text-muted">
              Unggah atau potret satu keping koin. Model Hybrid SVM + KNN akan
              mengekstrak fitur warna HSV, tekstur GLCM, cincin radial, Uniform LBP,
              serta relief ORB dan RootSIFT untuk menampilkan informasi numismatik
              secara langsung.
            </p>

            {/* Tips foto */}
            <div className="mt-8 border border-line p-5">
              <BracketLabel>PANDUAN FOTO OPTIMAL</BracketLabel>
              <ul className="mt-4 space-y-2.5 text-xs leading-relaxed text-ink/85">
                {PHOTO_TIPS.map((tip, idx) => (
                  <li key={idx} className="flex gap-3">
                    <span className="font-mono font-bold text-signal-strong">
                      0{idx + 1}
                    </span>
                    <span>{tip}</span>
                  </li>
                ))}
              </ul>
              <p className="mt-4 border-t border-line pt-3 font-mono text-[10px] uppercase tracking-[0.1em] text-muted">
                PRIVASI: Foto diproses di memori dan tidak disimpan ke server.
              </p>
            </div>
          </div>

          <div className="min-w-0 lg:col-span-7">
            <input
              ref={fileInputRef}
              id="coin-file-input"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFile(f);
                e.target.value = "";
              }}
            />

            {state.kind === "idle" && (
              <div className="space-y-6">
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    const f = e.dataTransfer.files?.[0];
                    if (f) handleFile(f);
                  }}
                  className={
                    dragOver
                      ? "flex min-h-[340px] flex-col items-center justify-center border-2 border-dashed border-signal-strong bg-ink/5 p-8 text-center"
                      : "flex min-h-[340px] flex-col items-center justify-center border-2 border-dashed border-ink/35 bg-paper p-8 text-center"
                  }
                >
                  <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-full border border-ink/30">
                    <Upload className="h-6 w-6 text-ink" aria-hidden="true" />
                  </div>
                  <p className="font-display text-xl font-black uppercase tracking-tight">
                    TARIK & LEPAS FOTO KOIN DI SINI
                  </p>
                  <p className="mt-1 font-mono text-[11px] uppercase tracking-[0.12em] text-muted">
                    JPG / PNG / WEBP - MAKSIMAL 10 MB - MIN 64X64 PX
                  </p>

                  <div className="mt-6 flex flex-wrap justify-center gap-3">
                    <ActionButton
                      variant="ink"
                      onClick={() => fileInputRef.current?.click()}
                    >
                      PILIH BERKAS FOTO
                    </ActionButton>
                    <PillButton onClick={openCamera}>
                      <Camera className="mr-2 h-4 w-4" aria-hidden="true" />
                      GUNAKAN KAMERA
                    </PillButton>
                  </div>

                  {state.error && (
                    <p
                      role="alert"
                      className="mt-5 border border-signal-strong bg-signal-strong/10 px-4 py-2 font-mono text-xs text-signal-strong"
                    >
                      {state.error}
                    </p>
                  )}
                  {cameraError && (
                    <p
                      role="alert"
                      className="mt-3 font-mono text-xs text-signal-strong"
                    >
                      {cameraError}
                    </p>
                  )}
                </div>

                {/* Coba dengan contoh asli dataset */}
                {samples.length > 0 && (
                  <div className="border border-line p-5">
                    <div className="mb-3 flex items-center justify-between">
                      <BracketLabel variant="signal">
                        COBA DENGAN CONTOH ASLI DATASET
                      </BracketLabel>
                      <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted">
                        KLIK UNTUK DETEKSI LANGSUNG
                      </span>
                    </div>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      {samples.map((s) => (
                        <button
                          key={s.slug}
                          type="button"
                          onClick={() => handleRunSample(s.slug)}
                          className="group border border-line p-2 text-left transition-colors hover:border-ink hover:bg-ink hover:text-paper"
                        >
                          <img
                            src={s.thumbnail_url}
                            alt={`Contoh ${s.name}`}
                            width={140}
                            height={140}
                            className="aspect-square w-full object-cover"
                          />
                          <p className="mt-2 truncate font-mono text-[10px] font-bold uppercase tracking-[0.08em]">
                            {s.name}
                          </p>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {state.kind === "cropping" && (
              <ImageCropper
                sourceUrl={state.source.sourceUrl}
                sourceWidth={state.source.width}
                sourceHeight={state.source.height}
                filename={state.source.filename}
                initialCrop={state.source.lastCrop}
                initialRotation={state.source.lastRotation}
                onCropAndIdentify={(blob, previewUrl, dims, crop, rotation) => {
                  if (cropSourceRef.current) {
                    cropSourceRef.current.lastCrop = crop;
                    cropSourceRef.current.lastRotation = rotation;
                  }
                  submitBlob(blob, state.source.filename, previewUrl, dims);
                }}
                onSavePreview={(blob, previewUrl, dims, crop, rotation) => {
                  if (cropSourceRef.current) {
                    cropSourceRef.current.lastCrop = crop;
                    cropSourceRef.current.lastRotation = rotation;
                  }
                  setState({
                    kind: "preview",
                    blob,
                    filename: state.source.filename,
                    previewUrl,
                    dims,
                  });
                }}
                onUseFull={(blob, previewUrl, dims, rotation) => {
                  if (cropSourceRef.current) {
                    cropSourceRef.current.lastCrop = undefined;
                    cropSourceRef.current.lastRotation = rotation;
                  }
                  submitBlob(blob, state.source.filename, previewUrl, dims);
                }}
                onCancel={resetAll}
              />
            )}

            {(state.kind === "preview" ||
              state.kind === "uploading" ||
              state.kind === "error") && (
              <div className="border border-line bg-paper p-6">
                <div className="mb-4 flex items-center justify-between">
                  <BracketLabel>PRATINJAU GAMBAR ({state.dims})</BracketLabel>
                  <span className="font-mono text-[11px] text-muted">
                    {state.filename}
                  </span>
                </div>

                <div className="relative mx-auto aspect-square max-w-[380px] overflow-hidden border border-ink bg-ink/5">
                  <img
                    src={state.previewUrl}
                    alt="Pratinjau foto koin yang akan diidentifikasi"
                    width={380}
                    height={380}
                    className="h-full w-full object-contain"
                  />
                  {/* Lingkaran panduan */}
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-6 rounded-full border border-dashed border-signal"
                  />
                </div>

                {state.kind === "uploading" ? (
                  <div
                    role="status"
                    aria-live="polite"
                    className="mt-6 border border-ink bg-ink p-5 text-paper"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-3">
                        <SlashMark animated invert />
                        <span className="font-mono text-xs font-bold uppercase tracking-[0.14em]">
                          MEMPROSES CITRA KOIN...
                        </span>
                      </div>
                      <PillButton
                        variant="dark"
                        onClick={() => abortRef.current?.abort()}
                      >
                        BATALKAN
                      </PillButton>
                    </div>
                    <p className="mt-3 font-mono text-[11px] uppercase tracking-[0.12em] text-paper/70">
                      SEGMENTASI CIE LAB -&gt; EKSTRAKSI MULTI-FITUR -&gt; KLASIFIKASI HYBRID SVM + KNN
                    </p>
                  </div>
                ) : (
                  <div className="mt-6 space-y-4">
                    {state.kind === "error" && (
                      <div
                        role="alert"
                        className="border border-signal-strong bg-signal-strong/10 p-4 font-mono text-xs text-signal-strong"
                      >
                        {state.message}
                      </div>
                    )}
                    <div className="flex flex-wrap gap-3">
                      <ActionButton
                        variant="signal"
                        onClick={() =>
                          submitBlob(
                            state.blob,
                            state.filename,
                            state.previewUrl,
                            state.dims
                          )
                        }
                      >
                        {state.kind === "error" ? "COBA LAGI" : "IDENTIFIKASI SEKARANG"}
                      </ActionButton>
                      {cropSourceRef.current && (
                        <PillButton onClick={reopenCropper}>
                          POTONG ULANG (CROP)
                        </PillButton>
                      )}
                      <PillButton onClick={resetAll}>GANTI FOTO</PillButton>
                    </div>
                  </div>
                )}
              </div>
            )}

            {state.kind === "not_a_coin" && (
              <div
                role="alert"
                className="overflow-hidden border-2 border-signal-strong bg-paper p-6 md:p-8"
              >
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-signal-strong/30 pb-3">
                  <BracketLabel variant="signal">
                    PERINGATAN VALIDASI OBJEK
                  </BracketLabel>
                  <span className="bg-signal-strong px-2.5 py-1 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-white">
                    BUKAN UANG KOIN
                  </span>
                </div>

                <div className="grid grid-cols-1 gap-6 sm:grid-cols-12">
                  <div className="min-w-0 sm:col-span-4">
                    <img
                      src={state.previewUrl}
                      alt="Foto yang ditolak karena bukan uang koin"
                      width={240}
                      height={240}
                      className="aspect-square w-full border border-signal-strong/40 object-cover"
                    />
                  </div>
                  <div className="min-w-0 sm:col-span-8">
                    <HashHeading
                      size="sm"
                      lines={[
                        { text: "#PERINGATAN" },
                        { text: "BUKAN_UANG_KOIN", accent: true, indent: 1 },
                      ]}
                    />
                    <p className="mt-4 text-sm font-medium leading-relaxed text-ink">
                      {state.message}
                    </p>
                    <ul className="mt-4 list-disc space-y-1 pl-5 text-xs text-muted">
                      <li>Pastikan foto yang diunggah benar-benar berupa uang koin logam.</li>
                      <li>Hindari foto benda lain, wajah, dokumen, atau pemandangan acak.</li>
                      <li>Gunakan latar belakang polos agar tepi lingkaran koin terlihat jelas.</li>
                    </ul>
                    <div className="mt-6 flex flex-wrap gap-3">
                      <ActionButton variant="signal" onClick={resetAll}>
                        UNGGAH FOTO UANG KOIN
                      </ActionButton>
                      {cropSourceRef.current && (
                        <PillButton onClick={reopenCropper}>
                          POTONG ULANG (CROP)
                        </PillButton>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {state.kind === "uncertain" && (
              <div
                role="status"
                className="overflow-hidden border border-ink bg-paper p-6 md:p-8"
              >
                <BracketLabel variant="signal">KEYAKINAN RENDAH / KOIN ASING</BracketLabel>
                <HashHeading
                  size="sm"
                  className="mt-3"
                  lines={[
                    { text: "#KOIN_TIDAK" },
                    { text: "DAPAT_DIPASTIKAN", accent: true, indent: 1 },
                  ]}
                />
                <p className="mt-4 text-sm leading-relaxed text-ink">
                  Model tidak cukup yakin untuk menentukan jenis koin secara pasti (
                  {formatPercent(state.response.prediction?.confidence ?? 0)}). Sistem
                  sengaja tidak menampilkan ensiklopedia agar Anda tidak mendapat
                  informasi yang keliru.
                </p>

                {state.response.prediction && (
                  <div className="mt-5 border-t border-line pt-4">
                    <BracketLabel>KANDIDAT TERDEKAT</BracketLabel>
                    <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                      {state.response.prediction.probabilities.slice(0, 2).map((p) => (
                        <div
                          key={p.slug}
                          className="flex items-center justify-between border border-line p-3"
                        >
                          <span className="font-mono text-xs font-bold">{p.name}</span>
                          <span className="font-mono text-xs text-signal-strong">
                            {formatPercent(p.probability)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="mt-6 flex flex-wrap gap-3">
                  <ActionButton variant="ink" onClick={resetAll}>
                    FOTO ULANG LEBIH JELAS
                  </ActionButton>
                  <PillButton to="/katalog">BANDINGKAN DI KATALOG</PillButton>
                </div>
              </div>
            )}

            {state.kind === "result" && (
              <div className="flex flex-col justify-between border border-ink bg-ink p-8 text-paper">
                <div>
                  <BracketLabel variant="invert">STATUS DETEKSI</BracketLabel>
                  <div className="mt-4 font-display text-3xl font-black uppercase">
                    {state.response.coin?.identity.name}
                  </div>
                  <p className="mt-2 font-mono text-xs uppercase tracking-[0.14em] text-signal">
                    KEYAKINAN: {formatPercent(state.response.prediction?.confidence ?? 0)}
                  </p>
                  <p className="mt-4 text-sm leading-relaxed text-paper/75">
                    Seluruh 16 blok informasi lengkap koin telah dimuat di bawah
                    halaman ini.
                  </p>
                </div>
                <div className="mt-8 flex flex-wrap gap-3">
                  <ActionButton variant="white" onClick={resetAll}>
                    IDENTIFIKASI KOIN LAIN
                  </ActionButton>
                  <PillButton
                    variant="dark"
                    onClick={() =>
                      document
                        .getElementById("hasil-identifikasi")
                        ?.scrollIntoView({ behavior: "smooth" })
                    }
                  >
                    LIHAT HASIL DI BAWAH
                  </PillButton>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Hasil Lengkap 16 Blok */}
      {state.kind === "result" && (
        <div aria-live="polite">
          <IdentifyResultView
            result={state.response}
            previewUrl={state.previewUrl}
            onReset={resetAll}
          />
        </div>
      )}

      {/* Modal Kamera */}
      {cameraOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Ambil Foto Koin dari Kamera"
          className="fixed inset-0 z-50 flex items-center justify-center bg-ink/90 p-4"
        >
          <div className="w-full max-w-lg border border-paper/30 bg-ink p-6 text-paper">
            <div className="mb-4 flex items-center justify-between">
              <BracketLabel variant="invert">POSISIKAN KOIN DI TENGAH LINGKARAN</BracketLabel>
              <button
                type="button"
                onClick={stopCamera}
                aria-label="Tutup kamera"
                className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center border border-paper/30"
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>
            <div className="relative aspect-square w-full overflow-hidden border border-paper/20 bg-black">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="h-full w-full object-cover"
              />
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-10 rounded-full border-2 border-dashed border-signal"
              />
            </div>
            <div className="mt-5 flex justify-end gap-3">
              <PillButton variant="dark" onClick={stopCamera}>
                BATAL
              </PillButton>
              <ActionButton variant="white" onClick={captureFromCamera}>
                POTRET KOIN
              </ActionButton>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
