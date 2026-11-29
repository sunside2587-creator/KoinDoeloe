import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RotateCw, Maximize2 } from "lucide-react";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { ActionButton, PillButton } from "@/components/ui/Buttons";
import {
  renderCroppedImage,
  type CropRect,
  type RotationDeg,
} from "@/lib/image/process";

type DragMode = "move" | "nw" | "ne" | "sw" | "se" | null;

interface DragSession {
  mode: DragMode;
  startClientX: number;
  startClientY: number;
  startCrop: CropRect;
  boxWidth: number;
  boxHeight: number;
}

interface ImageCropperProps {
  sourceUrl: string;
  sourceWidth: number;
  sourceHeight: number;
  filename: string;
  initialCrop?: CropRect;
  initialRotation?: RotationDeg;
  onCropAndIdentify: (
    blob: Blob,
    previewUrl: string,
    dims: string,
    crop: CropRect,
    rotation: RotationDeg
  ) => void;
  onSavePreview: (
    blob: Blob,
    previewUrl: string,
    dims: string,
    crop: CropRect,
    rotation: RotationDeg
  ) => void;
  onUseFull: (
    blob: Blob,
    previewUrl: string,
    dims: string,
    rotation: RotationDeg
  ) => void;
  onCancel: () => void;
}

function defaultSquareCrop(w: number, h: number): CropRect {
  const sidePx = Math.max(64, Math.round(Math.min(w, h) * 0.9));
  const cw = sidePx / w;
  const ch = sidePx / h;
  return {
    x: (1 - cw) / 2,
    y: (1 - ch) / 2,
    width: cw,
    height: ch,
  };
}

export function ImageCropper({
  sourceUrl,
  sourceWidth,
  sourceHeight,
  filename,
  initialCrop,
  initialRotation = 0,
  onCropAndIdentify,
  onSavePreview,
  onUseFull,
  onCancel,
}: ImageCropperProps) {
  const [rotation, setRotation] = useState<RotationDeg>(initialRotation);
  const effWidth =
    rotation === 90 || rotation === 270 ? sourceHeight : sourceWidth;
  const effHeight =
    rotation === 90 || rotation === 270 ? sourceWidth : sourceHeight;

  const [squareLock, setSquareLock] = useState(() => {
    if (!initialCrop) return true;
    const wPx = initialCrop.width * effWidth;
    const hPx = initialCrop.height * effHeight;
    return Math.abs(wPx - hPx) <= Math.max(4, 0.03 * Math.max(wPx, hPx));
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [rotatedPreviewUrl, setRotatedPreviewUrl] = useState<string>(sourceUrl);

  const [crop, setCrop] = useState<CropRect>(
    () => initialCrop ?? defaultSquareCrop(effWidth, effHeight)
  );

  const stageRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const dragRef = useRef<DragSession | null>(null);

  // Render preview berotasi di memori ketika sudut rotasi != 0
  useEffect(() => {
    if (rotation === 0) {
      setRotatedPreviewUrl(sourceUrl);
      return;
    }
    let cancelled = false;
    let createdUrl = "";
    const img = new Image();
    img.onload = () => {
      const swap = rotation === 90 || rotation === 270;
      const w = swap ? img.naturalHeight : img.naturalWidth;
      const h = swap ? img.naturalWidth : img.naturalHeight;
      const scale = Math.min(1, 1200 / Math.max(w, h));
      const cw = Math.max(1, Math.round(w * scale));
      const ch = Math.max(1, Math.round(h * scale));
      const canvas = document.createElement("canvas");
      canvas.width = cw;
      canvas.height = ch;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.translate(cw / 2, ch / 2);
      ctx.rotate((rotation * Math.PI) / 180);
      ctx.drawImage(
        img,
        -(img.naturalWidth * scale) / 2,
        -(img.naturalHeight * scale) / 2,
        img.naturalWidth * scale,
        img.naturalHeight * scale
      );
      canvas.toBlob(
        (b) => {
          if (!b || cancelled) return;
          createdUrl = URL.createObjectURL(b);
          setRotatedPreviewUrl(createdUrl);
        },
        "image/jpeg",
        0.92
      );
    };
    img.src = sourceUrl;

    return () => {
      cancelled = true;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [rotation, sourceUrl]);

  const minNormW = Math.min(0.9, 64 / effWidth);
  const minNormH = Math.min(0.9, 64 / effHeight);

  const clampCrop = useCallback(
    (next: CropRect): CropRect => {
      const w = Math.max(minNormW, Math.min(1, next.width));
      const h = Math.max(minNormH, Math.min(1, next.height));
      const x = Math.max(0, Math.min(1 - w, next.x));
      const y = Math.max(0, Math.min(1 - h, next.y));
      return { x, y, width: w, height: h };
    },
    [minNormW, minNormH]
  );

  const startDrag = (mode: DragMode, e: React.PointerEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const targetEl = imgRef.current ?? stageRef.current;
    if (!targetEl) return;
    const rect = targetEl.getBoundingClientRect();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dragRef.current = {
      mode,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startCrop: crop,
      boxWidth: rect.width,
      boxHeight: rect.height,
    };
  };

  const onPointerMove = (e: React.PointerEvent) => {
    const sess = dragRef.current;
    if (!sess || !sess.mode) return;
    const dx = (e.clientX - sess.startClientX) / Math.max(1, sess.boxWidth);
    const dy = (e.clientY - sess.startClientY) / Math.max(1, sess.boxHeight);
    const s = sess.startCrop;

    if (sess.mode === "move") {
      setCrop(
        clampCrop({
          ...s,
          x: s.x + dx,
          y: s.y + dy,
        })
      );
      return;
    }

    let left = s.x;
    let top = s.y;
    let right = s.x + s.width;
    let bottom = s.y + s.height;

    if (sess.mode.includes("w")) left = Math.min(right - minNormW, Math.max(0, s.x + dx));
    if (sess.mode.includes("e")) right = Math.max(left + minNormW, Math.min(1, s.x + s.width + dx));
    if (sess.mode.includes("n")) top = Math.min(bottom - minNormH, Math.max(0, s.y + dy));
    if (sess.mode.includes("s")) bottom = Math.max(top + minNormH, Math.min(1, s.y + s.height + dy));

    let nextW = right - left;
    let nextH = bottom - top;

    if (squareLock) {
      // Jaga agar sisi piksel sama panjang (persegi 1:1) tanpa menggeser sudut jangkar
      const pxW = nextW * effWidth;
      const pxH = nextH * effHeight;
      const maxW = (sess.mode.includes("w") ? right : 1 - left) * effWidth;
      const maxH = (sess.mode.includes("n") ? bottom : 1 - top) * effHeight;
      const sidePx = Math.max(64, Math.min(pxW, pxH, maxW, maxH));
      const sqW = sidePx / effWidth;
      const sqH = sidePx / effHeight;

      if (sess.mode.includes("w")) left = right - sqW;
      else right = left + sqW;
      if (sess.mode.includes("n")) top = bottom - sqH;
      else bottom = top + sqH;
      nextW = right - left;
      nextH = bottom - top;
    }

    setCrop(clampCrop({ x: left, y: top, width: nextW, height: nextH }));
  };

  const endDrag = () => {
    dragRef.current = null;
  };

  const handleSizeSlider = (pct: number) => {
    const ratio = Math.max(0.15, Math.min(1, pct / 100));
    const cx = crop.x + crop.width / 2;
    const cy = crop.y + crop.height / 2;

    if (squareLock) {
      const sidePx = Math.round(Math.min(effWidth, effHeight) * ratio);
      const nw = sidePx / effWidth;
      const nh = sidePx / effHeight;
      setCrop(clampCrop({ x: cx - nw / 2, y: cy - nh / 2, width: nw, height: nh }));
    } else {
      const aspect = (crop.width * effWidth) / Math.max(1, crop.height * effHeight);
      let nw = ratio;
      let nh = (nw * effWidth) / aspect / effHeight;
      if (nh > 1) {
        nh = 1;
        nw = (nh * effHeight * aspect) / effWidth;
      }
      setCrop(clampCrop({ x: cx - nw / 2, y: cy - nh / 2, width: nw, height: nh }));
    }
  };

  const handleRotate = () => {
    const nextRot = ((rotation + 90) % 360) as RotationDeg;
    const nextW = nextRot === 90 || nextRot === 270 ? sourceHeight : sourceWidth;
    const nextH = nextRot === 90 || nextRot === 270 ? sourceWidth : sourceHeight;
    setRotation(nextRot);
    setCrop(defaultSquareCrop(nextW, nextH));
  };

  const handleToggleSquare = (lock: boolean) => {
    setSquareLock(lock);
    if (lock) {
      const cx = crop.x + crop.width / 2;
      const cy = crop.y + crop.height / 2;
      const sidePx = Math.max(
        64,
        Math.min(crop.width * effWidth, crop.height * effHeight)
      );
      const nw = sidePx / effWidth;
      const nh = sidePx / effHeight;
      setCrop(clampCrop({ x: cx - nw / 2, y: cy - nh / 2, width: nw, height: nh }));
    }
  };

  const cropPx = useMemo(
    () => ({
      w: Math.max(64, Math.round(crop.width * effWidth)),
      h: Math.max(64, Math.round(crop.height * effHeight)),
    }),
    [crop, effWidth, effHeight]
  );

  const sliderPercent = useMemo(() => {
    const base = Math.min(effWidth, effHeight);
    return Math.round((Math.min(cropPx.w, cropPx.h) / Math.max(1, base)) * 100);
  }, [cropPx, effWidth, effHeight]);

  const runAction = async (mode: "identify" | "preview" | "full") => {
    setBusy(true);
    setError("");
    try {
      let targetCrop: CropRect = crop;
      if (mode === "full") {
        targetCrop = { x: 0, y: 0, width: 1, height: 1 };
      } else if (squareLock) {
        const cx = crop.x + crop.width / 2;
        const cy = crop.y + crop.height / 2;
        const sidePx = Math.max(
          64,
          Math.min(
            effWidth,
            effHeight,
            Math.round(Math.min(crop.width * effWidth, crop.height * effHeight))
          )
        );
        const nw = sidePx / effWidth;
        const nh = sidePx / effHeight;
        targetCrop = clampCrop({ x: cx - nw / 2, y: cy - nh / 2, width: nw, height: nh });
      }
      const out = await renderCroppedImage(sourceUrl, targetCrop, rotation);
      const dims = `${out.width}x${out.height} px`;
      if (mode === "identify") {
        onCropAndIdentify(out.blob, out.previewUrl, dims, targetCrop, rotation);
      } else if (mode === "preview") {
        onSavePreview(out.blob, out.previewUrl, dims, targetCrop, rotation);
      } else {
        onUseFull(out.blob, out.previewUrl, dims, rotation);
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Gagal memotong gambar koin."
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="overflow-hidden border border-ink bg-paper p-5 md:p-6">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
        <BracketLabel variant="signal">POTONG (CROP) AREA KOIN</BracketLabel>
        <span className="max-w-full truncate font-mono text-[11px] text-muted">
          {filename} ({effWidth}x{effHeight} px)
        </span>
      </div>
      <p className="mb-4 font-mono text-[11px] text-muted">
        Pastikan seluruh tepi bulat uang koin (disertai sedikit latar belakang di luar koin) berada di dalam kotak merah.
      </p>

      {/* Toolbar rasio & rotasi */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Rasio potong gambar">
          <button
            type="button"
            onClick={() => handleToggleSquare(true)}
            className={
              squareLock
                ? "border border-ink bg-ink px-3 py-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-paper"
                : "border border-line px-3 py-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-ink hover:border-ink"
            }
          >
            [1:1 PERSEGI (KOIN)]
          </button>
          <button
            type="button"
            onClick={() => handleToggleSquare(false)}
            className={
              !squareLock
                ? "border border-ink bg-ink px-3 py-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-paper"
                : "border border-line px-3 py-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-ink hover:border-ink"
            }
          >
            [BEBAS]
          </button>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={handleRotate}
            className="inline-flex items-center gap-1.5 border border-line px-3 py-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-ink hover:border-ink"
          >
            <RotateCw className="h-3.5 w-3.5" aria-hidden="true" />
            PUTAR 90°
          </button>
          <button
            type="button"
            onClick={() =>
              setCrop(
                clampCrop({
                  ...crop,
                  x: (1 - crop.width) / 2,
                  y: (1 - crop.height) / 2,
                })
              )
            }
            className="border border-line px-3 py-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-ink hover:border-ink"
          >
            TENGAHKAN
          </button>
          <button
            type="button"
            onClick={() => {
              setRotation(0);
              setSquareLock(true);
              setCrop(defaultSquareCrop(sourceWidth, sourceHeight));
            }}
            className="inline-flex items-center gap-1 border border-line px-3 py-1.5 font-mono text-[10px] font-bold uppercase tracking-[0.12em] text-ink hover:border-ink"
          >
            <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
            RESET
          </button>
        </div>
      </div>

      {/* Kanvas interaktif crop */}
      <div className="flex justify-center overflow-hidden border border-line bg-ink/90 p-3 select-none">
        <div
          ref={stageRef}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          className="relative inline-block max-w-full touch-none leading-none"
        >
          <img
            ref={imgRef}
            src={rotatedPreviewUrl}
            alt="Area pemotongan gambar koin"
            width={effWidth}
            height={effHeight}
            draggable={false}
            className="block h-auto max-h-[420px] w-auto max-w-full pointer-events-none select-none"
          />

          {/* Overlay gelap di luar area crop */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute top-0 right-0 left-0 bg-ink/65"
            style={{ height: `${crop.y * 100}%` }}
          />
          <div
            aria-hidden="true"
            className="pointer-events-none absolute right-0 bottom-0 left-0 bg-ink/65"
            style={{ top: `${(crop.y + crop.height) * 100}%` }}
          />
          <div
            aria-hidden="true"
            className="pointer-events-none absolute left-0 bg-ink/65"
            style={{
              top: `${crop.y * 100}%`,
              height: `${crop.height * 100}%`,
              width: `${crop.x * 100}%`,
            }}
          />
          <div
            aria-hidden="true"
            className="pointer-events-none absolute right-0 bg-ink/65"
            style={{
              top: `${crop.y * 100}%`,
              height: `${crop.height * 100}%`,
              left: `${(crop.x + crop.width) * 100}%`,
            }}
          />

          {/* Kotak area crop yang dapat digeser & diubah ukuran */}
          <div
            role="region"
            aria-label="Kotak pemotongan gambar, seret untuk memindahkan"
            onPointerDown={(e) => startDrag("move", e)}
            style={{
              left: `${crop.x * 100}%`,
              top: `${crop.y * 100}%`,
              width: `${crop.width * 100}%`,
              height: `${crop.height * 100}%`,
            }}
            className="absolute cursor-move border-2 border-signal"
          >
            {/* Grid 3x3 & lingkaran bantu koin */}
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 grid grid-cols-3 grid-rows-3"
            >
              <div className="border-r border-b border-white/25" />
              <div className="border-r border-b border-white/25" />
              <div className="border-b border-white/25" />
              <div className="border-r border-b border-white/25" />
              <div className="border-r border-b border-white/25" />
              <div className="border-b border-white/25" />
              <div className="border-r border-white/25" />
              <div className="border-r border-white/25" />
              <div />
            </div>
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-2 rounded-full border border-dashed border-white/75"
            />

            {/* 4 Handle sudut */}
            <button
              type="button"
              aria-label="Ubah ukuran sudut kiri atas"
              onPointerDown={(e) => startDrag("nw", e)}
              className="absolute -top-2 -left-2 h-5 w-5 cursor-nwse-resize border-2 border-ink bg-signal"
            />
            <button
              type="button"
              aria-label="Ubah ukuran sudut kanan atas"
              onPointerDown={(e) => startDrag("ne", e)}
              className="absolute -top-2 -right-2 h-5 w-5 cursor-nesw-resize border-2 border-ink bg-signal"
            />
            <button
              type="button"
              aria-label="Ubah ukuran sudut kiri bawah"
              onPointerDown={(e) => startDrag("sw", e)}
              className="absolute -bottom-2 -left-2 h-5 w-5 cursor-nesw-resize border-2 border-ink bg-signal"
            />
            <button
              type="button"
              aria-label="Ubah ukuran sudut kanan bawah"
              onPointerDown={(e) => startDrag("se", e)}
              className="absolute -right-2 -bottom-2 h-5 w-5 cursor-nwse-resize border-2 border-ink bg-signal"
            />
          </div>
        </div>
      </div>

      {/* Slider ukuran & informasi dimensi crop */}
      <div className="mt-4 flex flex-col gap-3 border-b border-line pb-4 sm:flex-row sm:items-center sm:justify-between">
        <label
          htmlFor="crop-size-slider"
          className="flex flex-1 items-center gap-3 font-mono text-[11px] uppercase tracking-[0.1em] text-ink"
        >
          <span>UKURAN CROP:</span>
          <input
            id="crop-size-slider"
            type="range"
            min={15}
            max={100}
            value={Math.max(15, Math.min(100, sliderPercent))}
            onChange={(e) => handleSizeSlider(Number(e.target.value))}
            className="flex-1 accent-signal-strong"
          />
        </label>
        <span className="font-mono text-[11px] font-bold uppercase tracking-[0.1em] text-signal-strong">
          HASIL CROP: {cropPx.w} X {cropPx.h} PX
        </span>
      </div>

      {error && (
        <p
          role="alert"
          className="mt-4 border border-signal-strong bg-signal-strong/10 p-3 font-mono text-xs text-signal-strong"
        >
          {error}
        </p>
      )}

      {/* Aksi */}
      <div className="mt-5 flex flex-wrap gap-3">
        <ActionButton
          variant="signal"
          disabled={busy}
          onClick={() => runAction("identify")}
        >
          {busy ? "MEMPROSES..." : "POTONG & IDENTIFIKASI SEKARANG"}
        </ActionButton>
        <PillButton disabled={busy} onClick={() => runAction("preview")}>
          SIMPAN KE PRATINJAU
        </PillButton>
        <PillButton disabled={busy} onClick={() => runAction("full")}>
          GUNAKAN GAMBAR PENUH
        </PillButton>
        <PillButton disabled={busy} onClick={onCancel}>
          GANTI FOTO
        </PillButton>
      </div>
    </div>
  );
}
