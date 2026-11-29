import { UPLOAD_CONSTRAINTS } from "@/config/thresholds";

export interface ImageValidationResult {
  ok: boolean;
  error?: string;
}

export interface CropRect {
  x: number; // 0..1 normalized left
  y: number; // 0..1 normalized top
  width: number; // 0..1 normalized width
  height: number; // 0..1 normalized height
}

export type RotationDeg = 0 | 90 | 180 | 270;

export function validateImageFile(file: File): ImageValidationResult {
  if (
    !UPLOAD_CONSTRAINTS.ALLOWED_MIME_TYPES.includes(
      file.type as (typeof UPLOAD_CONSTRAINTS.ALLOWED_MIME_TYPES)[number]
    )
  ) {
    return {
      ok: false,
      error: "Format berkas harus JPG, PNG, atau WEBP.",
    };
  }
  if (file.size > UPLOAD_CONSTRAINTS.MAX_FILE_BYTES) {
    return {
      ok: false,
      error: "Ukuran berkas melebihi batas maksimal 10 MB.",
    };
  }
  return { ok: true };
}

export async function loadSourceForCrop(file: Blob): Promise<{
  sourceUrl: string;
  width: number;
  height: number;
}> {
  const bitmap = await createImageBitmap(file, {
    imageOrientation: "from-image",
  });
  const origW = bitmap.width;
  const origH = bitmap.height;

  if (
    origW < UPLOAD_CONSTRAINTS.MIN_WIDTH_PX ||
    origH < UPLOAD_CONSTRAINTS.MIN_HEIGHT_PX
  ) {
    bitmap.close();
    throw new Error(
      `Resolusi gambar terlalu kecil (${origW}x${origH} px). Minimal ${UPLOAD_CONSTRAINTS.MIN_WIDTH_PX}x${UPLOAD_CONSTRAINTS.MIN_HEIGHT_PX} px.`
    );
  }

  const maxCap = 3200;
  const minDim = Math.min(origW, origH);
  const scale =
    minDim < 320 ? 320 / minDim : Math.min(1, maxCap / Math.max(origW, origH));
  const width = Math.max(1, Math.round(origW * scale));
  const height = Math.max(1, Math.round(origH * scale));

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    bitmap.close();
    throw new Error("Gagal menyiapkan kanvas pemotongan gambar.");
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();

  const outBlob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Gagal memuat gambar sumber."))),
      "image/jpeg",
      0.95
    );
  });

  return {
    sourceUrl: URL.createObjectURL(outBlob),
    width,
    height,
  };
}

export async function renderCroppedImage(
  sourceUrl: string,
  crop: CropRect,
  rotation: RotationDeg = 0
): Promise<{
  blob: Blob;
  previewUrl: string;
  width: number;
  height: number;
}> {
  const img = new Image();
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("Gagal membaca gambar sumber."));
    img.src = sourceUrl;
  });

  const rotCanvas = document.createElement("canvas");
  const swap = rotation === 90 || rotation === 270;
  const fullW = swap ? img.naturalHeight : img.naturalWidth;
  const fullH = swap ? img.naturalWidth : img.naturalHeight;
  rotCanvas.width = fullW;
  rotCanvas.height = fullH;

  const rctx = rotCanvas.getContext("2d");
  if (!rctx) throw new Error("Gagal memproses rotasi gambar.");

  rctx.save();
  rctx.translate(fullW / 2, fullH / 2);
  rctx.rotate((rotation * Math.PI) / 180);
  rctx.drawImage(img, -img.naturalWidth / 2, -img.naturalHeight / 2);
  rctx.restore();

  const sx = Math.max(0, Math.min(fullW - 1, Math.round(crop.x * fullW)));
  const sy = Math.max(0, Math.min(fullH - 1, Math.round(crop.y * fullH)));
  const sw = Math.max(64, Math.min(fullW - sx, Math.round(crop.width * fullW)));
  const sh = Math.max(64, Math.min(fullH - sy, Math.round(crop.height * fullH)));

  const maxDim = UPLOAD_CONSTRAINTS.TARGET_MAX_DIM_PX;
  const maxCropSide = Math.max(sw, sh);
  const scale =
    maxCropSide < 320 ? 320 / maxCropSide : Math.min(1, maxDim / maxCropSide);
  const outW = Math.max(1, Math.round(sw * scale));
  const outH = Math.max(1, Math.round(sh * scale));

  const outCanvas = document.createElement("canvas");
  outCanvas.width = outW;
  outCanvas.height = outH;
  const octx = outCanvas.getContext("2d");
  if (!octx) throw new Error("Gagal memotong gambar.");

  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = "high";
  octx.drawImage(rotCanvas, sx, sy, sw, sh, 0, 0, outW, outH);

  const outBlob = await new Promise<Blob>((resolve, reject) => {
    outCanvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Gagal menyimpan hasil crop."))),
      "image/jpeg",
      0.92
    );
  });

  return {
    blob: outBlob,
    previewUrl: URL.createObjectURL(outBlob),
    width: outW,
    height: outH,
  };
}

export async function prepareImageForUpload(
  file: Blob
): Promise<{
  blob: Blob;
  previewUrl: string;
  width: number;
  height: number;
}> {
  const bitmap = await createImageBitmap(file, {
    imageOrientation: "from-image",
  });
  const origW = bitmap.width;
  const origH = bitmap.height;

  if (
    origW < UPLOAD_CONSTRAINTS.MIN_WIDTH_PX ||
    origH < UPLOAD_CONSTRAINTS.MIN_HEIGHT_PX
  ) {
    bitmap.close();
    throw new Error(
      `Resolusi gambar terlalu kecil (${origW}x${origH} px). Minimal ${UPLOAD_CONSTRAINTS.MIN_WIDTH_PX}x${UPLOAD_CONSTRAINTS.MIN_HEIGHT_PX} px.`
    );
  }

  const maxDim = UPLOAD_CONSTRAINTS.TARGET_MAX_DIM_PX;
  const minDim = Math.min(origW, origH);
  const scale =
    minDim < 320 ? 320 / minDim : Math.min(1, maxDim / Math.max(origW, origH));
  const targetW = Math.max(1, Math.round(origW * scale));
  const targetH = Math.max(1, Math.round(origH * scale));

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    bitmap.close();
    throw new Error("Gagal menyiapkan kanvas pemrosesan gambar.");
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, targetW, targetH);
  bitmap.close();

  const outBlob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Gagal mengompres gambar."))),
      "image/jpeg",
      UPLOAD_CONSTRAINTS.JPEG_QUALITY
    );
  });

  const previewUrl = URL.createObjectURL(outBlob);
  return { blob: outBlob, previewUrl, width: targetW, height: targetH };
}

export async function createThumbnailDataUrl(
  srcUrl: string,
  size = 96
): Promise<string> {
  try {
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Gagal memuat gambar"));
      img.src = srcUrl;
    });
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) return "";
    const minSide = Math.min(img.width, img.height);
    const sx = (img.width - minSide) / 2;
    const sy = (img.height - minSide) / 2;
    ctx.drawImage(img, sx, sy, minSide, minSide, 0, 0, size, size);
    return canvas.toDataURL("image/jpeg", 0.72);
  } catch {
    return "";
  }
}
