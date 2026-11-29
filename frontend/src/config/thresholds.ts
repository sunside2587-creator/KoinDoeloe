export const CONFIDENCE_THRESHOLDS = {
  HIGH: 0.7,
  MEDIUM: 0.42,
} as const;

export const UPLOAD_CONSTRAINTS = {
  MAX_FILE_BYTES: 10 * 1024 * 1024,
  MIN_WIDTH_PX: 64,
  MIN_HEIGHT_PX: 64,
  TARGET_MAX_DIM_PX: 1024,
  JPEG_QUALITY: 0.9,
  ALLOWED_MIME_TYPES: ["image/jpeg", "image/png", "image/webp"] as const,
  REQUEST_TIMEOUT_MS: 30_000,
} as const;

export const HISTORY_STORAGE = {
  KEY: "koindoeloe_identify_history_v1",
  MAX_ITEMS: 10,
} as const;
