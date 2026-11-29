import { apiFetch } from "@/lib/api/client";
import {
  CoinInfoSchema,
  CoinSummarySchema,
  ModelInfoSchema,
  PredictResponseSchema,
  type CoinInfo,
  type CoinSummary,
  type ModelInfo,
  type PredictResponse,
} from "@/lib/schemas/api";
import { z } from "zod";

export async function predictCoin(
  blob: Blob,
  filename: string,
  signal?: AbortSignal
): Promise<PredictResponse> {
  const formData = new FormData();
  formData.append("image", blob, filename);

  const raw = await apiFetch<unknown>(
    "/predict?include_artifacts=true&include_neighbors=true",
    {
      method: "POST",
      body: formData,
      signal,
    }
  );
  return PredictResponseSchema.parse(raw);
}

let coinsCache: CoinSummary[] | null = null;
const coinDetailCache = new Map<string, CoinInfo>();
let modelCache: ModelInfo | null = null;

export async function fetchCoins(): Promise<CoinSummary[]> {
  if (coinsCache) return coinsCache;
  const raw = await apiFetch<unknown>("/coins");
  const parsed = z.array(CoinSummarySchema).parse(raw);
  coinsCache = parsed;
  return parsed;
}

export async function fetchCoinDetail(slug: string): Promise<CoinInfo> {
  const cached = coinDetailCache.get(slug);
  if (cached) return cached;
  const raw = await apiFetch<unknown>(`/coins/${encodeURIComponent(slug)}`);
  const parsed = CoinInfoSchema.parse(raw);
  coinDetailCache.set(slug, parsed);
  return parsed;
}

export async function fetchModelInfo(): Promise<ModelInfo> {
  if (modelCache) return modelCache;
  const raw = await apiFetch<unknown>("/model");
  const parsed = ModelInfoSchema.parse(raw);
  modelCache = parsed;
  return parsed;
}
