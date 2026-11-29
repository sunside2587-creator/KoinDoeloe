import { UPLOAD_CONSTRAINTS } from "@/config/thresholds";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") || "/api";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status = 0, code = "API_ERROR") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number } = {}
): Promise<T> {
  const { timeoutMs = UPLOAD_CONSTRAINTS.REQUEST_TIMEOUT_MS, signal, ...init } = options;
  const controller = new AbortController();

  const onParentAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", onParentAbort, { once: true });
  }

  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
    });

    const contentType = res.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
      ? await res.json()
      : null;

    if (!res.ok) {
      const detail = payload?.detail || payload;
      const msg =
        detail?.message ||
        `Permintaan gagal dengan kode HTTP ${res.status}.`;
      const code = detail?.error || `HTTP_${res.status}`;
      throw new ApiError(msg, res.status, code);
    }

    return payload as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      if (signal?.aborted) {
        throw new ApiError("Proses identifikasi dibatalkan.", 0, "ABORTED");
      }
      throw new ApiError(
        "Waktu koneksi habis (timeout 30 detik). Pastikan server backend berjalan.",
        408,
        "TIMEOUT"
      );
    }
    throw new ApiError(
      "Tidak dapat terhubung ke server backend. Pastikan API Python berjalan di port 8000.",
      0,
      "NETWORK_ERROR"
    );
  } finally {
    window.clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", onParentAbort);
  }
}
