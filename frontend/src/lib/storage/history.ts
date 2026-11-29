import { HISTORY_STORAGE } from "@/config/thresholds";

export interface HistoryItem {
  id: string;
  timestamp: string;
  slug: string;
  name: string;
  confidence: number;
  thumbnailDataUrl: string;
}

export function loadHistory(): HistoryItem[] {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE.KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveHistoryItem(item: HistoryItem): HistoryItem[] {
  const existing = loadHistory().filter((h) => h.id !== item.id);
  const next = [item, ...existing].slice(0, HISTORY_STORAGE.MAX_ITEMS);
  try {
    localStorage.setItem(HISTORY_STORAGE.KEY, JSON.stringify(next));
  } catch {
    // Abaikan bila quota penuh, coba simpan tanpa thumbnail
    const slim = next.map((n, idx) =>
      idx === 0 ? { ...n, thumbnailDataUrl: "" } : n
    );
    localStorage.setItem(HISTORY_STORAGE.KEY, JSON.stringify(slim));
  }
  return next;
}

export function removeHistoryItem(id: string): HistoryItem[] {
  const next = loadHistory().filter((item) => item.id !== id);
  localStorage.setItem(HISTORY_STORAGE.KEY, JSON.stringify(next));
  return next;
}

export function clearHistory(): HistoryItem[] {
  localStorage.removeItem(HISTORY_STORAGE.KEY);
  return [];
}
