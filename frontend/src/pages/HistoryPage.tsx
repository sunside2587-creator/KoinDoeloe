import { useState } from "react";
import { Link } from "react-router-dom";
import { Trash2 } from "lucide-react";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { ActionButton, PillButton } from "@/components/ui/Buttons";
import { HashHeading } from "@/components/ui/HashHeading";
import { SlashMark } from "@/components/ui/SlashMark";
import {
  clearHistory,
  loadHistory,
  removeHistoryItem,
  type HistoryItem,
} from "@/lib/storage/history";
import { formatPercent } from "@/lib/utils/cn";

export function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[]>(() => loadHistory());

  const handleDelete = (id: string) => {
    setItems(removeHistoryItem(id));
  };

  const handleClear = () => {
    setItems(clearHistory());
  };

  return (
    <div className="px-4 py-12 md:px-8 md:py-16">
      <div className="flex flex-col justify-between gap-6 border-b border-line pb-10 md:flex-row md:items-end">
        <div>
          <div className="mb-3 flex items-center gap-3">
            <SlashMark />
            <BracketLabel variant="signal">PENYIMPANAN LOKAL BROWSER</BracketLabel>
          </div>
          <HashHeading
            as="h1"
            lines={[
              { text: "#RIWAYAT" },
              { text: "IDENTIFIKASI", accent: true, indent: 1 },
            ]}
          />
        </div>

        {items.length > 0 && (
          <PillButton onClick={handleClear}>HAPUS SEMUA RIWAYAT</PillButton>
        )}
      </div>

      {items.length === 0 ? (
        <div className="my-12 border border-line p-10 text-center">
          <BracketLabel>RIWAYAT KOSONG</BracketLabel>
          <p className="mt-4 text-sm text-muted">
            Belum ada koin yang diidentifikasi di browser ini. Riwayat maksimal 10
            pemindaian terakhir tersimpan otomatis di perangkat Anda.
          </p>
          <div className="mt-6">
            <ActionButton variant="ink" to="/identifikasi">
              IDENTIFIKASI KOIN PERTAMA
            </ActionButton>
          </div>
        </div>
      ) : (
        <div className="mt-8 divide-y divide-line border-y border-line">
          {items.map((item) => (
            <div
              key={item.id}
              className="flex flex-col justify-between gap-4 py-5 sm:flex-row sm:items-center"
            >
              <div className="flex items-center gap-4">
                {item.thumbnailDataUrl ? (
                  <img
                    src={item.thumbnailDataUrl}
                    alt={item.name}
                    width={72}
                    height={72}
                    className="h-16 w-16 border border-line object-cover"
                  />
                ) : (
                  <div className="flex h-16 w-16 items-center justify-center border border-line font-mono text-[10px] text-muted">
                    KOIN
                  </div>
                )}

                <div>
                  <h2 className="font-display text-lg font-black uppercase text-ink">
                    {item.name}
                  </h2>
                  <p className="font-mono text-[11px] uppercase tracking-[0.1em] text-muted">
                    CONFIDENCE {formatPercent(item.confidence)} /{" "}
                    {new Date(item.timestamp).toLocaleString("id-ID")}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <Link
                  to={`/katalog/${item.slug}`}
                  className="font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-signal-strong hover:underline"
                >
                  [BUKA INFO KOIN]
                </Link>
                <button
                  type="button"
                  onClick={() => handleDelete(item.id)}
                  aria-label={`Hapus riwayat ${item.name}`}
                  className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center border border-line text-ink hover:border-signal-strong hover:text-signal-strong"
                >
                  <Trash2 className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
