import { BracketLabel } from "@/components/ui/BracketLabel";
import { ActionButton, PillButton } from "@/components/ui/Buttons";

export function NotFoundPage() {
  return (
    <div className="px-4 py-20 md:px-8 md:py-28">
      <BracketLabel variant="signal">HALAMAN TIDAK DITEMUKAN</BracketLabel>
      <div className="font-display-wide mt-4 select-none text-[clamp(6rem,22vw,18rem)] font-black leading-[0.82] tracking-tighter text-signal">
        404
      </div>
      <p className="mt-6 max-w-md text-sm leading-relaxed text-muted">
        Alamat yang Anda buka tidak tersedia di sistem KoinDoeloe. Gunakan navigasi di
        bawah untuk kembali ke halaman utama atau langsung mengidentifikasi koin.
      </p>
      <div className="mt-8 flex flex-wrap gap-3">
        <ActionButton variant="ink" to="/">
          KEMBALI KE BERANDA
        </ActionButton>
        <PillButton to="/identifikasi">IDENTIFIKASI KOIN</PillButton>
      </div>
    </div>
  );
}
