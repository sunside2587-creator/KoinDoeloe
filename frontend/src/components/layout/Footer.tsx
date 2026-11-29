import { Link } from "react-router-dom";
import { BrandMark } from "@/components/layout/Navbar";
import { PillButton } from "@/components/ui/Buttons";

export function Footer() {
  return (
    <footer className="border-t border-paper/20 bg-ink text-paper">
      <div className="mx-auto max-w-[1440px] border-x border-paper/15 px-4 py-12 md:px-8 md:py-16">
        <div className="flex flex-col justify-between gap-8 border-b border-paper/20 pb-10 md:flex-row md:items-center">
          <div className="flex items-center gap-4">
            <BrandMark invert />
            <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-paper/70">
              [HSV + GLCM + ORB / KNN]
            </span>
          </div>
          <div className="flex flex-wrap gap-3">
            <PillButton variant="dark" to="/identifikasi">
              IDENTIFIKASI KOIN
            </PillButton>
            <PillButton variant="dark" to="/katalog">
              KATALOG KOIN
            </PillButton>
            <PillButton variant="dark" to="/metodologi">
              METODOLOGI MODEL
            </PillButton>
          </div>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-6 text-xs text-paper/75 md:grid-cols-3">
          <p className="leading-relaxed">
            Sistem Computer Vision untuk klasifikasi uang logam jadul Indonesia
            menggunakan ekstraksi fitur warna HSV, tekstur GLCM, pola relief ORB-BoVW,
            dan klasifier K-Nearest Neighbors (KNN).
          </p>
          <div className="space-y-1.5 font-mono text-[11px] uppercase tracking-[0.12em]">
            <div>
              <Link to="/identifikasi" className="hover:text-signal">
                [IDENTIFIKASI]
              </Link>
            </div>
            <div>
              <Link to="/katalog" className="hover:text-signal">
                [KATALOG]
              </Link>
            </div>
            <div>
              <Link to="/metodologi" className="hover:text-signal">
                [METODOLOGI]
              </Link>
            </div>
            <div>
              <Link to="/riwayat" className="hover:text-signal">
                [RIWAYAT LOKAL]
              </Link>
            </div>
          </div>
          <p className="font-mono text-[11px] leading-relaxed text-paper/65">
            PRIVASI: Gambar yang diunggah diproses langsung di memori server dan tidak
            disimpan secara permanen. Riwayat identifikasi hanya tersimpan di browser Anda.
          </p>
        </div>
      </div>
    </footer>
  );
}
