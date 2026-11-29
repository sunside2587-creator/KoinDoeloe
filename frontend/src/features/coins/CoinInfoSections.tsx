import { Link } from "react-router-dom";
import { BracketLabel } from "@/components/ui/BracketLabel";
import { HashHeading } from "@/components/ui/HashHeading";
import { MonoImage } from "@/components/ui/MonoImage";
import { PillButton } from "@/components/ui/Buttons";
import type { CoinInfo } from "@/lib/schemas/api";
import { formatIDR } from "@/lib/utils/cn";

function formatNullableMetric(value: number | null, unit: string): string {
  if (value === null || value === undefined) return "Data belum tersedia";
  return `${value} ${unit}`;
}

function SectionRow({
  id,
  index,
  bracket,
  headingLines,
  children,
}: {
  id: string;
  index: string;
  bracket: string;
  headingLines: { text: string; accent?: boolean; indent?: 0 | 1 | 2 }[];
  children: React.ReactNode;
}) {
  return (
    <section
      id={id}
      className="scroll-mt-28 overflow-hidden border-t border-line px-4 py-12 md:px-8 md:py-16"
    >
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
        <div className="min-w-0 lg:col-span-4">
          <div className="mb-3 flex items-center gap-3">
            <BracketLabel variant="signal">{index} / {bracket}</BracketLabel>
          </div>
          <HashHeading lines={headingLines} as="h2" />
        </div>
        <div className="min-w-0 lg:col-span-8">{children}</div>
      </div>
    </section>
  );
}

function DataRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="grid grid-cols-1 gap-1 border-b border-line py-3.5 sm:grid-cols-12 sm:gap-4">
      <dt className="min-w-0 font-mono text-[11px] uppercase tracking-[0.12em] text-muted sm:col-span-4">
        {label}
      </dt>
      <dd className="min-w-0 break-words text-sm font-medium text-ink sm:col-span-8">{value}</dd>
    </div>
  );
}

export function CoinInfoSections({ coin }: { coin: CoinInfo }) {
  return (
    <div>
      {/* Blok 3: Identitas Koin */}
      <SectionRow
        id="identitas"
        index="01"
        bracket="IDENTITAS"
        headingLines={[
          { text: "#IDENTITAS" },
          { text: "RESMI_KOIN", accent: true, indent: 1 },
        ]}
      >
        <dl className="border-t border-line">
          <DataRow label="Nama Resmi" value={coin.identity.official_name} />
          <DataRow label="Nama Populer" value={coin.identity.name} />
          <DataRow
            label="Nominal"
            value={`Rp${coin.identity.denomination} (${coin.identity.currency})`}
          />
          <DataRow label="Seri Emisi" value={coin.identity.series} />
          <DataRow label="Tahun Emisi" value={coin.identity.emission_year} />
          <DataRow label="Rentang Tahun Cetak" value={coin.identity.minting_years} />
          <DataRow label="Penerbit" value={coin.identity.issuer} />
          <DataRow label="Pencetak" value={coin.identity.minter} />
        </dl>
      </SectionRow>

      {/* Blok 4: Spesifikasi Fisik */}
      <SectionRow
        id="spesifikasi"
        index="02"
        bracket="SPESIFIKASI"
        headingLines={[
          { text: "#SPESIFIKASI" },
          { text: "FISIK_LOGAM", accent: true, indent: 1 },
        ]}
      >
        <dl className="border-t border-line">
          <DataRow label="Material Utama" value={coin.specs.material} />
          {coin.specs.composition && (
            <DataRow label="Komposisi Paduan" value={coin.specs.composition} />
          )}
          <DataRow label="Warna Logam" value={coin.specs.color} />
          <DataRow
            label="Diameter"
            value={formatNullableMetric(coin.specs.diameter_mm, "mm")}
          />
          <DataRow
            label="Ketebalan"
            value={formatNullableMetric(coin.specs.thickness_mm, "mm")}
          />
          <DataRow
            label="Berat"
            value={formatNullableMetric(coin.specs.weight_g, "gram")}
          />
          <DataRow label="Bentuk" value={coin.specs.shape} />
          <DataRow label="Jenis Tepi" value={coin.specs.edge} />
        </dl>
      </SectionRow>

      {/* Blok 5: Desain Obverse & Reverse */}
      <SectionRow
        id="desain"
        index="03"
        bracket="DESAIN"
        headingLines={[
          { text: "#DESAIN_DUA" },
          { text: "SISI_KOIN", accent: true, indent: 1 },
        ]}
      >
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <article className="border border-line p-5">
            <div className="mb-3 flex items-center justify-between">
              <BracketLabel variant="signal">OBVERSE / DEPAN</BracketLabel>
            </div>
            <MonoImage
              src={coin.design.obverse.image_url}
              alt={`Referensi sisi depan ${coin.identity.name}`}
              width={400}
              height={400}
              className="mb-4 aspect-square w-full border border-line"
            />
            <p className="text-sm leading-relaxed text-ink">
              {coin.design.obverse.description}
            </p>
            <div className="mt-4 flex flex-wrap gap-2">
              {coin.design.obverse.inscriptions.map((txt) => (
                <span
                  key={txt}
                  className="border border-line px-2 py-1 font-mono text-[11px] uppercase tracking-wider text-ink"
                >
                  {txt}
                </span>
              ))}
            </div>
          </article>

          <article className="border border-line p-5">
            <div className="mb-3 flex items-center justify-between">
              <BracketLabel variant="signal">REVERSE / BELAKANG</BracketLabel>
            </div>
            <MonoImage
              src={coin.design.reverse.image_url}
              alt={`Referensi sisi belakang ${coin.identity.name}`}
              width={400}
              height={400}
              className="mb-4 aspect-square w-full border border-line"
            />
            <p className="text-sm leading-relaxed text-ink">
              {coin.design.reverse.description}
            </p>
            <div className="mt-4 flex flex-wrap gap-2">
              {coin.design.reverse.inscriptions.map((txt) => (
                <span
                  key={txt}
                  className="border border-line px-2 py-1 font-mono text-[11px] uppercase tracking-wider text-ink"
                >
                  {txt}
                </span>
              ))}
            </div>
          </article>
        </div>
        {coin.design.designer && (
          <p className="mt-4 font-mono text-[11px] uppercase tracking-[0.12em] text-muted">
            DESAINER: {coin.design.designer}
          </p>
        )}
      </SectionRow>

      {/* Blok 6: Makna & Cerita Relief */}
      <SectionRow
        id="cerita"
        index="04"
        bracket="RELIEF & BUDAYA"
        headingLines={[
          { text: "#MAKNA_DAN" },
          { text: "CERITA_RELIEF", accent: true, indent: 1 },
        ]}
      >
        <div className="mb-4 flex flex-wrap items-center gap-3">
          <span className="border border-ink bg-ink px-3 py-1 font-mono text-[11px] uppercase tracking-[0.12em] text-paper">
            {coin.story.origin_region}
          </span>
        </div>
        <h3 className="font-display text-2xl font-extrabold uppercase tracking-tight text-ink">
          {coin.story.title}
        </h3>
        <div className="mt-4 space-y-4 text-base leading-relaxed text-ink/90">
          {coin.story.paragraphs.map((p, i) => (
            <p key={i}>{p}</p>
          ))}
        </div>
      </SectionRow>

      {/* Blok 7: Konteks Sejarah & Ekonomi */}
      <SectionRow
        id="sejarah"
        index="05"
        bracket="SEJARAH"
        headingLines={[
          { text: "#KONTEKS" },
          { text: "SEJARAH", accent: true, indent: 1 },
        ]}
      >
        <p className="mb-4 font-mono text-xs font-bold uppercase tracking-[0.14em] text-signal-strong">
          ERA: {coin.history.era}
        </p>
        <div className="space-y-4 text-base leading-relaxed text-ink/90">
          {coin.history.paragraphs.map((p, i) => (
            <p key={i}>{p}</p>
          ))}
        </div>
      </SectionRow>

      {/* Blok 8: Status Hukum & Peredaran */}
      <SectionRow
        id="status"
        index="06"
        bracket="STATUS HUKUM"
        headingLines={[
          { text: "#STATUS" },
          { text: "PEREDARAN", accent: true, indent: 1 },
        ]}
      >
        <div className="border border-line p-6">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-line pb-4">
            <div>
              <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-muted">
                STATUS RESMI BANK INDONESIA
              </span>
              <p className="mt-1 font-display text-2xl font-black uppercase">
                {coin.legal_status.status === "ditarik"
                  ? "SUDAH DITARIK DARI PEREDARAN"
                  : "MASIH BERLAKU"}
              </p>
            </div>
            <span
              className={
                coin.legal_status.status === "ditarik"
                  ? "bg-signal-strong px-3 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-white"
                  : "bg-ink px-3 py-1.5 font-mono text-[11px] font-bold uppercase tracking-[0.12em] text-paper"
              }
            >
              {coin.legal_status.status === "ditarik" ? "DICABUT" : "SAH"}
            </span>
          </div>

          <dl className="mt-2">
            {coin.legal_status.legal_basis && (
              <DataRow label="Dasar Hukum" value={coin.legal_status.legal_basis} />
            )}
            {coin.legal_status.withdrawn_date && (
              <DataRow label="Tanggal Pencabutan" value={coin.legal_status.withdrawn_date} />
            )}
            <DataRow
              label="Penukaran di BI"
              value={
                coin.legal_status.exchangeable
                  ? "Masih dapat ditukarkan di Bank Indonesia"
                  : "Masa penukaran telah berakhir"
              }
            />
          </dl>
          <p className="mt-4 text-sm leading-relaxed text-muted">
            {coin.legal_status.note}
          </p>
        </div>
      </SectionRow>

      {/* Blok 9: Varian & Tahun Cetak */}
      <SectionRow
        id="varian"
        index="07"
        bracket="VARIAN CETAK"
        headingLines={[
          { text: "#TAHUN_CETAK" },
          { text: "DAN_VARIAN", accent: true, indent: 1 },
        ]}
      >
        <div className="overflow-x-auto border border-line">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-line bg-ink text-paper">
                <th className="px-4 py-3 font-mono text-[11px] uppercase tracking-[0.12em]">
                  Tahun
                </th>
                <th className="px-4 py-3 font-mono text-[11px] uppercase tracking-[0.12em]">
                  Material
                </th>
                <th className="px-4 py-3 font-mono text-[11px] uppercase tracking-[0.12em]">
                  Catatan
                </th>
              </tr>
            </thead>
            <tbody>
              {coin.variants.map((v, i) => (
                <tr key={i} className="border-b border-line last:border-b-0">
                  <td className="px-4 py-3 font-mono font-bold">{v.year}</td>
                  <td className="px-4 py-3">{v.material || coin.specs.material}</td>
                  <td className="px-4 py-3 text-muted">{v.note || "Cetak reguler"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionRow>

      {/* Blok 10: Nilai Koleksi */}
      <SectionRow
        id="nilai"
        index="08"
        bracket="NILAI KOLEKSI"
        headingLines={[
          { text: "#ESTIMASI" },
          { text: "NILAI_PASAR", accent: true, indent: 1 },
        ]}
      >
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {coin.collector_value.by_grade.map((item) => (
            <div key={item.grade} className="border border-line p-4">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs font-bold uppercase tracking-[0.14em] text-signal-strong">
                  GRADE {item.grade}
                </span>
              </div>
              <p className="mt-3 font-display text-lg font-extrabold text-ink">
                {formatIDR(item.min)}
              </p>
              <p className="font-mono text-[11px] text-muted">
                s.d. {formatIDR(item.max)}
              </p>
            </div>
          ))}
        </div>
        <div className="mt-4 border-l-2 border-signal-strong pl-4 text-xs leading-relaxed text-muted">
          <p className="font-mono uppercase tracking-[0.08em] text-ink">
            SUMBER: {coin.collector_value.source} (Pembaruan: {coin.collector_value.updated_at})
          </p>
          <p className="mt-1">{coin.collector_value.disclaimer}</p>
        </div>
      </SectionRow>

      {/* Blok 11: Grading & Perawatan */}
      <SectionRow
        id="perawatan"
        index="09"
        bracket="GRADING & RAWAT"
        headingLines={[
          { text: "#PANDUAN" },
          { text: "PERAWATAN", accent: true, indent: 1 },
        ]}
      >
        <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
          <div className="border border-line p-5">
            <BracketLabel variant="signal">CARA GRADING</BracketLabel>
            <ul className="mt-4 space-y-3 text-sm leading-relaxed">
              {coin.care.grading_tips.map((tip, idx) => (
                <li key={idx} className="border-b border-line pb-2 last:border-b-0">
                  {tip}
                </li>
              ))}
            </ul>
          </div>
          <div className="border border-line p-5">
            <BracketLabel>PENYIMPANAN</BracketLabel>
            <ul className="mt-4 space-y-3 text-sm leading-relaxed">
              {coin.care.storage_tips.map((tip, idx) => (
                <li key={idx} className="border-b border-line pb-2 last:border-b-0">
                  {tip}
                </li>
              ))}
            </ul>
          </div>
          <div className="border border-signal-strong/40 bg-ink p-5 text-paper">
            <BracketLabel variant="invert">LARANGAN</BracketLabel>
            <ul className="mt-4 space-y-3 text-sm leading-relaxed text-paper/85">
              {coin.care.donts.map((tip, idx) => (
                <li key={idx} className="border-b border-paper/15 pb-2 last:border-b-0">
                  {tip}
                </li>
              ))}
            </ul>
          </div>
        </div>
      </SectionRow>

      {/* Blok 12: Fakta Menarik */}
      <SectionRow
        id="fakta"
        index="10"
        bracket="FAKTA UNIK"
        headingLines={[
          { text: "#FAKTA" },
          { text: "MENARIK", accent: true, indent: 1 },
        ]}
      >
        <ol className="space-y-4 border-t border-line pt-2">
          {coin.fun_facts.map((fact, idx) => (
            <li
              key={idx}
              className="flex items-start gap-4 border-b border-line pb-4"
            >
              <span className="font-display text-2xl font-black text-signal">
                0{idx + 1}
              </span>
              <p className="pt-1 text-base leading-relaxed text-ink">{fact}</p>
            </li>
          ))}
        </ol>
      </SectionRow>

      {/* Blok 13: Koin yang Mirip */}
      <SectionRow
        id="mirip"
        index="11"
        bracket="PEMBANDING"
        headingLines={[
          { text: "#KOIN_YANG" },
          { text: "SERING_TERTUKAR", accent: true, indent: 1 },
        ]}
      >
        <div className="space-y-4">
          {coin.similar_coins.map((sim) => (
            <div
              key={sim.slug}
              className="flex flex-col justify-between gap-4 border border-line p-5 sm:flex-row sm:items-center"
            >
              <div className="max-w-xl">
                <span className="font-mono text-[11px] font-bold uppercase tracking-[0.14em] text-signal-strong">
                  SERING TERTUKAR DENGAN: {sim.slug.replace(/-/g, " ").toUpperCase()}
                </span>
                <p className="mt-2 text-sm leading-relaxed text-ink">
                  {sim.how_to_differ}
                </p>
              </div>
              <PillButton to={`/katalog/${sim.slug}`}>LIHAT DETAIL</PillButton>
            </div>
          ))}
        </div>
      </SectionRow>

      {/* Blok 15: Referensi */}
      <SectionRow
        id="referensi"
        index="12"
        bracket="REFERENSI"
        headingLines={[
          { text: "#SUMBER" },
          { text: "RUJUKAN", accent: true, indent: 1 },
        ]}
      >
        <ul className="space-y-3 border-t border-line pt-2">
          {coin.references.map((ref, idx) => (
            <li
              key={idx}
              className="flex flex-col justify-between gap-2 border-b border-line pb-3 sm:flex-row sm:items-center"
            >
              <span className="text-sm font-medium text-ink">{ref.title}</span>
              {ref.url && (
                <a
                  href={ref.url}
                  target="_blank"
                  rel="noreferrer"
                  className="font-mono text-[11px] uppercase tracking-[0.12em] text-signal-strong underline underline-offset-4"
                >
                  SUMBER ({ref.accessed_at || "WEB"})
                </a>
              )}
            </li>
          ))}
        </ul>
        <p className="mt-4 font-mono text-[11px] uppercase tracking-[0.1em] text-muted">
          VERIFIKASI DATA:{" "}
          {coin.verification.verified
            ? `TERVERIFIKASI (${coin.verification.verified_by} - ${coin.verification.verified_at})`
            : "BELUM TERVERIFIKASI"}
        </p>
        <div className="mt-6">
          <Link
            to="/katalog"
            className="font-mono text-[11px] font-bold uppercase tracking-[0.14em] text-ink underline underline-offset-4 hover:text-signal-strong"
          >
            KEMBALI KE KATALOG KOIN
          </Link>
        </div>
      </SectionRow>
    </div>
  );
}
