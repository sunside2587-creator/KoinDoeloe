import { BrowserRouter, Route, Routes } from "react-router-dom";
import { PageShell } from "@/components/layout/PageShell";
import { HomePage } from "@/pages/HomePage";
import { IdentifyPage } from "@/pages/IdentifyPage";
import { CatalogPage } from "@/pages/CatalogPage";
import { CoinDetailPage } from "@/pages/CoinDetailPage";
import { MethodologyPage } from "@/pages/MethodologyPage";
import { HistoryPage } from "@/pages/HistoryPage";
import { NotFoundPage } from "@/pages/NotFoundPage";

export function App() {
  return (
    <BrowserRouter>
      <PageShell>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/identifikasi" element={<IdentifyPage />} />
          <Route path="/katalog" element={<CatalogPage />} />
          <Route path="/katalog/:slug" element={<CoinDetailPage />} />
          <Route path="/metodologi" element={<MethodologyPage />} />
          <Route path="/riwayat" element={<HistoryPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </PageShell>
    </BrowserRouter>
  );
}
