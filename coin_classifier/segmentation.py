"""
Segmentasi koin tahan-vignette & deteksi objek bulat menyerupai koin.

Mengatasi kegagalan Otsu global pada latar kertas putih dengan pencahayaan
tidak merata (vignette), mendukung hasil crop rapat dari pengguna, sekaligus
menolak citra acak yang bukan koin.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from coin_classifier.config import ExtractorConfig
from coin_classifier.exceptions import NotACoinError


class CoinSegmenter:
    """Membuat dan memvalidasi binary mask koin berbentuk bulat."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config

    def segment(self, image_bgr: np.ndarray) -> np.ndarray:
        """Hasilkan mask koin yang sudah tervalidasi bentuk & kontrasnya.

        Mendukung foto full-frame maupun hasil crop rapat tepat di tepi koin.

        Raises:
            NotACoinError: Tidak ada kontur bulat menyerupai koin.
        """
        mask, _ = self.segment_with_info(image_bgr)
        return mask

    def segment_with_info(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Hasilkan ``(mask, is_closeup)`` yang sudah tervalidasi bentuk & kontrasnya.

        Raises:
            NotACoinError: Tidak ada kontur bulat menyerupai koin.
        """
        h, w = image_bgr.shape[:2]
        mask = self._segment_single(image_bgr, allow_border_touch=False)
        if mask is not None:
            ratio = np.count_nonzero(mask) / float(max(1, h * w))
            if ratio <= 0.42:
                return self._refine_bimetal_mask(image_bgr, mask)

        # Jalur padding tepi untuk hasil crop dekat / rapat agar estimasi latar bersih
        cs = max(4, int(min(h, w) * 0.08))
        corners = np.concatenate([
            image_bgr[:cs, :cs].reshape(-1, 3),
            image_bgr[:cs, -cs:].reshape(-1, 3),
            image_bgr[-cs:, :cs].reshape(-1, 3),
            image_bgr[-cs:, -cs:].reshape(-1, 3),
        ], axis=0)
        bg_bgr = tuple(int(v) for v in np.median(corners, axis=0))
        pad = int(max(h, w) * 0.25)
        padded = cv2.copyMakeBorder(
            image_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg_bgr
        )

        mask_padded = self._segment_single(padded, allow_border_touch=True)
        if mask_padded is not None:
            cropped_mask = mask_padded[pad:pad + h, pad:pad + w]
            if np.count_nonzero(cropped_mask) >= int(h * w * self.config.min_area_ratio):
                return self._refine_bimetal_mask(image_bgr, cropped_mask)

        if mask is not None:
            return self._refine_bimetal_mask(image_bgr, mask)

        hough_mask = self._segment_hough_circle(image_bgr)
        if hough_mask is not None:
            return self._refine_bimetal_mask(image_bgr, hough_mask)

        closeup_mask = self._try_closeup_coin_mask(image_bgr)
        if closeup_mask is not None:
            return closeup_mask, True

        raise NotACoinError(
            "Peringatan: Foto yang diunggah terdeteksi bukan uang koin "
            "(tidak ditemukan objek bulat menyerupai uang koin)."
        )

    def _refine_bimetal_mask(
        self, image_bgr: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, bool]:
        """Ekspansi cincin luar perak pada koin dwi-logam (1000 Kelapa Sawit) bila kontur awal hanya menangkap inti emas."""
        h, w = image_bgr.shape[:2]
        min_s = min(h, w)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return mask, False
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), r_core = cv2.minEnclosingCircle(c)
        if r_core < 20:
            return mask, False

        yy, xx = np.ogrid[:h, :w]
        dist = np.hypot(xx - cx, yy - cy)
        core_m = (dist <= 0.88 * r_core) & (mask > 0)
        ring_m = (dist >= 1.04 * r_core) & (dist <= 1.36 * r_core)
        if np.count_nonzero(core_m) < 100 or np.count_nonzero(ring_m) < 60:
            return mask, False

        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        s_core = float(hsv[:, :, 1][core_m].mean())
        s_ring = float(hsv[:, :, 1][ring_m].mean())
        v_ring = float(hsv[:, :, 2][ring_m].mean())
        if s_core < 52.0 or s_ring > 52.0 or (s_core - s_ring) < 22.0 or v_ring < 65.0:
            return mask, False

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.magnitude(gx, gy)
        ring_p90 = float(np.percentile(gmag[ring_m], 90))
        if ring_p90 < 24.0:
            return mask, False

        if (2.0 * r_core) <= 0.82 * min_s:
            angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            cos_a, sin_a = np.cos(angles), np.sin(angles)
            best_r: Optional[float] = None
            best_score = 0.0
            for mult in np.linspace(1.36, 1.54, 10):
                rc = float(r_core * mult)
                hits, valid, rg_sum = 0, 0, 0.0
                for ca, sa in zip(cos_a, sin_a):
                    px_i, py_i = int(round(cx + rc * ca)), int(round(cy + rc * sa))
                    if 2 <= px_i < w - 2 and 2 <= py_i < h - 2:
                        valid += 1
                        best_rg = 0.0
                        for dr in (-2, 0, 2):
                            qx = int(np.clip(round(cx + (rc + dr) * ca), 0, w - 1))
                            qy = int(np.clip(round(cy + (rc + dr) * sa), 0, h - 1))
                            rg = abs(float(gx[qy, qx]) * ca + float(gy[qy, qx]) * sa)
                            if rg > best_rg:
                                best_rg = rg
                        rg_sum += best_rg
                        if best_rg >= 16.0:
                            hits += 1
                if valid >= 18 and (hits / float(valid)) >= 0.55:
                    sc = (hits / float(valid)) * (rg_sum / float(valid))
                    if sc > best_score:
                        best_score = sc
                        best_r = rc
            if best_r is None and (0.60 * min_s <= 2.0 * r_core <= 0.76 * min_s) and ring_p90 >= 32.0:
                best_r = float(min(min_s * 0.49, r_core * 1.44))
            if best_r is not None:
                new_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.circle(new_mask, (int(round(cx)), int(round(cy))), int(round(best_r)), 255, -1)
                return new_mask, False

        if (2.0 * r_core) > 0.82 * min_s and (2.0 * r_core * 1.40) > 1.08 * min_s and ring_p90 >= 32.0:
            cu_mask = self._try_closeup_coin_mask(image_bgr)
            if cu_mask is not None:
                return cu_mask, True

        return mask, False

    def _segment_hough_circle(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Fallback berbasis HoughCircles + dukungan gradien tepi radial untuk foto berbayang."""
        h, w = image_bgr.shape[:2]
        min_s = min(h, w)
        if min_s < 64:
            return None

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

        min_r = max(20, int(min_s * 0.09))
        max_r = int(min_s * 0.49)
        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(30, min_s // 3),
            param1=90,
            param2=38,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is None:
            return None

        angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        cos_a, sin_a = np.cos(angles), np.sin(angles)
        hsv_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        orb = cv2.ORB_create(
            nfeatures=self.config.orb_nfeatures,
            scaleFactor=self.config.orb_scale_factor,
            nlevels=self.config.orb_nlevels,
            edgeThreshold=self.config.orb_edge_threshold,
            patchSize=self.config.orb_patch_size,
        )
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=tuple(self.config.clahe_tile_grid),
        )

        best_mask: Optional[np.ndarray] = None
        best_rim = 0.0
        for cx, cy, r in circles[0][:6]:
            max_clip = max(8.0, 0.25 * float(r))
            if (
                cx - r < -max_clip
                or cy - r < -max_clip
                or cx + r > w + max_clip
                or cy + r > h + max_clip
            ):
                continue
            area_r = (np.pi * r * r) / float(h * w)
            if area_r < self.config.min_area_ratio or area_r > self.config.max_area_ratio:
                continue

            hits = 0
            valid_pts = 0
            for ca, sa in zip(cos_a, sin_a):
                px_i, py_i = int(round(cx + r * ca)), int(round(cy + r * sa))
                if 2 <= px_i < w - 2 and 2 <= py_i < h - 2:
                    valid_pts += 1
                    best_rg = 0.0
                    for dr in (-2, 0, 2):
                        qx = int(np.clip(round(cx + (r + dr) * ca), 0, w - 1))
                        qy = int(np.clip(round(cy + (r + dr) * sa), 0, h - 1))
                        rg = abs(float(gx[qy, qx]) * ca + float(gy[qy, qx]) * sa)
                        if rg > best_rg:
                            best_rg = rg
                    if best_rg >= 22.0:
                        hits += 1

            if valid_pts < 18:
                continue
            rim_support = hits / float(valid_pts)
            if rim_support < 0.70:
                continue

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (int(round(cx)), int(round(cy))), int(round(r)), 255, -1)

            # Tolak lingkaran dalam pada foto close-up (luar lingkaran masih penuh relief logam)
            grad_mag = cv2.magnitude(gx, gy)
            dil = cv2.dilate(mask, np.ones((9, 9), np.uint8))
            ero = cv2.erode(mask, np.ones((7, 7), np.uint8))
            if np.any(ero > 0) and np.any(dil == 0):
                in_g = float(grad_mag[ero > 0].mean())
                out_g = float(grad_mag[dil == 0].mean())
                if (out_g / (in_g + 1e-6)) > 0.45:
                    continue
            px_hsv = hsv_img[mask > 0].astype(np.float64)
            if px_hsv.size == 0:
                continue
            theta = np.deg2rad(px_hsv[:, 0] * 2.0)
            h_mean = float((np.rad2deg(np.arctan2(np.sin(theta).mean(), np.cos(theta).mean())) % 360.0) / 2.0)
            s_m, s_sd = float(px_hsv[:, 1].mean()), float(px_hsv[:, 1].std())
            if s_m > 195.0 or s_sd > 55.0:
                continue
            if s_m > 52.0 and not (11.0 <= h_mean <= 36.0):
                continue

            x0, y0, bw, bh = cv2.boundingRect(mask)
            c256 = cv2.resize(image_bgr[y0:y0 + bh, x0:x0 + bw], (256, 256), interpolation=cv2.INTER_AREA)
            m256 = cv2.resize(mask[y0:y0 + bh, x0:x0 + bw], (256, 256), interpolation=cv2.INTER_NEAREST)
            g256 = clahe.apply(cv2.cvtColor(c256, cv2.COLOR_BGR2GRAY))
            kps, _ = orb.detectAndCompute(g256, m256)
            if not kps or len(kps) < 80:
                continue

            if rim_support > best_rim:
                best_rim = rim_support
                best_mask = mask

        return best_mask

    def _try_closeup_coin_mask(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Fallback khusus foto crop koin sangat dekat atau crop persegi panjang.

        Hanya menerima objek logam homogen dengan relief tekstur merata di 4 kuadran,
        sehingga selfie, wajah, tangkapan layar, atau benda non-koin tetap ditolak.
        """
        h, w = image_bgr.shape[:2]
        min_s, max_s = min(h, w), max(h, w)
        if min_s < 64 or (min_s / float(max_s)) < 0.35:
            return None

        if (min_s / float(max_s)) < 0.82:
            offsets = np.unique(np.linspace(0, max_s - min_s, 9).astype(int))
            windows = [(0, int(off)) if h > w else (int(off), 0) for off in offsets]
        else:
            windows = [((w - min_s) // 2, (h - min_s) // 2)]

        yy_w, xx_w = np.ogrid[:min_s, :min_s]
        c_half = (min_s - 1) / 2.0
        core_mask = np.hypot(xx_w - c_half, yy_w - c_half) <= (0.44 * min_s)

        y2, x2 = np.ogrid[:256, :256]
        m256 = ((np.hypot(x2 - 127.5, y2 - 127.5) <= 116.0) * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=tuple(self.config.clahe_tile_grid),
        )
        orb = cv2.ORB_create(
            nfeatures=self.config.orb_nfeatures,
            scaleFactor=self.config.orb_scale_factor,
            nlevels=self.config.orb_nlevels,
            edgeThreshold=self.config.orb_edge_threshold,
            patchSize=self.config.orb_patch_size,
        )

        best_win: Optional[Tuple[int, int]] = None
        best_score = -1e9

        for wx0, wy0 in windows:
            win = image_bgr[wy0:wy0 + min_s, wx0:wx0 + min_s]
            hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
            px = hsv[core_mask].astype(np.float64)
            if px.size == 0:
                continue

            gray_w = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
            gx_w = cv2.Sobel(gray_w, cv2.CV_32F, 1, 0, ksize=3)
            gy_w = cv2.Sobel(gray_w, cv2.CV_32F, 0, 1, ksize=3)
            grad_core = cv2.magnitude(gx_w, gy_w)[core_mask]

            theta = np.deg2rad(px[:, 0] * 2.0)
            sin_m, cos_m = float(np.sin(theta).mean()), float(np.cos(theta).mean())
            h_mean = float((np.rad2deg(np.arctan2(sin_m, cos_m)) % 360.0) / 2.0)
            r_vec = float(np.clip(np.hypot(sin_m, cos_m), 1e-9, 1.0))
            h_std = float(np.rad2deg(np.sqrt(-2.0 * np.log(r_vec))) / 2.0)

            s_mean, s_std = float(px[:, 1].mean()), float(px[:, 1].std())
            v_vals = px[:, 2]

            # 1. Tolak UI digital / kertas putih datar & gambar datar sintetis
            flat_ui_frac = float(np.mean((px[:, 1] < 10.0) & (v_vals > 210.0) & (grad_core < 3.0)))
            if flat_ui_frac > 0.28:
                continue
            if s_mean < 1.0 and s_std < 1.0:
                continue
            # 2. Tolak warna ekstrem non-logam
            if s_mean > 215.0 or s_std > 56.0:
                continue
            if s_mean > 52.0 and (not (11.0 <= h_mean <= 36.0) or h_std > 18.0):
                continue
            # 3. Tolak citra bimodal (objek/rambut gelap pada latar dinding terang)
            if float(np.mean(v_vals < 45)) > 0.16:
                continue
            if float(np.mean(v_vals < 65)) > 0.12 and float(np.mean(v_vals > 235)) > 0.15:
                continue

            # 4. Pastikan ukiran/relief terdeteksi merata pada keempat kuadran
            c256 = cv2.resize(win, (256, 256), interpolation=cv2.INTER_AREA)
            v256 = cv2.cvtColor(c256, cv2.COLOR_BGR2HSV)[:, :, 2]
            v_in = v256[m256 > 0]
            p2, p98 = np.percentile(v_in, [2.0, 98.0])
            span = float(p98 - p2)
            if span < 90.0:
                v_f = (v256.astype(np.float32) - p2) * (155.0 / max(span, 8.0)) + 45.0
                v256 = np.clip(v_f, 0, 255).astype(np.uint8)
                med_v = int(np.median(v256[m256 > 0]))
                v256 = np.where(m256 > 0, v256, med_v).astype(np.uint8)
            g256 = clahe.apply(v256)
            kps, _ = orb.detectAndCompute(g256, m256)
            if not kps or len(kps) < 95:
                continue

            q_counts = [0, 0, 0, 0]
            for kp in kps:
                q_idx = (0 if kp.pt[0] < 128.0 else 1) + (0 if kp.pt[1] < 128.0 else 2)
                q_counts[q_idx] += 1
            if min(q_counts) < 10:
                continue

            sc = s_mean - 1.2 * s_std - 200.0 * float(np.mean(v_vals < 55)) + 0.15 * len(kps)
            if sc > best_score:
                best_score = sc
                best_win = (wx0, wy0)

        if best_win is None:
            return None

        wx0, wy0 = best_win
        yy, xx = np.ogrid[:h, :w]
        cx, cy = wx0 + (min_s - 1) / 2.0, wy0 + (min_s - 1) / 2.0
        return ((np.hypot(xx - cx, yy - cy) <= 0.46 * min_s) * 255).astype(np.uint8)

    def _segment_single(
        self, image_bgr: np.ndarray, allow_border_touch: bool = False
    ) -> Optional[np.ndarray]:
        """Coba deteksi kontur koin bulat pada satu citra tanpa padding tambahan."""
        h, w = image_bgr.shape[:2]
        min_side = min(h, w)
        cfg = self.config

        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        small = cv2.resize(
            lab,
            (max(16, w // 4), max(16, h // 4)),
            interpolation=cv2.INTER_AREA,
        )
        sigma = max(7, int(min(small.shape[:2]) * 0.22))
        bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma, sigmaY=sigma)
        bg_lab = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        diff = np.linalg.norm(lab - bg_lab, axis=2)

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)

        # Tolak langsung gambar kosong / datar tanpa kontras objek
        if (
            float(np.percentile(diff, 98) - np.percentile(diff, 50)) < 6.0
            and float(np.percentile(grad, 98)) < 25.0
        ):
            raise NotACoinError(
                "Peringatan: Foto bukan uang koin (gambar kosong atau tidak memiliki kontras objek)."
            )

        diff_n = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        grad_n = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX)
        sal = np.clip(0.65 * diff_n + 0.35 * grad_n, 0, 255).astype(np.uint8)
        sal = cv2.GaussianBlur(sal, (5, 5), 0)

        bs = max(2, int(min_side * 0.04))
        border_ab = np.concatenate([
            lab[:bs, :, 1:3].reshape(-1, 2),
            lab[-bs:, :, 1:3].reshape(-1, 2),
            lab[:, :bs, 1:3].reshape(-1, 2),
            lab[:, -bs:, 1:3].reshape(-1, 2),
        ], axis=0)
        med_ab = np.median(border_ab, axis=0)
        ab_diff = cv2.GaussianBlur(np.linalg.norm(lab[:, :, 1:3] - med_ab, axis=2), (5, 5), 0)

        ksize = max(5, int(min_side * cfg.morph_kernel_ratio) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

        otsu_closeup = self._closeup_otsu_mask(gray_blur)
        cand_list = [sal, diff_n.astype(np.uint8)]
        if float(np.percentile(ab_diff, 98) - np.percentile(ab_diff, 50)) >= 6.0:
            cand_list.append(
                cv2.normalize(ab_diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            )
        cand_list.append(grad_n.astype(np.uint8))
        candidates = tuple(cand_list)

        best_contour = self._find_best_coin_contour(
            candidates, kernel, h, w, allow_border_touch=allow_border_touch
        )
        if best_contour is None:
            best_contour = self._best_contour_from_binary(
                otsu_closeup, kernel, h, w, allow_border_touch=allow_border_touch
            )

        if best_contour is None:
            return None

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [best_contour], -1, color=255, thickness=cv2.FILLED)
        return mask

    def _closeup_otsu_mask(self, gray_blur: np.ndarray) -> np.ndarray:
        _, binary = cv2.threshold(
            gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        h, w = binary.shape
        s = max(1, int(min(h, w) * self.config.border_strip_ratio))
        border = np.concatenate([
            binary[:s, :].ravel(),
            binary[-s:, :].ravel(),
            binary[:, :s].ravel(),
            binary[:, -s:].ravel(),
        ])
        if np.mean(border == 255) > 0.5:
            return cv2.bitwise_not(binary)
        return binary

    def _find_best_coin_contour(
        self,
        sources: Tuple[np.ndarray, ...],
        kernel: np.ndarray,
        h: int,
        w: int,
        allow_border_touch: bool = False,
    ) -> Optional[np.ndarray]:
        for src in sources:
            _, th = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contour = self._best_contour_from_binary(
                th, kernel, h, w, allow_border_touch=allow_border_touch
            )
            if contour is not None:
                return contour
        return None

    def _best_contour_from_binary(
        self,
        binary: np.ndarray,
        kernel: np.ndarray,
        h: int,
        w: int,
        allow_border_touch: bool = False,
    ) -> Optional[np.ndarray]:
        cfg = self.config
        th = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_score = -1.0
        best_contour: Optional[np.ndarray] = None
        img_area = float(h * w)

        for c in contours:
            area = cv2.contourArea(c)
            ratio = area / img_area
            if ratio < cfg.min_area_ratio or ratio > cfg.max_area_ratio:
                continue

            perim = cv2.arcLength(c, True)
            if perim <= 0:
                continue

            circ = (4.0 * np.pi * area) / (perim * perim)
            (_, _), radius = cv2.minEnclosingCircle(c)
            cfill = area / (np.pi * radius * radius + 1e-6)
            hull_area = cv2.contourArea(cv2.convexHull(c))
            solid = area / (hull_area + 1e-6)
            x, y, bw, bh = cv2.boundingRect(c)
            aspect = min(bw, bh) / float(max(bw, bh))

            # Tolak kontur yang menempel tepi pada crop rapat agar jalur padding tepi aktif
            if (
                not allow_border_touch
                and (x <= 8 or y <= 8 or (x + bw) >= (w - 8) or (y + bh) >= (h - 8))
                and ratio > 0.42
            ):
                continue

            efill = 0.0
            if len(c) >= 5:
                _, (ma, MA), _ = cv2.fitEllipse(c)
                if ma > 2.0 and MA > 2.0:
                    efill = area / ((np.pi / 4.0) * ma * MA + 1e-6)

            is_round_coin = (
                circ >= cfg.min_circularity
                and cfill >= cfg.min_circle_fill
                and solid >= cfg.min_solidity
                and aspect >= cfg.min_aspect_ratio
            )
            is_tilted_coin = (
                0.62 <= aspect < cfg.min_aspect_ratio
                and 0.91 <= efill <= 1.05
                and solid >= 0.93
                and circ >= 0.56
            )
            if is_round_coin or is_tilted_coin:
                score = (efill if is_tilted_coin else cfill) * solid * circ
                if score > best_score:
                    best_score = score
                    best_contour = c

        return best_contour
