"""
Preprocessing: segmentasi -> crop bounding box 1:1 -> resize -> CLAHE (V channel).
Mendukung resolusi 128x128 (HSV & GLCM) dan 256x256 (ORB), serta augmentasi train.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from coin_classifier.config import ExtractorConfig
from coin_classifier.exceptions import SegmentationError
from coin_classifier.segmentation import CoinSegmenter


@dataclass(frozen=True)
class PreprocessedCoin:
    """Hasil preprocessing satu citra."""

    bgr: np.ndarray        # citra koin ter-crop target_size (sebelum CLAHE)
    hsv: np.ndarray        # HSV target_size dengan CLAHE pada channel V
    gray: np.ndarray       # grayscale target_size ter-CLAHE (untuk GLCM)
    mask: np.ndarray       # binary mask 0/255 target_size
    gray_orb: np.ndarray   # grayscale orb_size ter-CLAHE (untuk ORB)
    mask_orb: np.ndarray   # binary mask 0/255 orb_size
    bgr_orb: Optional[np.ndarray] = None  # citra koin ter-crop orb_size sebelum CLAHE


class ImagePreprocessor:
    """Menjalankan seluruh tahap preprocessing PRD Tahap 1."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config
        self.segmenter = CoinSegmenter(config)
        self._clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=tuple(config.clahe_tile_grid),
        )

    def run(self, image_bgr: np.ndarray) -> PreprocessedCoin:
        """Preprocessing lengkap.

        Raises:
            SegmentationError: Bila segmentasi gagal.
        """
        coin, _, _ = self.run_with_info(image_bgr)
        return coin

    def run_with_mask(self, image_bgr: np.ndarray) -> Tuple[PreprocessedCoin, np.ndarray]:
        """Preprocessing lengkap sekaligus mengembalikan mask citra penuh."""
        coin, mask_full, _ = self.run_with_info(image_bgr)
        return coin, mask_full

    def run_with_info(
        self, image_bgr: np.ndarray
    ) -> Tuple[PreprocessedCoin, np.ndarray, bool]:
        """Preprocessing lengkap sekaligus mengembalikan ``(coin, mask_full, is_closeup)``."""
        mask_full, is_closeup = self.segmenter.segment_with_info(image_bgr)
        image_wb = image_bgr if is_closeup else self.apply_white_balance(image_bgr, mask_full)
        crop_square, mask_square = self._crop_square(image_wb, mask_full)
        if not is_closeup and max(crop_square.shape[:2]) > 220:
            c_sz = self.config.canonical_crop_size
            crop_square, mask_square = self._resize_pair(crop_square, mask_square, (c_sz, c_sz))

        # Normalisasi kanonik ke 256x256 terlebih dahulu agar skala fitur konsisten
        # baik untuk foto full-frame maupun hasil crop rapat dari pengguna.
        crop_orb, mask_orb = self._resize_pair(crop_square, mask_square, self.config.orb_size)
        crop_orb = self.apply_adaptive_deblur(crop_orb, mask_orb)
        hsv_orb = self.apply_smart_clahe(crop_orb, mask_orb)
        gray_orb = cv2.cvtColor(cv2.cvtColor(hsv_orb, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)

        crop, mask = self._resize_pair(crop_orb, mask_orb, self.config.target_size)
        hsv = self.apply_smart_clahe(crop, mask)
        gray = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)

        coin = PreprocessedCoin(
            bgr=crop,
            hsv=hsv,
            gray=gray,
            mask=mask,
            gray_orb=gray_orb,
            mask_orb=mask_orb,
            bgr_orb=crop_orb,
        )
        return coin, mask_full, is_closeup

    def run_closeup_square(
        self, sq_bgr: np.ndarray
    ) -> Tuple[PreprocessedCoin, np.ndarray]:
        """Preprocessing khusus jendela persegi close-up tanpa mengulang segmentasi."""
        h, w = sq_bgr.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        radius = 0.47 * min(h, w)
        mask_sq = (
            (np.hypot(xx - (w - 1) / 2.0, yy - (h - 1) / 2.0) <= radius) * 255
        ).astype(np.uint8)

        crop_orb, mask_orb = self._resize_pair(sq_bgr, mask_sq, self.config.orb_size)
        crop_orb = self.apply_adaptive_deblur(crop_orb, mask_orb)
        hsv_orb = self.apply_smart_clahe(crop_orb, mask_orb)
        gray_orb = cv2.cvtColor(cv2.cvtColor(hsv_orb, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)

        crop, mask = self._resize_pair(crop_orb, mask_orb, self.config.target_size)
        hsv = self.apply_smart_clahe(crop, mask)
        gray = cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)

        coin = PreprocessedCoin(
            bgr=crop,
            hsv=hsv,
            gray=gray,
            mask=mask,
            gray_orb=gray_orb,
            mask_orb=mask_orb,
            bgr_orb=crop_orb,
        )
        return coin, mask_sq

    def apply_adaptive_deblur(
        self, crop_bgr: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """Restorasi ketajaman otomatis (multi-scale unsharp masking) khusus untuk citra buram."""
        ero = cv2.erode(mask, np.ones((9, 9), np.uint8))
        m_in = ero > 0 if np.any(ero > 0) else mask > 0
        g_raw = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        lv = float(cv2.Laplacian(g_raw, cv2.CV_64F)[m_in].var()) if np.any(m_in) else 250.0
        if lv >= 145.0:
            return crop_bgr

        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        v = hsv[:, :, 2]
        gain = float(np.clip(14.5 / np.sqrt(max(lv, 1.5)) - 0.9, 0.4, 3.5))
        b_fine = cv2.GaussianBlur(v, (0, 0), sigmaX=1.6, sigmaY=1.6)
        b_med = cv2.GaussianBlur(v, (0, 0), sigmaX=3.4, sigmaY=3.4)
        v_sharp = v + gain * (0.55 * (v - b_fine) + 0.45 * (v - b_med))
        if lv < 18.0:
            v_s1 = np.clip(v_sharp, 0, 255)
            b2 = cv2.GaussianBlur(v_s1, (0, 0), sigmaX=2.0, sigmaY=2.0)
            v_sharp = v_s1 + 0.55 * gain * (v_s1 - b2)
        hsv[:, :, 2] = np.clip(v_sharp, 0, 255)

        if np.any(ero > 0):
            s_in_med = float(np.median(hsv[:, :, 1][ero > 0]))
            rim_bleed = (mask > 0) & (ero == 0)
            hsv[:, :, 1] = np.where(
                rim_bleed & (hsv[:, :, 1] < s_in_med * 0.85),
                s_in_med,
                hsv[:, :, 1],
            )
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def apply_white_balance(
        self, image_bgr: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """Koreksi warna latar (background-referenced white balance) bila latar memiliki cast warna."""
        bg = image_bgr[mask == 0]
        if bg.shape[0] < 64:
            h, w = image_bgr.shape[:2]
            s = max(2, int(min(h, w) * 0.05))
            bg = np.concatenate([
                image_bgr[:s, :].reshape(-1, 3),
                image_bgr[-s:, :].reshape(-1, 3),
                image_bgr[:, :s].reshape(-1, 3),
                image_bgr[:, -s:].reshape(-1, 3),
            ], axis=0)
        bg_hsv = cv2.cvtColor(bg.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
        bg_s = float(np.mean(bg_hsv[:, 1]))
        bg_v = float(np.mean(bg_hsv[:, 2]))
        if not (
            self.config.white_balance_min_bg_s < bg_s <= self.config.white_balance_max_bg_s
            and bg_v >= self.config.white_balance_min_bg_v
        ):
            return image_bgr

        bg_f = bg.astype(np.float32)
        lum = 0.114 * bg_f[:, 0] + 0.587 * bg_f[:, 1] + 0.299 * bg_f[:, 2]
        bright = bg_f[lum >= np.percentile(lum, 35.0)]
        if bright.shape[0] < 16:
            bright = bg_f
        ch_med = np.median(bright, axis=0)
        gray_ref = float(np.mean(ch_med))
        if gray_ref < 25.0:
            return image_bgr

        raw_gain = gray_ref / np.maximum(ch_med, 15.0)
        alpha = self.config.white_balance_alpha
        gain = np.clip(1.0 + alpha * (raw_gain - 1.0), 0.80, 1.24).astype(np.float32)
        return np.clip(
            image_bgr.astype(np.float32) * gain.reshape(1, 1, 3), 0, 255
        ).astype(np.uint8)

    @staticmethod
    def _crop_square(
        image_bgr: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Potong koin berdasarkan bounding box mask lalu rektifikasi/pad ke rasio 1:1."""
        x, y, w, h = cv2.boundingRect(mask)
        roi_img = image_bgr[y:y + h, x:x + w]
        roi_mask = mask[y:y + h, x:x + w]
        side = max(w, h)
        if w == h:
            return roi_img, roi_mask

        aspect = min(w, h) / float(side)
        efill_box = np.count_nonzero(roi_mask) / ((np.pi / 4.0) * w * h + 1e-6)
        if 0.62 <= aspect < 0.92 and 0.72 <= efill_box <= 1.05:
            sq_img = cv2.resize(roi_img, (side, side), interpolation=cv2.INTER_LINEAR)
            sq_mask = cv2.resize(roi_mask, (side, side), interpolation=cv2.INTER_NEAREST)
            return sq_img, np.where(sq_mask > 127, 255, 0).astype(np.uint8)

        bg_pixels = roi_img[roi_mask == 0]
        if bg_pixels.size > 0:
            bg_fill = np.median(bg_pixels, axis=0).astype(image_bgr.dtype)
        else:
            bg_fill = np.median(roi_img.reshape(-1, 3), axis=0).astype(image_bgr.dtype)

        sq_img = np.broadcast_to(bg_fill, (side, side, 3)).copy()
        sq_mask = np.zeros((side, side), dtype=mask.dtype)
        ox = (side - w) // 2
        oy = (side - h) // 2
        sq_img[oy:oy + h, ox:ox + w] = roi_img
        sq_mask[oy:oy + h, ox:ox + w] = roi_mask
        return sq_img, sq_mask

    @staticmethod
    def _resize_pair(
        crop_bgr: np.ndarray,
        mask: np.ndarray,
        size: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resize citra dan mask ke ``size``."""
        target = tuple(size)
        resized_img = cv2.resize(crop_bgr, target, interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(mask, target, interpolation=cv2.INTER_NEAREST)
        resized_mask = np.where(resized_mask > 127, 255, 0).astype(np.uint8)
        if not resized_mask.any():
            raise SegmentationError("Gagal Segmentasi: mask kosong setelah resize.")
        return resized_img, resized_mask

    def apply_clahe(self, image_bgr: np.ndarray) -> np.ndarray:
        """BGR -> HSV, CLAHE HANYA pada channel V.

        H & S tidak disentuh agar informasi material/oksidasi tetap asli;
        hanya kecerahan (glare logam) yang diratakan.
        """
        h, s, v = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV))
        return cv2.merge([h, s, self._clahe.apply(v)])

    def apply_smart_clahe(
        self, image_bgr: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """CLAHE adaptif dengan normalisasi luminance & gamma kanonik agar tahan beda eksposur."""
        h, s, v = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV))
        if mask is not None and np.any(mask > 0):
            vals = v[mask > 0].astype(np.float32)
            p2, p50, p98 = np.percentile(vals, [2.0, 50.0, 98.0])
            span = float(max(p98 - p2, 8.0))
            v_norm = np.clip((v.astype(np.float32) - p2) / span, 0.0, 1.0)
            med_norm = float(np.clip((p50 - p2) / span, 0.15, 0.85))
            gamma = float(np.clip(np.log(0.52) / np.log(med_norm), 0.65, 1.55))
            v = np.clip(np.power(v_norm, gamma) * 185.0 + 35.0, 0, 255).astype(np.uint8)
            med = int(np.median(v[mask > 0]))
            v = np.where(mask > 0, v, med).astype(np.uint8)
        return cv2.merge([h, s, self._clahe.apply(v)])

    def augment_coin(
        self,
        coin: PreprocessedCoin,
        angle_deg: float = 0.0,
        brightness: float = 1.0,
        zoom: float = 1.0,
    ) -> PreprocessedCoin:
        """Augmentasi data latih berbasis rotasi kardinal eksak bebas artefak sudut hitam."""
        rot_map = {
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        }
        rot_key = int(round(angle_deg)) % 360
        rot_code = rot_map.get(rot_key)

        if rot_code is not None:
            aug_bgr = cv2.rotate(coin.bgr, rot_code)
            aug_mask = cv2.rotate(coin.mask, rot_code)
            aug_gray_orb = cv2.rotate(coin.gray_orb, rot_code)
            aug_mask_orb = cv2.rotate(coin.mask_orb, rot_code)
            aug_bgr_orb = cv2.rotate(coin.bgr_orb, rot_code) if coin.bgr_orb is not None else None
        else:
            aug_bgr = coin.bgr.copy()
            aug_mask = coin.mask.copy()
            aug_gray_orb = coin.gray_orb.copy()
            aug_mask_orb = coin.mask_orb.copy()
            aug_bgr_orb = coin.bgr_orb.copy() if coin.bgr_orb is not None else None

        # Opsional penyesuaian kecerahan ringan sebelum CLAHE
        if abs(brightness - 1.0) > 1e-3:
            hsv_tmp = cv2.cvtColor(aug_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv_tmp[:, :, 2] = np.clip(hsv_tmp[:, :, 2] * brightness, 0, 255)
            aug_bgr = cv2.cvtColor(hsv_tmp.astype(np.uint8), cv2.COLOR_HSV2BGR)
            if aug_bgr_orb is not None:
                hsv_orb_tmp = cv2.cvtColor(aug_bgr_orb, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv_orb_tmp[:, :, 2] = np.clip(hsv_orb_tmp[:, :, 2] * brightness, 0, 255)
                aug_bgr_orb = cv2.cvtColor(hsv_orb_tmp.astype(np.uint8), cv2.COLOR_HSV2BGR)
            aug_gray_orb = np.clip(
                aug_gray_orb.astype(np.float32) * brightness, 0, 255
            ).astype(np.uint8)

        aug_hsv = self.apply_smart_clahe(aug_bgr, aug_mask)
        aug_gray = cv2.cvtColor(cv2.cvtColor(aug_hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)

        return PreprocessedCoin(
            bgr=aug_bgr,
            hsv=aug_hsv,
            gray=aug_gray,
            mask=aug_mask,
            gray_orb=aug_gray_orb,
            mask_orb=aug_mask_orb,
            bgr_orb=aug_bgr_orb,
        )
