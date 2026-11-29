"""
Ekstraktor fitur mask-aware (PRD v5.0 Tahap 3):

    - HSVFeatureExtractor   : 6D  (H/S/V mean & std)
    - GLCMFeatureExtractor  : 4D  (contrast, correlation, energy, homogeneity)
    - ORBFeatureExtractor   : descriptor ORB 256-bit di dalam mask koin
    - ORBBoVWEncoder        : Bag-of-Visual-Words histogram ternormalisasi L1
    - BlockWeightTransformer: penyeimbang kontribusi blok fitur sebelum KNN

ATURAN: semua statistik HANYA dihitung dari piksel di dalam mask koin.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from coin_classifier._sklearn import (
    BaseEstimator,
    ClassifierMixin,
    KNeighborsClassifier,
    MiniBatchKMeans,
    TransformerMixin,
)
from coin_classifier.config import GLCM_PROPERTIES, ExtractorConfig
from coin_classifier.exceptions import SegmentationError


class HSVFeatureExtractor:
    """Statistik HSV dari piksel koin saja."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config

    def extract(self, hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Vektor ``[H_mean, H_std, S_mean, S_std, V_mean, V_std]``.

        MASKING: ``hsv[mask > 0]`` -> array (N, 3) berisi piksel koin saja;
        background tidak pernah ikut dihitung.
        """
        pixels = hsv[mask > 0].astype(np.float64)
        if pixels.size == 0:
            raise SegmentationError("Gagal Segmentasi: mask tidak memiliki piksel.")

        h, s, v = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        if self.config.circular_hue:
            h_mean, h_std = circular_hue_stats(h)
        else:
            h_mean, h_std = float(h.mean()), float(h.std())

        return np.array([h_mean, h_std, s.mean(), s.std(), v.mean(), v.std()])


def circular_hue_stats(hue: np.ndarray) -> tuple[float, float]:
    """Mean & std sirkular untuk Hue OpenCV (0-179, 1 unit = 2 derajat)."""
    theta = np.deg2rad(hue.astype(np.float64) * 2.0)
    sin_m, cos_m = np.sin(theta).mean(), np.cos(theta).mean()

    mean_rad = np.arctan2(sin_m, cos_m) % (2 * np.pi)
    r = np.clip(np.hypot(sin_m, cos_m), 1e-12, 1.0)
    std_rad = np.sqrt(-2.0 * np.log(r))
    return float(np.rad2deg(mean_rad) / 2.0), float(np.rad2deg(std_rad) / 2.0)


class GLCMFeatureExtractor:
    """Fitur tekstur GLCM yang hanya menghitung pasangan piksel koin-koin."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config

    def extract(self, gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Vektor ``[contrast, correlation, energy, homogeneity]``.

        Tiap properti dihitung pada 4 sudut (0, 45, 90, 135 derajat), d=1,
        lalu DIRATA-RATA agar invarian terhadap rotasi koin.
        """
        glcm = self._masked_glcm(gray, mask)
        return np.array(
            [graycoprops(glcm, prop).mean() for prop in GLCM_PROPERTIES]
        )

    def _masked_glcm(self, gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """GLCM ternormalisasi yang bebas pengaruh background."""
        cfg = self.config
        levels = cfg.glcm_levels

        quantized = (gray.astype(np.uint16) * levels // 256).astype(np.uint8) + 1
        quantized[mask == 0] = 0

        glcm = graycomatrix(
            quantized,
            distances=cfg.glcm_distances,
            angles=cfg.glcm_angles,
            levels=levels + 1,
            symmetric=True,
            normed=False,
        )[1:, 1:, :, :].astype(np.float64)

        sums = glcm.sum(axis=(0, 1), keepdims=True)
        if np.any(sums == 0):
            raise SegmentationError("Gagal Segmentasi: area koin terlalu kecil untuk GLCM.")
        return glcm / sums


class EdgeRimFeatureExtractor:
    """Fitur geometri tepi dalam & bingkai koin (korda oktagonal & rasio radial/tangensial)."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config

    def extract(self, gray_orb: np.ndarray, mask_orb: np.ndarray) -> np.ndarray:
        """Vektor ``[EDGE_chord_len, EDGE_chord_count, EDGE_rad_tan_ratio]``."""
        if not np.any(mask_orb > 0):
            raise SegmentationError("Gagal Segmentasi: mask_orb kosong.")

        dt = cv2.distanceTransform(mask_orb, cv2.DIST_L2, 5)
        rmax = float(dt.max())
        if rmax <= 1.0:
            raise SegmentationError("Gagal Segmentasi: radius koin terlalu kecil.")
        rnorm = 1.0 - (dt / rmax)

        cy, cx = np.unravel_index(int(np.argmax(dt)), dt.shape)
        ann = ((rnorm >= 0.72) & (rnorm <= 0.95) & (mask_orb > 0)).astype(np.uint8) * 255
        edges = cv2.Canny(gray_orb, 35, 95)
        edges_ann = cv2.bitwise_and(edges, ann)

        min_len = max(14, int(rmax * 0.24))
        lines = cv2.HoughLinesP(
            edges_ann, 1.0, np.pi / 180.0, threshold=14, minLineLength=min_len, maxLineGap=5
        )
        chord_len = 0.0
        chord_count = 0
        if lines is not None:
            for ln in lines.reshape(-1, 4):
                x1, y1, x2, y2 = map(float, ln)
                mx, my = 0.5 * (x1 + x2) - float(cx), 0.5 * (y1 + y2) - float(cy)
                mr = float(np.hypot(mx, my)) + 1e-6
                dx, dy = x2 - x1, y2 - y1
                seg_len = float(np.hypot(dx, dy)) + 1e-6
                rad_dot = abs((mx * dx + my * dy) / (mr * seg_len))
                if rad_dot < 0.28 and 0.72 * rmax <= mr <= 0.95 * rmax:
                    chord_len += seg_len / rmax
                    chord_count += 1

        yy, xx = np.ogrid[:gray_orb.shape[0], :gray_orb.shape[1]]
        rx = (xx - float(cx)).astype(np.float32)
        ry = (yy - float(cy)).astype(np.float32)
        rr = np.hypot(rx, ry) + 1e-6
        ux, uy = rx / rr, ry / rr
        gx = cv2.Sobel(gray_orb, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_orb, cv2.CV_32F, 0, 1, ksize=3)
        g_rad_abs = np.abs(gx * ux + gy * uy)
        g_tan_abs = np.abs(-gx * uy + gy * ux)

        ring_m = (rnorm >= 0.76) & (rnorm <= 0.93) & (mask_orb > 0)
        if not np.any(ring_m):
            rad_tan_ratio = 1.0
        else:
            rad_tan_ratio = float(
                g_rad_abs[ring_m].mean() / (g_tan_abs[ring_m].mean() + 1e-6)
            )
        return np.array([chord_len, float(chord_count), rad_tan_ratio], dtype=np.float64)


class RadialRingFeatureExtractor:
    """Fitur distribusi relief & struktur tepi pada 3 cincin radial konsentris (9D, invarian rotasi)."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config

    def extract(self, gray_orb: np.ndarray, mask_orb: np.ndarray) -> np.ndarray:
        """Hitung kepadatan gradien, rasio radial/tangensial, dan standar deviasi per cincin."""
        if not np.any(mask_orb > 0):
            raise SegmentationError("Gagal Segmentasi: mask_orb kosong.")

        dt = cv2.distanceTransform(mask_orb, cv2.DIST_L2, 5)
        rmax = float(dt.max()) + 1e-6
        rnorm = 1.0 - (dt / rmax)
        cy, cx = np.unravel_index(int(np.argmax(dt)), dt.shape)

        yy, xx = np.ogrid[:gray_orb.shape[0], :gray_orb.shape[1]]
        rx = (xx - float(cx)).astype(np.float32)
        ry = (yy - float(cy)).astype(np.float32)
        rr = np.hypot(rx, ry) + 1e-6
        ux, uy = rx / rr, ry / rr

        gx = cv2.Sobel(gray_orb, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_orb, cv2.CV_32F, 0, 1, ksize=3)
        g_mag = np.hypot(gx, gy)
        g_rad = np.abs(gx * ux + gy * uy)
        g_tan = np.abs(-gx * uy + gy * ux)

        m_all = mask_orb > 0
        g_global = float(g_mag[m_all].mean()) + 1e-6
        s_global = float(gray_orb[m_all].std()) + 1e-6

        feats: List[float] = []
        for r_lo, r_hi in ((0.0, 0.42), (0.42, 0.74), (0.74, 0.94)):
            ring = (rnorm >= r_lo) & (rnorm < r_hi) & m_all
            if not np.any(ring):
                feats.extend([1.0, 1.0, 1.0])
            else:
                feats.append(float(g_mag[ring].mean()) / g_global)
                feats.append(float(g_rad[ring].mean()) / (float(g_tan[ring].mean()) + 1e-6))
                feats.append(float(gray_orb[ring].std()) / s_global)
        return np.array(feats, dtype=np.float64)


class LBPFeatureExtractor:
    """Mikro-tekstur invarian rotasi Uniform Local Binary Pattern pada area mask."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config

    def extract(self, gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Histogram Uniform LBP ternormalisasi L1 (default 10 dimensi)."""
        vals_mask = mask > 0
        if not np.any(vals_mask):
            raise SegmentationError("Gagal Segmentasi: mask kosong untuk LBP.")
        lbp = local_binary_pattern(
            gray,
            P=self.config.lbp_points,
            R=self.config.lbp_radius,
            method="uniform",
        )
        n_bins = self.config.lbp_points + 2
        hist, _ = np.histogram(
            lbp[vals_mask],
            bins=np.arange(0, n_bins + 1),
            density=True,
        )
        return hist.astype(np.float64)


class RootSIFTFeatureExtractor:
    """Ekstraktor keypoint & descriptor RootSIFT (mask-aware) pada resolusi 256x256."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config
        self._sift = cv2.SIFT_create(nfeatures=config.sift_nfeatures)

    def extract_descriptors(
        self, gray_orb: np.ndarray, mask_orb: np.ndarray
    ) -> Tuple[int, np.ndarray]:
        """Kembalikan ``(jumlah_keypoint, descriptor_RootSIFT_128D)``."""
        keypoints, descriptors = self._sift.detectAndCompute(gray_orb, mask_orb)
        if descriptors is None or len(descriptors) == 0:
            return 0, np.empty((0, 128), dtype=np.float32)
        l1 = descriptors / (np.sum(descriptors, axis=1, keepdims=True) + 1e-7)
        rootsift = np.sqrt(np.maximum(l1, 0.0)).astype(np.float32)
        return len(keypoints), rootsift


class ORBFeatureExtractor:
    """Ekstraktor keypoint & descriptor ORB (mask-aware) pada resolusi 256x256."""

    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config
        self._orb = cv2.ORB_create(
            nfeatures=config.orb_nfeatures,
            scaleFactor=config.orb_scale_factor,
            nlevels=config.orb_nlevels,
            edgeThreshold=config.orb_edge_threshold,
            patchSize=config.orb_patch_size,
        )

    def extract_descriptors(
        self, gray_orb: np.ndarray, mask_orb: np.ndarray
    ) -> Tuple[int, np.ndarray]:
        """Kembalikan ``(jumlah_keypoint, descriptor_unpacked_256bit)``."""
        keypoints, descriptors = self._orb.detectAndCompute(gray_orb, mask_orb)
        if descriptors is None or len(descriptors) == 0:
            return 0, np.empty((0, 256), dtype=np.float32)
        unpacked = np.unpackbits(descriptors, axis=1).astype(np.float32)
        return len(keypoints), unpacked


class ORBBoVWEncoder:
    """Bag-of-Visual-Words encoder berbasis MiniBatchKMeans untuk descriptor ORB."""

    def __init__(self, n_clusters: int = 32, random_state: int = 42) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans: MiniBatchKMeans | None = None

    def fit(self, descriptors_list: Sequence[np.ndarray]) -> "ORBBoVWEncoder":
        """Latih codebook HANYA pada descriptor data latih."""
        non_empty = [d for d in descriptors_list if d is not None and d.shape[0] > 0]
        if not non_empty:
            raise ValueError("Tidak ada descriptor ORB valid pada data latih untuk membangun codebook.")
        stacked = np.vstack(non_empty)
        n_clusters = min(self.n_clusters, len(stacked))
        self.n_clusters = n_clusters
        self.kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=self.random_state,
            batch_size=1024,
            n_init=3,
        )
        self.kmeans.fit(stacked)
        return self

    def transform_one(self, descriptors: np.ndarray) -> np.ndarray:
        """Ubah descriptor satu citra menjadi histogram visual word ternormalisasi L1."""
        if self.kmeans is None:
            raise RuntimeError("ORBBoVWEncoder belum di-fit.")
        hist = np.zeros(self.n_clusters, dtype=np.float64)
        if descriptors is None or descriptors.shape[0] == 0:
            return hist
        words = self.kmeans.predict(descriptors)
        counts = np.bincount(words, minlength=self.n_clusters).astype(np.float64)
        total = counts.sum()
        if total > 0:
            hist = counts / total
        return hist

    def transform(self, descriptors_list: Sequence[np.ndarray]) -> np.ndarray:
        """Transformasi batch list descriptor menjadi matriks ``(N, n_clusters)``."""
        if not descriptors_list:
            return np.empty((0, self.n_clusters), dtype=np.float64)
        return np.vstack([self.transform_one(d) for d in descriptors_list])


class BlockWeightTransformer(BaseEstimator, TransformerMixin):
    """Seimbangkan kontribusi blok fitur (HSV+GLCM vs ORB-BoVW) untuk KNN.

    Setelah ``StandardScaler``, tiap blok berukuran ``d_b`` dikalikan
    ``w_b / sqrt(d_b)`` sehingga blok BoVW tidak mendominasi blok HSV+GLCM.
    """

    def __init__(
        self,
        block_sizes: Tuple[int, ...] = (10, 16),
        block_weights: Tuple[float, ...] = (1.0, 0.5),
    ) -> None:
        self.block_sizes = block_sizes
        self.block_weights = block_weights

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "BlockWeightTransformer":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64).copy()
        offset = 0
        for idx, size in enumerate(self.block_sizes):
            if size <= 0 or offset >= X_arr.shape[1]:
                continue
            end = min(offset + size, X_arr.shape[1])
            scale_factor = self.block_weights[idx] if idx < len(self.block_weights) else 1.0
            weight = scale_factor / np.sqrt(float(end - offset))
            X_arr[:, offset:end] *= weight
            offset = end
        return X_arr


class FisherWeightTransformer(BaseEstimator, TransformerMixin):
    """Pembobotan diskriminan berbasis rasio Fisher antar-kelas / dalam-kelas.

    Memadukan diskriminan 4 kelas utama dan 8 sub-kelas (sisi depan vs belakang)
    sehingga fitur pemisah sisi angka vs gambar tetap tajam.
    """

    def __init__(self, power: float = 0.45, subclass_blend: float = 0.35) -> None:
        self.power = power
        self.subclass_blend = subclass_blend

    def _fisher_vector(self, X_arr: np.ndarray, labels: np.ndarray) -> np.ndarray:
        classes = np.unique(labels)
        overall = X_arr.mean(axis=0)
        sb = np.zeros(X_arr.shape[1], dtype=np.float64)
        sw = np.zeros(X_arr.shape[1], dtype=np.float64)

        for cls in classes:
            Xc = X_arr[labels == cls]
            if len(Xc) == 0:
                continue
            mc = Xc.mean(axis=0)
            sb += float(len(Xc)) * (mc - overall) ** 2
            sw += np.sum((Xc - mc) ** 2, axis=0)

        f_ratio = sb / (sw + 1e-6)
        w = np.power(np.maximum(f_ratio, 1e-4), self.power)
        return w / (float(np.mean(w)) + 1e-8)

    def fit(
        self, X: np.ndarray, y: Sequence[Any]
    ) -> "FisherWeightTransformer":
        X_arr = np.asarray(X, dtype=np.float64)
        if self.power <= 0.0:
            self.weights_ = np.ones(X_arr.shape[1], dtype=np.float64)
            return self

        y_arr = np.asarray(y)
        w4 = self._fisher_vector(X_arr, y_arr)

        if self.subclass_blend > 0.0 and X_arr.shape[1] > 6:
            y_sub = np.empty(len(y_arr), dtype=object)
            for cls in np.unique(y_arr):
                mask_c = y_arr == cls
                if int(np.sum(mask_c)) >= 6:
                    km = MiniBatchKMeans(n_clusters=2, random_state=42, n_init=3)
                    sub_lbls = km.fit_predict(X_arr[mask_c, 6:])
                    y_sub[mask_c] = [f"{cls}__{s}" for s in sub_lbls]
                else:
                    y_sub[mask_c] = f"{cls}__0"
            w8 = self._fisher_vector(X_arr, y_sub.astype(str))
            w = (1.0 - self.subclass_blend) * w4 + self.subclass_blend * w8
            self.weights_ = w / (float(np.mean(w)) + 1e-8)
        else:
            self.weights_ = w4
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr * self.weights_


class SafeKNeighborsClassifier(ClassifierMixin, BaseEstimator):
    """Wrapper KNN agar label string aman di scikit-learn 1.5.2 untuk semua metrik.

    Menghindari bug ``ArgKminClassMode`` saat ``metric='manhattan'`` +
    ``weights='uniform'`` diberi target ``y`` bertipe string.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "minkowski",
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric

    def fit(self, X: np.ndarray, y: Sequence[Any]) -> "SafeKNeighborsClassifier":
        y_arr = np.asarray(y)
        classes, y_int = np.unique(y_arr, return_inverse=True)
        self.classes_ = classes
        self._knn_ = KNeighborsClassifier(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            metric=self.metric,
        )
        self._knn_.fit(X, y_int)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = self._knn_.predict(X)
        return self.classes_[idx]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._knn_.predict_proba(X)

    def kneighbors(self, X: np.ndarray | None = None, n_neighbors: int | None = None, return_distance: bool = True):
        return self._knn_.kneighbors(X=X, n_neighbors=n_neighbors, return_distance=return_distance)
