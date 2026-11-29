"""
Facade ekstraksi fitur: citra -> preprocessing ->
HSV(6) + GLCM(4) + EdgeRim(3) + LBP(10) [23D] + ORB & RootSIFT descriptors.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np

from coin_classifier.config import FEATURE_NAMES, ExtractorConfig
from coin_classifier.features import (
    EdgeRimFeatureExtractor,
    GLCMFeatureExtractor,
    HSVFeatureExtractor,
    LBPFeatureExtractor,
    ORBFeatureExtractor,
    RadialRingFeatureExtractor,
    RootSIFTFeatureExtractor,
)
from coin_classifier.image_io import PathLike, load_image
from coin_classifier.preprocessing import ImagePreprocessor, PreprocessedCoin


@dataclass
class ExtractedSample:
    """Hasil lengkap preprocessing + ekstraksi fitur untuk satu citra."""

    base_features: np.ndarray         # (23,) fitur HSV + GLCM + EdgeRim + LBP
    orb_descriptors: np.ndarray       # (M, 256) descriptor ORB biner ter-unpack
    orb_keypoints: int
    sift_descriptors: np.ndarray      # (K, 128) descriptor RootSIFT float32
    sift_keypoints: int
    coin: PreprocessedCoin
    mask_full: np.ndarray
    timing_ms: Dict[str, float]
    is_closeup: bool = False

    @property
    def hsv_glcm(self) -> np.ndarray:
        """Alias kompatibilitas ke vektor fitur padat 23D."""
        return self.base_features


class CoinFeatureExtractor:
    """Satu pintu untuk mengubah citra koin menjadi vektor fitur padat + ORB/RootSIFT."""

    feature_names: List[str] = list(FEATURE_NAMES)

    def __init__(self, config: Optional[ExtractorConfig] = None) -> None:
        self.config = config or ExtractorConfig()
        self.preprocessor = ImagePreprocessor(self.config)
        self.hsv_extractor = HSVFeatureExtractor(self.config)
        self.glcm_extractor = GLCMFeatureExtractor(self.config)
        self.edge_extractor = EdgeRimFeatureExtractor(self.config)
        self.radial_extractor = RadialRingFeatureExtractor(self.config)
        self.lbp_extractor = LBPFeatureExtractor(self.config)
        self.orb_extractor = ORBFeatureExtractor(self.config)
        self.sift_extractor = RootSIFTFeatureExtractor(self.config)

    def load(self, image_path: PathLike) -> np.ndarray:
        """Load citra dengan downscale sesuai konfigurasi."""
        return load_image(image_path, max_dim=self.config.max_input_dim)

    def extract_from_coin(
        self, coin: PreprocessedCoin
    ) -> tuple[np.ndarray, int, np.ndarray, int, np.ndarray]:
        """Ekstraksi fitur dari ``PreprocessedCoin`` (dipakai ulang untuk augmentasi)."""
        vector = np.concatenate([
            self.hsv_extractor.extract(coin.hsv, coin.mask),
            self.glcm_extractor.extract(coin.gray, coin.mask),
            self.edge_extractor.extract(coin.gray_orb, coin.mask_orb),
            self.radial_extractor.extract(coin.gray_orb, coin.mask_orb),
            self.lbp_extractor.extract(coin.gray, coin.mask),
        ])
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"Fitur tidak valid (NaN/Inf): {vector}")

        if self.config.use_orb:
            n_kp, orb_desc = self.orb_extractor.extract_descriptors(
                coin.gray_orb, coin.mask_orb
            )
        else:
            n_kp, orb_desc = 0, np.empty((0, 256), dtype=np.float32)

        if self.config.use_sift:
            n_skp, sift_desc = self.sift_extractor.extract_descriptors(
                coin.gray_orb, coin.mask_orb
            )
        else:
            n_skp, sift_desc = 0, np.empty((0, 128), dtype=np.float32)

        return vector, n_kp, orb_desc, n_skp, sift_desc

    def extract_sample_from_array(self, image_bgr: np.ndarray) -> ExtractedSample:
        """Preprocessing + ekstraksi fitur lengkap dari citra BGR."""
        t0 = time.perf_counter()
        coin, mask_full, is_closeup = self.preprocessor.run_with_info(image_bgr)
        t_seg = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        vector, n_kp, orb_desc, n_skp, sift_desc = self.extract_from_coin(coin)
        t_feat = (time.perf_counter() - t1) * 1000.0

        return ExtractedSample(
            base_features=vector,
            orb_descriptors=orb_desc,
            orb_keypoints=n_kp,
            sift_descriptors=sift_desc,
            sift_keypoints=n_skp,
            coin=coin,
            mask_full=mask_full,
            timing_ms={"segmentation": round(t_seg, 2), "features": round(t_feat, 2)},
            is_closeup=is_closeup,
        )

    def extract_closeup_from_square(
        self,
        sq_bgr: np.ndarray,
        mask_full: Optional[np.ndarray] = None,
    ) -> ExtractedSample:
        """Ekstraksi fitur dari jendela persegi close-up dengan flag ``is_closeup=True``."""
        t0 = time.perf_counter()
        coin, mask_sq = self.preprocessor.run_closeup_square(sq_bgr)
        t_seg = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        vector, n_kp, orb_desc, n_skp, sift_desc = self.extract_from_coin(coin)
        t_feat = (time.perf_counter() - t1) * 1000.0

        return ExtractedSample(
            base_features=vector,
            orb_descriptors=orb_desc,
            orb_keypoints=n_kp,
            sift_descriptors=sift_desc,
            sift_keypoints=n_skp,
            coin=coin,
            mask_full=mask_full if mask_full is not None else mask_sq,
            timing_ms={"segmentation": round(t_seg, 2), "features": round(t_feat, 2)},
            is_closeup=True,
        )

    def extract_sample_from_path(self, image_path: PathLike) -> ExtractedSample:
        """Ekstraksi sampel lengkap dari path citra."""
        return self.extract_sample_from_array(self.load(image_path))

    def extract_from_array(self, image_bgr: np.ndarray) -> np.ndarray:
        """Ekstraksi vektor dasar ``FEATURE_NAMES`` dari citra BGR."""
        return self.extract_sample_from_array(image_bgr).base_features

    def extract_from_path(self, image_path: PathLike) -> np.ndarray:
        """Ekstraksi vektor dasar langsung dari path citra."""
        return self.extract_from_array(self.load(image_path))

    def debug_images(self, image_path: PathLike) -> Dict[str, np.ndarray]:
        """Citra antara untuk pengecekan visual hasil masking."""
        image = self.load(image_path)
        coin, mask_full = self.preprocessor.run_with_mask(image)
        return {
            "original": image,
            "mask_full": mask_full,
            "crop_bgr": coin.bgr,
            "mask_crop": coin.mask,
            "masked_result": cv2.bitwise_and(coin.bgr, coin.bgr, mask=coin.mask),
        }
