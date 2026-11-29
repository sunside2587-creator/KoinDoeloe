"""
Konstanta dan konfigurasi terpusat.

Semua "angka ajaib" (magic numbers) dikumpulkan di sini agar mudah diubah
dan konsisten antara training dan inference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Tuple

import numpy as np

# =============================================================================
# Kelas & fitur
# =============================================================================
#: Nama folder dataset -> nama tampilan.
CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "50 komodo": "50 Rupiah (Komodo)",
    "50 cendrawasih": "50 Rupiah (Cendrawasih)",
    "1000 kelapasawit": "1000 Rupiah (Kelapa Sawit)",
    "1000 kelapa sawit": "1000 Rupiah (Kelapa Sawit)",
    "1000_kelapa_sawit": "1000 Rupiah (Kelapa Sawit)",
    "100 koin": "100 Rupiah (Rumah Gadang)",
    "100 rumah gadang": "100 Rupiah (Rumah Gadang)",
    "100 karapan sapi": "100 Rupiah (Karapan Sapi)",
    "50_komodo": "50 Rupiah (Komodo)",
    "100_rumah_gadang": "100 Rupiah (Rumah Gadang)",
}

#: Nama folder dataset -> slug URL frontend & katalog.
CLASS_SLUGS: Dict[str, str] = {
    "50 komodo": "50-komodo",
    "50 cendrawasih": "50-cendrawasih",
    "1000 kelapasawit": "1000-kelapa-sawit",
    "1000 kelapa sawit": "1000-kelapa-sawit",
    "1000_kelapa_sawit": "1000-kelapa-sawit",
    "100 koin": "100-rumah-gadang",
    "100 rumah gadang": "100-rumah-gadang",
    "100 karapan sapi": "100-karapan-sapi",
    "50_komodo": "50-komodo",
    "100_rumah_gadang": "100-rumah-gadang",
}

HSV_FEATURE_NAMES: List[str] = [
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
]
GLCM_PROPERTIES: List[str] = ["contrast", "correlation", "energy", "homogeneity"]
GLCM_FEATURE_NAMES: List[str] = [f"GLCM_{p}" for p in GLCM_PROPERTIES]
EDGE_FEATURE_NAMES: List[str] = [
    "EDGE_chord_len", "EDGE_chord_count", "EDGE_rad_tan_ratio",
]
RADIAL_FEATURE_NAMES: List[str] = [
    "RADIAL_grad_c", "RADIAL_rt_c", "RADIAL_std_c",
    "RADIAL_grad_m", "RADIAL_rt_m", "RADIAL_std_m",
    "RADIAL_grad_o", "RADIAL_rt_o", "RADIAL_std_o",
]
LBP_FEATURE_NAMES: List[str] = [f"LBP_{i}" for i in range(10)]
#: Urutan fitur dasar WAJIB konsisten antara training dan inference.
FEATURE_NAMES: List[str] = (
    HSV_FEATURE_NAMES + GLCM_FEATURE_NAMES + EDGE_FEATURE_NAMES + RADIAL_FEATURE_NAMES + LBP_FEATURE_NAMES
)

SUPPORTED_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)

# =============================================================================
# Artefak model
# =============================================================================
MODEL_FILENAME = "knn_model.joblib"
LEGACY_SVM_FILENAME = "svm_model.joblib"
SCALER_FILENAME = "scaler.joblib"
BOVW_FILENAME = "orb_bovw.joblib"
METADATA_FILENAME = "metadata.json"


class Status(str, Enum):
    """Status hasil pemrosesan satu citra."""

    SUCCESS = "Sukses"
    NOT_A_COIN = "Bukan Uang Koin"
    SEGMENTATION_FAILED = "Gagal Segmentasi"
    UNRECOGNIZED = "Tidak Dikenali"
    ERROR = "Error"


def display_name(label: str) -> str:
    """Ubah nama folder kelas menjadi nama tampilan."""
    return CLASS_DISPLAY_NAMES.get(label, label)


def class_slug(label: str) -> str:
    """Ubah nama folder kelas menjadi slug URL yang konsisten."""
    return CLASS_SLUGS.get(label, label.lower().replace(" ", "-").replace("_", "-"))


# =============================================================================
# Konfigurasi ekstraksi fitur
# =============================================================================
@dataclass
class ExtractorConfig:
    """Hyperparameter preprocessing & ekstraksi fitur (disimpan bersama model)."""

    # Preprocessing
    max_input_dim: int = 1024           # Downscale citra besar demi kecepatan.
    target_size: Tuple[int, int] = (128, 128)
    canonical_crop_size: int = 192      # Ukuran kanonik crop koin sebelum ekstrak ORB/tekstur.
    blur_kernel: int = 5
    white_balance_min_bg_s: float = 14.0
    white_balance_max_bg_s: float = 42.0
    white_balance_min_bg_v: float = 115.0
    white_balance_alpha: float = 0.65

    # Segmentasi & validasi bentuk koin
    min_area_ratio: float = 0.020       # Koin asli pada foto full-frame >= 2.0% area.
    max_area_ratio: float = 0.92        # Mendukung koin penuh di frame tanpa menolak tepi.
    min_circularity: float = 0.68       # Validasi kebulatan kontur koin.
    min_circle_fill: float = 0.82       # Area kontur terhadap minEnclosingCircle.
    min_solidity: float = 0.90          # Kekompakan bentuk koin terhadap convex hull.
    min_aspect_ratio: float = 0.80      # Rasio lebar/tinggi bounding box koin.
    morph_kernel_ratio: float = 0.015   # Ukuran kernel relatif sisi terpendek.
    border_strip_ratio: float = 0.02    # Lebar strip tepi untuk cek polaritas.

    # CLAHE
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)

    # HSV
    circular_hue: bool = True           # Hue bersifat sirkular (0 == 180).

    # GLCM
    glcm_levels: int = 16               # PRD: gray levels = 16.
    glcm_distances: List[int] = field(default_factory=lambda: [1])
    glcm_angles: List[float] = field(
        default_factory=lambda: [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    )

    # ORB, RootSIFT & Bag of Visual Words (PRD v5.0 Level 1/3)
    orb_size: Tuple[int, int] = (256, 256)
    orb_nfeatures: int = 500
    orb_scale_factor: float = 1.2
    orb_nlevels: int = 8
    orb_edge_threshold: int = 15
    orb_patch_size: int = 15
    bovw_clusters: int = 16
    use_orb: bool = True

    # Uniform LBP & RootSIFT + Fisher discriminant weighting
    lbp_points: int = 8
    lbp_radius: int = 1
    use_sift: bool = True
    sift_nfeatures: int = 350
    sift_bovw_clusters: int = 32
    fisher_power: float = 0.45

    def to_dict(self) -> Dict[str, Any]:
        """Serialisasi ke dict JSON-friendly."""
        data = asdict(self)
        data["target_size"] = list(self.target_size)
        data["orb_size"] = list(self.orb_size)
        data["clahe_tile_grid"] = list(self.clahe_tile_grid)
        data["glcm_angles"] = [float(a) for a in self.glcm_angles]
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExtractorConfig":
        """Deserialisasi dari hasil ``to_dict`` (kunci asing diabaikan)."""
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "target_size" in known:
            known["target_size"] = tuple(known["target_size"])
        if "orb_size" in known:
            known["orb_size"] = tuple(known["orb_size"])
        if "clahe_tile_grid" in known:
            known["clahe_tile_grid"] = tuple(known["clahe_tile_grid"])
        return cls(**known)


# =============================================================================
# Konfigurasi training
# =============================================================================
def _default_param_grid() -> Dict[str, list]:
    return {
        "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }


@dataclass
class TrainingConfig:
    """Hyperparameter proses training & evaluasi."""

    test_size: float = 0.2
    n_splits: int = 5                   # PRD: StratifiedGroupKFold k=5.
    scoring: str = "f1_macro"           # PRD: metrik utama Macro-F1.
    n_jobs: int = 1                     # Single-thread aman & cepat di Windows.
    random_state: int = 42
    target_macro_f1: float = 0.85
    target_accuracy: float = 0.85
    burst_gap_seconds: int = 4          # Gap sesi foto burst untuk group_id.
    augment_train: bool = True          # PRD v5.0 Tahap 2: augmentasi train saja.
    aug_per_image: int = 3              # Rotasi kardinal 90/180/270 deg bebas artefak.
    rejection_percentile: float = 95.0
    rejection_margin: float = 1.5
    param_grid: Dict[str, list] = field(default_factory=_default_param_grid)
