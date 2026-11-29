"""
coin_classifier
===============

Package Sistem Klasifikasi Uang Koin Jadul (HSV + GLCM + SVM-RBF).

Struktur modul:
    config             : konstanta & dataclass konfigurasi
    exceptions         : exception khusus proyek
    image_io           : pembacaan citra yang aman untuk Windows
    segmentation       : pembuatan binary mask koin
    preprocessing      : crop, resize, CLAHE
    features           : ekstraktor fitur HSV & GLCM (mask-aware)
    feature_extractor  : facade citra -> vektor fitur 10D
    dataset            : ekstraksi fitur massal dari folder dataset
    pipeline           : CoinClassifierPipeline (scaler + SVM, save/load)
    evaluation         : metrik & confusion matrix

Catatan: modul yang bergantung pada scikit-learn (``pipeline``,
``evaluation``) TIDAK di-import di sini, agar modul ekstraksi fitur tetap
bisa dipakai walaupun scikit-learn bermasalah.
"""

from coin_classifier.config import ExtractorConfig, TrainingConfig
from coin_classifier.exceptions import DependencyError, SegmentationError
from coin_classifier.feature_extractor import CoinFeatureExtractor

__all__ = [
    "CoinFeatureExtractor",
    "DependencyError",
    "ExtractorConfig",
    "SegmentationError",
    "TrainingConfig",
]

__version__ = "1.1.0"
