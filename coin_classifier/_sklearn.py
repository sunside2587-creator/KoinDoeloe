"""
Import scikit-learn yang terlindungi.

Di Windows dengan Smart App Control / WDAC, DLL scikit-learn versi tertentu
dapat diblokir ("An Application Control policy has blocked this file").
Modul ini mengubah traceback panjang tersebut menjadi ``DependencyError``
dengan pesan solusi yang jelas.
"""

from coin_classifier.exceptions import DependencyError

_HELP = (
    "scikit-learn gagal dimuat: {err}\n"
    "Solusi:\n"
    "  1. Bila pesan berisi 'Application Control policy has blocked', DLL\n"
    "     diblokir Windows. Pasang versi yang sudah teruji:\n"
    "         python -m pip install \"scikit-learn==1.5.2\"\n"
    "  2. Atau pasang ulang dependensi:  python -m pip install -r requirements.txt\n"
    "  3. Alternatif: jalankan di Google Colab / Anaconda."
)

try:
    from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.exceptions import NotFittedError
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import (
        GridSearchCV,
        StratifiedGroupKFold,
        StratifiedKFold,
        train_test_split,
    )
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
except ImportError as exc:  # pragma: no cover - bergantung lingkungan
    raise DependencyError(_HELP.format(err=str(exc).splitlines()[0])) from exc

__all__ = [
    "BaseEstimator",
    "ClassifierMixin",
    "ConfusionMatrixDisplay",
    "GridSearchCV",
    "KNeighborsClassifier",
    "MiniBatchKMeans",
    "NotFittedError",
    "Pipeline",
    "RandomForestClassifier",
    "SVC",
    "StandardScaler",
    "StratifiedGroupKFold",
    "StratifiedKFold",
    "TransformerMixin",
    "accuracy_score",
    "classification_report",
    "confusion_matrix",
    "f1_score",
    "precision_recall_fscore_support",
    "train_test_split",
]
