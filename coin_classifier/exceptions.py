"""Custom exceptions untuk sistem klasifikasi koin."""


class SegmentationError(ValueError):
    """Gagal mendeteksi atau memisahkan objek koin dari background."""


class NotACoinError(SegmentationError):
    """Citra yang diunggah terdeteksi bukan uang koin."""


class DependencyError(ImportError):
    """Dependensi eksternal (mis. scikit-learn) gagal dimuat."""
