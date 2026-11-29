"""Utilitas I/O citra."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def load_image(image_path: PathLike, max_dim: int | None = None) -> np.ndarray:
    """Membaca citra BGR secara aman.

    ``cv2.imread`` gagal pada path Windows yang mengandung karakter
    non-ASCII, sehingga dipakai ``np.fromfile`` + ``cv2.imdecode``.

    Args:
        image_path: Path file citra.
        max_dim: Bila diisi, citra di-downscale proporsional sehingga sisi
            terpanjang <= ``max_dim`` (tidak pernah upscale).

    Raises:
        FileNotFoundError: File tidak ada.
        ValueError: File bukan citra valid.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"File citra tidak ditemukan: {path}")

    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"File bukan citra valid / rusak: {path}")

    if max_dim:
        h, w = image.shape[:2]
        scale = max_dim / float(max(h, w))
        if scale < 1.0:
            image = cv2.resize(
                image, (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
    return image
