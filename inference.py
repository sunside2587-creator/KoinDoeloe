"""
inference.py
============

CLI inference Sistem Klasifikasi Uang Koin Jadul (KNN + HSV + GLCM + ORB-BoVW).

- Memuat model KNN + ORB-BoVW + StandardScaler hasil training.
- Scaler HANYA ``transform`` (tidak di-fit ulang).
- Menerima 1 path gambar -> label + confidence score + k tetangga terdekat.
- Segmentasi gagal -> status "Gagal Segmentasi".

Penggunaan:
    python inference.py path/ke/koin.jpg
    python inference.py path/ke/koin.jpg --model-dir models --json

Penggunaan sebagai library:
    from inference import CoinPredictor
    predictor = CoinPredictor("models")
    result = predictor.predict("koin.jpg")   # -> PredictionResult
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import List, Optional

from coin_classifier.config import Status, display_name
from coin_classifier.exceptions import DependencyError
from coin_classifier.image_io import PathLike

logger = logging.getLogger("inference")

EXIT_OK, EXIT_LOAD_FAILED, EXIT_PREDICT_FAILED = 0, 1, 2


class CoinPredictor:
    """Wrapper inference: model dimuat sekali, dipakai berulang kali."""

    def __init__(self, model_dir: PathLike = "models") -> None:
        from coin_classifier.pipeline import CoinClassifierPipeline

        self.pipeline = CoinClassifierPipeline.load(model_dir)

    def predict(self, image_path: PathLike, include_artifacts: bool = False):
        """Prediksi satu citra -> ``PredictionResult``."""
        return self.pipeline.predict(image_path, include_artifacts=include_artifacts)


def format_result(result) -> str:
    """Format ``PredictionResult`` menjadi teks yang mudah dibaca."""
    sep = "=" * 56
    lines = [sep, f"Gambar     : {result.image}", f"Status     : {result.status}"]
    if result.status in (
        Status.NOT_A_COIN.value,
        Status.SEGMENTATION_FAILED.value,
        Status.ERROR.value,
    ):
        lines += [f"Pesan      : {result.message}", sep]
        return "\n".join(lines)

    if result.status == Status.UNRECOGNIZED.value:
        lines.append(f"Peringatan : {result.message}")

    lines += [
        f"Prediksi   : {result.label_name}",
        f"Confidence : {result.confidence:.2%} ({result.confidence_level})",
        f"Keypoint   : {result.orb_keypoints} ORB keypoints",
        "-" * 56,
        "Probabilitas per kelas:",
    ]
    for label, prob in sorted(
        result.probabilities.items(), key=lambda kv: kv[1], reverse=True
    ):
        bar = "#" * round(prob * 25)
        lines.append(f"  {display_name(label):<28}{prob:>8.2%}  {bar}")

    if result.neighbors:
        lines += ["-" * 56, "Tetangga Terdekat (KNN):"]
        for nb in result.neighbors:
            lines.append(
                f"  #{nb['rank']} [{nb['coin_id']}] {nb['label_name']:<26} d={nb['distance']:.4f} ({nb['filename']})"
            )

    lines.append(sep)
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse argumen command line."""
    parser = argparse.ArgumentParser(
        description="Inference klasifikasi koin jadul (HSV + GLCM + ORB-BoVW + KNN)."
    )
    parser.add_argument("image", help="Path citra koin.")
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Folder berisi knn_model.joblib, scaler.joblib, metadata.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Cetak output dalam format JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point. Exit: 0 sukses, 1 gagal load model, 2 gagal prediksi."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

    try:
        predictor = CoinPredictor(args.model_dir)
    except DependencyError as exc:
        logger.error("%s", exc)
        return EXIT_LOAD_FAILED
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Gagal memuat model: %s", exc)
        return EXIT_LOAD_FAILED

    result = predictor.predict(args.image)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_result(result))
    return EXIT_OK if result.status in (Status.SUCCESS.value, Status.UNRECOGNIZED.value) else EXIT_PREDICT_FAILED


if __name__ == "__main__":
    sys.exit(main())
