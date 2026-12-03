"""
model_trainer.py
================

CLI training Sistem Klasifikasi Uang Koin Jadul (PRD v5.0).

Alur:
    1. Ekstraksi fitur HSV (6D) + GLCM (4D) + ORB descriptors dari dataset.
    2. Penugasan coin_id anti-leakage & pembuatan metadata_dataset.csv.
    3. Group-aware hold-out split (train/test) berdasarkan coin_id.
    4. GridSearchCV (StratifiedGroupKFold, Macro-F1) untuk KNN + ORB-BoVW.
    5. Benchmark bertingkat Level 1-3 (KNN vs SVM vs Random Forest).
    6. Evaluasi Hold-out Testing Set & simpan semua artefak ke models/.

Penggunaan:
    python model_trainer.py --dataset "data uang jadul/data uang jadul" --model-dir models
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from coin_classifier.config import TrainingConfig
from coin_classifier.exceptions import DependencyError

logger = logging.getLogger("model_trainer")


def _resolve_dataset_dir(requested: str) -> str:
    """Gunakan folder dataset default proyek bila argumen default 'dataset' belum ada."""
    req = Path(requested)
    if req.is_dir():
        return str(req)
    fallback = Path("data uang jadul") / "data uang jadul"
    if requested == "dataset" and fallback.is_dir():
        logger.info("Folder 'dataset' tidak ada; menggunakan '%s'.", fallback)
        return str(fallback)
    return requested


def parse_args() -> argparse.Namespace:
    """Parse argumen command line."""
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(
        description="Training KNN klasifikasi koin jadul (HSV + GLCM + ORB-BoVW)."
    )
    parser.add_argument(
        "--dataset",
        default="dataset",
        help="Folder dataset berisi subfolder per kelas.",
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Folder output model, scaler, metadata, dan laporan.",
    )
    parser.add_argument("--test-size", type=float, default=defaults.test_size)
    parser.add_argument("--n-splits", type=int, default=defaults.n_splits)
    parser.add_argument("--n-jobs", type=int, default=defaults.n_jobs)
    parser.add_argument("--random-state", type=int, default=defaults.random_state)
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Nonaktifkan augmentasi data latih.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def run_training(args: argparse.Namespace) -> None:
    """Jalankan seluruh alur training PRD v5.0."""
    from coin_classifier.dataset import DatasetLoader, group_train_test_split
    from coin_classifier.evaluation import evaluate_model, run_multilevel_benchmark
    from coin_classifier.pipeline import CoinClassifierPipeline

    dataset_dir = _resolve_dataset_dir(args.dataset)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = TrainingConfig(
        test_size=args.test_size,
        n_splits=args.n_splits,
        n_jobs=args.n_jobs,
        random_state=args.random_state,
        augment_train=not args.no_augment,
    )
    pipe = CoinClassifierPipeline(training_config=train_cfg)

    # 1. Ekstraksi fitur & metadata anti-leakage
    logger.info("Ekstraksi fitur dari '%s' ...", dataset_dir)
    data = DatasetLoader(
        pipe.extractor, burst_gap_seconds=train_cfg.burst_gap_seconds
    ).load(dataset_dir)

    def _safe_csv(df, path: Path) -> None:
        try:
            df.to_csv(path, index=False)
        except PermissionError:
            logger.warning("Berkas '%s' sedang dibuka aplikasi lain; lewati penulisan CSV.", path)

    _safe_csv(data.report, model_dir / "extraction_report.csv")
    _safe_csv(data.to_frame(), model_dir / "features.csv")
    _safe_csv(data.metadata_df, model_dir / "metadata_dataset.csv")
    logger.info("Distribusi kelas valid:\n%s", data.to_frame()["label"].value_counts())

    # 2. Group-aware hold-out split berbasis coin_id
    train_idx, test_idx = group_train_test_split(
        data, test_size=args.test_size, random_state=args.random_state
    )
    X_train, X_test = data.X[train_idx], data.X[test_idx]
    y_train, y_test = data.y[train_idx], data.y[test_idx]
    train_cids = data.coin_ids[train_idx]
    train_orb = [data.orb_descriptors[i] for i in train_idx]
    test_orb = [data.orb_descriptors[i] for i in test_idx]
    train_sift = [data.sift_descriptors[i] for i in train_idx]
    test_sift = [data.sift_descriptors[i] for i in test_idx]
    train_files = [data.files[i] for i in train_idx]
    train_coins = [data.coins[i] for i in train_idx]

    logger.info(
        "Group-aware split -> Train: %d sampel (%d grup) | Test: %d sampel (%d grup)",
        len(y_train), len(set(train_cids)), len(y_test), len(set(data.coin_ids[test_idx])),
    )

    # 3. GridSearchCV KNN + ORB/RootSIFT BoVW + Fisher Weighting
    pipe.train(
        X_train,
        y_train,
        train_orb_descriptors=train_orb,
        train_coin_ids=train_cids,
        train_files=train_files,
        train_coins=train_coins,
        train_sift_descriptors=train_sift,
    )

    # 4. Benchmark bertingkat Level 1-3 (KNN vs SVM vs Random Forest)
    pipe.benchmarks = run_multilevel_benchmark(
        X_train,
        y_train,
        X_test,
        y_test,
        train_orb,
        test_orb,
        train_cids,
        pipe.bovw,
        pipe.best_params,
        model_dir,
        random_state=args.random_state,
        train_sift=train_sift,
        test_sift=test_sift,
        sift_bovw=pipe.sift_bovw,
        fisher_power=pipe.extractor.config.fisher_power,
    )

    # 5. Evaluasi model final pada Hold-out Test Set (+ OOF 5-Fold Group-CV)
    pipe.metrics = evaluate_model(
        pipe,
        X_test,
        y_test,
        model_dir,
        test_orb_descriptors=test_orb,
        test_sift_descriptors=test_sift,
        X_train=X_train,
        y_train=y_train,
        train_orb_descriptors=train_orb,
        train_sift_descriptors=train_sift,
        train_coin_ids=train_cids,
    )
    pipe.metrics["dataset_summary"] = {
        "total_images": int(len(data.report)),
        "valid_images": int(len(data.y)),
        "failed_images": int(len(data.report) - len(data.y)),
        "unique_coins": int(len(set(data.coin_ids))),
        "train_images": int(len(y_train)),
        "test_images": int(len(y_test)),
        "classes": int(len(set(data.y))),
    }

    # 6. Simpan seluruh artefak
    pipe.save(model_dir)
    logger.info("Selesai. Artefak tersimpan di '%s'.", model_dir.resolve())


def main() -> int:
    """Entry point. Exit code 0 = sukses, 1 = gagal."""
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        run_training(args)
    except DependencyError as exc:
        logger.error("%s", exc)
        return 1
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Training gagal: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
