"""
Evaluasi model sesuai PRD v5.0 Bagian 4:
    - Akurasi, Macro-F1, Precision/Recall/F1 per kelas, Confusion Matrix
    - Kurva Macro-F1 vs k untuk analisis bias-variance KNN
    - Benchmark bertingkat (Level 1 HSV+GLCM, Level 2 ORB-BoVW, Level 3 Fusion)
      untuk KNN vs SVM vs Random Forest (mengadopsi struktur jurnal SerendibCoins).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # backend non-GUI: aman tanpa display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from coin_classifier._sklearn import (  # noqa: E402
    SVC,
    ConfusionMatrixDisplay,
    KNeighborsClassifier,
    Pipeline,
    RandomForestClassifier,
    StandardScaler,
    StratifiedGroupKFold,
    StratifiedKFold,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from coin_classifier.config import class_slug, display_name  # noqa: E402
from coin_classifier.features import (  # noqa: E402
    BlockWeightTransformer,
    FisherWeightTransformer,
    ORBBoVWEncoder,
    SafeKNeighborsClassifier,
)
from coin_classifier.pipeline import CoinClassifierPipeline  # noqa: E402

logger = logging.getLogger(__name__)

CONFUSION_MATRIX_FILE = "confusion_matrix.png"
CLASSIFICATION_REPORT_FILE = "classification_report.csv"
F1_VS_K_FILE = "f1_vs_k.png"
BENCHMARK_FILE = "level_benchmark.csv"


def evaluate_model(
    pipe: CoinClassifierPipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    test_orb_descriptors: Optional[Sequence[np.ndarray]] = None,
    test_sift_descriptors: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluasi pada Hold-out Testing Set, simpan laporan & plot, kembalikan metrik."""
    cfg = pipe.training_config
    y_pred, _ = pipe.predict_features(
        X_test,
        orb_descriptors=test_orb_descriptors,
        sift_descriptors=test_sift_descriptors,
    )
    labels = pipe.class_names
    names = [display_name(c) for c in labels]

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    prec, rec, f1_vals, supports = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, zero_division=0
    )
    per_class = [
        {
            "label": lbl,
            "slug": class_slug(lbl),
            "name": display_name(lbl),
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for lbl, p, r, f, s in zip(labels, prec, rec, f1_vals, supports)
    ]

    report_kwargs = dict(labels=labels, target_names=names, zero_division=0)
    pd.DataFrame(
        classification_report(y_test, y_pred, output_dict=True, **report_kwargs)
    ).transpose().to_csv(output_dir / CLASSIFICATION_REPORT_FILE)

    save_confusion_matrix(
        y_test, y_pred, labels, names, output_dir / CONFUSION_MATRIX_FILE
    )
    if pipe.f1_vs_k:
        save_f1_vs_k_plot(pipe.f1_vs_k, output_dir / F1_VS_K_FILE)

    def _mark(value: float, target: float) -> str:
        return "OK" if value >= target else "BELUM TERCAPAI"

    logger.info("=" * 60)
    logger.info("HASIL EVALUASI HOLD-OUT TESTING SET (n=%d)", len(y_test))
    logger.info("Akurasi  : %.4f (target >= %.2f) %s",
                acc, cfg.target_accuracy, _mark(acc, cfg.target_accuracy))
    logger.info("Macro-F1 : %.4f (target >= %.2f) %s",
                macro_f1, cfg.target_macro_f1, _mark(macro_f1, cfg.target_macro_f1))
    logger.info("\n%s", classification_report(y_test, y_pred, digits=4, **report_kwargs))
    logger.info("Confusion Matrix (baris=aktual, kolom=prediksi) %s:\n%s", labels, cm)

    return {
        "test_size": int(len(y_test)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "target_met": acc >= cfg.target_accuracy and macro_f1 >= cfg.target_macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": labels,
        "confusion_matrix_display_labels": names,
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    display_labels: List[str],
    output_path: Path,
) -> None:
    """Simpan plot Confusion Matrix (jumlah & ternormalisasi) ke PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    panels = [
        (None, "Blues", "d", "Confusion Matrix (Jumlah)"),
        ("true", "Greens", ".2f", "Confusion Matrix (Normalisasi per Kelas)"),
    ]
    for ax, (normalize, cmap, fmt, title) in zip(axes, panels):
        cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
        ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(
            ax=ax, cmap=cmap, colorbar=False, values_format=fmt
        )
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_f1_vs_k_plot(
    f1_vs_k: List[Dict[str, Any]], output_path: Path
) -> None:
    """Simpan grafik kurva Macro-F1 train vs validasi terhadap k."""
    ks = [d["k"] for d in f1_vs_k]
    tr = [d["train_f1"] for d in f1_vs_k]
    va = [d["val_f1"] for d in f1_vs_k]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ks, tr, marker="o", label="Train Macro-F1", color="#0A0A0A", linewidth=2)
    ax.plot(ks, va, marker="s", label="Group-CV Macro-F1", color="#EF3B24", linewidth=2)
    ax.set_xticks(ks)
    ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("Nilai k (n_neighbors)")
    ax.set_ylabel("Macro F1-Score")
    ax.set_title("Analisis Bias-Variance KNN: Macro-F1 vs k")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_multilevel_benchmark(
    X_train_base: np.ndarray,
    y_train: np.ndarray,
    X_test_base: np.ndarray,
    y_test: np.ndarray,
    train_orb: Sequence[np.ndarray],
    test_orb: Sequence[np.ndarray],
    train_coin_ids: Optional[np.ndarray],
    bovw: Optional[ORBBoVWEncoder],
    best_knn_params: Dict[str, Any],
    output_dir: Path,
    random_state: int = 42,
    train_sift: Optional[Sequence[np.ndarray]] = None,
    test_sift: Optional[Sequence[np.ndarray]] = None,
    sift_bovw: Optional[ORBBoVWEncoder] = None,
    fisher_power: float = 0.45,
) -> List[Dict[str, Any]]:
    """Jalankan eksperimen bertingkat Level 1-3 (PRD v5.0 Tahap 5).

    Level 1: HSV + GLCM + Edge + Radial + LBP (32D)
    Level 2: ORB + RootSIFT BoVW (48D)
    Level 3: Fusion Kalibrasi Penuh + Fisher Weighting (80D)
    Masing-masing dievaluasi dengan KNN, SVM (RBF), Random Forest, dan Hybrid (SVM + KNN).
    """
    bovw_tr_parts, bovw_te_parts, bovw_blocks, bovw_weights = [], [], [], []
    if bovw is not None:
        bovw_tr_parts.append(bovw.transform(train_orb))
        bovw_te_parts.append(bovw.transform(test_orb))
        bovw_blocks.append(bovw.n_clusters)
        bovw_weights.append(0.45)
    if sift_bovw is not None and train_sift is not None and test_sift is not None:
        bovw_tr_parts.append(sift_bovw.transform(train_sift))
        bovw_te_parts.append(sift_bovw.transform(test_sift))
        bovw_blocks.append(sift_bovw.n_clusters)
        bovw_weights.append(0.70)

    if bovw_tr_parts:
        X_train_bovw = np.hstack(bovw_tr_parts)
        X_test_bovw = np.hstack(bovw_te_parts)
    else:
        X_train_bovw = np.empty((len(X_train_base), 0))
        X_test_bovw = np.empty((len(X_test_base), 0))

    base_dim = X_train_base.shape[1]
    if base_dim >= 32:
        base_blocks = (13, 9, base_dim - 22)
        base_weights = (1.0, 0.85, 0.70)
    elif base_dim >= 23:
        base_blocks = (13, base_dim - 13)
        base_weights = (1.0, 0.70)
    else:
        base_blocks = (base_dim,)
        base_weights = (1.0,)

    levels: List[tuple[str, str, np.ndarray, np.ndarray, tuple[int, ...], tuple[float, ...], float]] = [
        (
            "Level 1",
            f"HSV + GLCM + Edge + Radial + LBP ({base_dim}D)",
            X_train_base,
            X_test_base,
            base_blocks,
            base_weights,
            0.0,
        ),
    ]
    if X_train_bovw.shape[1] > 0:
        bovw_dim = X_train_bovw.shape[1]
        levels.append((
            "Level 2",
            f"ORB + RootSIFT BoVW ({bovw_dim}D)",
            X_train_bovw,
            X_test_bovw,
            tuple(bovw_blocks),
            tuple(bovw_weights),
            0.0,
        ))
        levels.append((
            "Level 3",
            f"Fusion Kalibrasi Penuh ({base_dim + bovw_dim}D)",
            np.hstack([X_train_base, X_train_bovw]),
            np.hstack([X_test_base, X_test_bovw]),
            base_blocks + tuple(bovw_blocks),
            base_weights + tuple(bovw_weights),
            fisher_power,
        ))

    if train_coin_ids is not None and min(len(set(train_coin_ids[y_train == l])) for l in set(y_train)) >= 2:
        cv = StratifiedGroupKFold(n_splits=5)
        cv_splits = list(cv.split(X_train_base, y_train, groups=train_coin_ids))
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_splits = list(cv.split(X_train_base, y_train))

    k_val = int(best_knn_params.get("n_neighbors", 5))
    weights_val = str(best_knn_params.get("weights", "distance"))
    metric_val = str(best_knn_params.get("metric", "manhattan"))

    rows: List[Dict[str, Any]] = []
    for level_name, feat_desc, X_tr, X_te, blocks, bweights, fpwr in levels:
        classifiers = [
            ("KNN", SafeKNeighborsClassifier(n_neighbors=k_val, weights=weights_val, metric=metric_val)),
            ("SVM (RBF)", SVC(kernel="rbf", C=10, gamma="scale", probability=True, class_weight="balanced", random_state=random_state)),
            ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=random_state)),
        ]
        fold_probs: Dict[str, List[np.ndarray]] = {"KNN": [], "SVM (RBF)": []}
        test_probs: Dict[str, np.ndarray] = {}
        classes_ref: Optional[np.ndarray] = None

        for clf_name, clf in classifiers:
            cv_scores = []
            for tr_idx, va_idx in cv_splits:
                steps = [("scaler", StandardScaler())]
                if len(blocks) > 1:
                    steps.append(("bw", BlockWeightTransformer(blocks, bweights)))
                if fpwr > 0.0 and clf_name in ("KNN", "SVM (RBF)"):
                    steps.append(("fisher", FisherWeightTransformer(power=fpwr)))
                steps.append(("clf", clf))
                fold_pipe = Pipeline(steps)
                fold_pipe.fit(X_tr[tr_idx], y_train[tr_idx])
                cv_scores.append(f1_score(y_train[va_idx], fold_pipe.predict(X_tr[va_idx]), average="macro"))
                if clf_name in fold_probs:
                    fold_probs[clf_name].append(fold_pipe.predict_proba(X_tr[va_idx]))

            full_steps = [("scaler", StandardScaler())]
            if len(blocks) > 1:
                full_steps.append(("bw", BlockWeightTransformer(blocks, bweights)))
            if fpwr > 0.0 and clf_name in ("KNN", "SVM (RBF)"):
                full_steps.append(("fisher", FisherWeightTransformer(power=fpwr)))
            full_steps.append(("clf", clf))
            full_pipe = Pipeline(full_steps)
            full_pipe.fit(X_tr, y_train)
            y_pred_test = full_pipe.predict(X_te)
            if clf_name in fold_probs:
                test_probs[clf_name] = full_pipe.predict_proba(X_te)
                classes_ref = full_pipe.named_steps["clf"].classes_

            rows.append({
                "level": level_name,
                "features": feat_desc,
                "classifier": clf_name,
                "cv_macro_f1": round(float(np.mean(cv_scores)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred_test)), 4),
                "test_macro_f1": round(float(f1_score(y_test, y_pred_test, average="macro")), 4),
            })

        if classes_ref is not None and "KNN" in test_probs and "SVM (RBF)" in test_probs:
            hyb_cv = []
            for (_, va_idx), pk, ps in zip(cv_splits, fold_probs["KNN"], fold_probs["SVM (RBF)"]):
                ph = 0.60 * ps + 0.40 * pk
                hyb_cv.append(f1_score(y_train[va_idx], classes_ref[np.argmax(ph, axis=1)], average="macro"))
            ph_test = 0.60 * test_probs["SVM (RBF)"] + 0.40 * test_probs["KNN"]
            y_pred_hyb = classes_ref[np.argmax(ph_test, axis=1)]
            rows.append({
                "level": level_name,
                "features": feat_desc,
                "classifier": "Hybrid (SVM + KNN)",
                "cv_macro_f1": round(float(np.mean(hyb_cv)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred_hyb)), 4),
                "test_macro_f1": round(float(f1_score(y_test, y_pred_hyb, average="macro")), 4),
            })

    df_bench = pd.DataFrame(rows)
    df_bench.to_csv(output_dir / BENCHMARK_FILE, index=False)
    logger.info("Benchmark bertingkat disimpan:\n%s", df_bench.to_string(index=False))
    return rows
