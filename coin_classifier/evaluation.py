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


def compute_confusion_metrics(
    cm: np.ndarray, labels: List[str]
) -> Dict[str, Any]:
    """Hitung Akurasi, Presisi, Recall, Spesifisitas, F1-Score, serta TP/TN/FP/FN per kelas (One-vs-Rest)."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    total = int(cm_arr.sum())
    row_sums = cm_arr.sum(axis=1)
    col_sums = cm_arr.sum(axis=0)
    diag = np.diag(cm_arr)

    overall_acc = float(diag.sum() / total) if total > 0 else 0.0
    per_class: List[Dict[str, Any]] = []

    for idx, lbl in enumerate(labels):
        tp = int(diag[idx])
        fn = int(row_sums[idx] - tp)
        fp = int(col_sums[idx] - tp)
        tn = int(total - tp - fn - fp)
        support = int(row_sums[idx])

        cls_acc = float((tp + tn) / total) if total > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        f1_val = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class.append({
            "label": lbl,
            "slug": class_slug(lbl),
            "name": display_name(lbl),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": round(cls_acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1_val, 4),
            "support": support,
        })

    if per_class:
        macro_prec = float(np.mean([r["precision"] for r in per_class]))
        macro_rec = float(np.mean([r["recall"] for r in per_class]))
        macro_spec = float(np.mean([r["specificity"] for r in per_class]))
        macro_f1 = float(np.mean([r["f1"] for r in per_class]))
        weights = np.array([r["support"] for r in per_class], dtype=np.float64)
        w_sum = float(weights.sum())
        if w_sum > 0:
            w_prec = float(np.average([r["precision"] for r in per_class], weights=weights))
            w_rec = float(np.average([r["recall"] for r in per_class], weights=weights))
            w_spec = float(np.average([r["specificity"] for r in per_class], weights=weights))
            w_f1 = float(np.average([r["f1"] for r in per_class], weights=weights))
        else:
            w_prec = w_rec = w_spec = w_f1 = 0.0
    else:
        macro_prec = macro_rec = macro_spec = macro_f1 = 0.0
        w_prec = w_rec = w_spec = w_f1 = 0.0

    names = [display_name(c) for c in labels]
    return {
        "test_size": total,
        "accuracy": round(overall_acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_specificity": round(macro_spec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(w_prec, 4),
        "weighted_recall": round(w_rec, 4),
        "weighted_specificity": round(w_spec, 4),
        "weighted_f1": round(w_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm_arr.tolist(),
        "confusion_matrix_labels": list(labels),
        "confusion_matrix_display_labels": names,
    }


def _compute_oof_evaluation(
    pipe: CoinClassifierPipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_orb: Optional[Sequence[np.ndarray]],
    train_sift: Optional[Sequence[np.ndarray]],
    train_coin_ids: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Evaluasi Out-of-Fold (OOF) 5-Fold Group-CV yang bebas kebocoran data."""
    ext_cfg = pipe.extractor.config
    cfg = pipe.training_config
    labels = pipe.class_names

    if train_coin_ids is not None and min(len(set(train_coin_ids[y_train == l])) for l in set(y_train)) >= 2:
        n_splits = min(cfg.n_splits, min(len(set(train_coin_ids[y_train == l])) for l in set(y_train)))
        cv = StratifiedGroupKFold(n_splits=n_splits)
        splits = list(cv.split(X_train, y_train, groups=train_coin_ids))
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.random_state)
        splits = list(cv.split(X_train, y_train))

    y_oof = np.empty_like(y_train)
    k_val = int(pipe.best_params.get("n_neighbors", 5))
    weights_val = str(pipe.best_params.get("weights", "distance"))
    metric_val = str(pipe.best_params.get("metric", "euclidean"))

    for tr_f, va_f in splits:
        parts_tr = [np.asarray(X_train[tr_f], dtype=np.float64)]
        parts_va = [np.asarray(X_train[va_f], dtype=np.float64)]
        blk_sizes, blk_weights = pipe._dense_blocks(parts_tr[0].shape[1])

        if ext_cfg.use_orb and train_orb is not None:
            orb_enc = ORBBoVWEncoder(
                n_clusters=ext_cfg.bovw_clusters, random_state=cfg.random_state
            ).fit([train_orb[i] for i in tr_f])
            b_tr = orb_enc.transform([train_orb[i] for i in tr_f])
            b_va = orb_enc.transform([train_orb[i] for i in va_f])
            parts_tr.append(b_tr)
            parts_va.append(b_va)
            blk_sizes.append(b_tr.shape[1])
            blk_weights.append(0.45)

        if ext_cfg.use_sift and train_sift is not None:
            sift_enc = ORBBoVWEncoder(
                n_clusters=ext_cfg.sift_bovw_clusters, random_state=cfg.random_state
            ).fit([train_sift[i] for i in tr_f])
            s_tr = sift_enc.transform([train_sift[i] for i in tr_f])
            s_va = sift_enc.transform([train_sift[i] for i in va_f])
            parts_tr.append(s_tr)
            parts_va.append(s_va)
            blk_sizes.append(s_tr.shape[1])
            blk_weights.append(0.70)

        Xf_tr = np.hstack(parts_tr)
        Xf_va = np.hstack(parts_va)
        scaler_f = StandardScaler().fit(Xf_tr)
        bw_f = BlockWeightTransformer(tuple(blk_sizes), tuple(blk_weights)).fit(Xf_tr)
        Z_tr0 = bw_f.transform(scaler_f.transform(Xf_tr))
        fisher_f = FisherWeightTransformer(power=ext_cfg.fisher_power).fit(Z_tr0, y_train[tr_f])
        Z_tr = fisher_f.transform(Z_tr0)
        Z_va = fisher_f.transform(bw_f.transform(scaler_f.transform(Xf_va)))

        k_eff = min(k_val, len(tr_f))
        knn_f = SafeKNeighborsClassifier(
            n_neighbors=k_eff, weights=weights_val, metric=metric_val
        ).fit(Z_tr, y_train[tr_f])
        svm_f = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=cfg.random_state,
        ).fit(Z_tr, y_train[tr_f])

        p_hyb = 0.60 * svm_f.predict_proba(Z_va) + 0.40 * knn_f.predict_proba(Z_va)
        y_oof[va_f] = knn_f.classes_[np.argmax(p_hyb, axis=1)]

    cm_oof = confusion_matrix(y_train, y_oof, labels=labels)
    return compute_confusion_metrics(cm_oof, labels)


def evaluate_model(
    pipe: CoinClassifierPipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    test_orb_descriptors: Optional[Sequence[np.ndarray]] = None,
    test_sift_descriptors: Optional[Sequence[np.ndarray]] = None,
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    train_orb_descriptors: Optional[Sequence[np.ndarray]] = None,
    train_sift_descriptors: Optional[Sequence[np.ndarray]] = None,
    train_coin_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluasi pada Hold-out Testing Set (+ OOF Cross-Validation), simpan laporan & plot, kembalikan metrik."""
    cfg = pipe.training_config
    y_pred, _ = pipe.predict_features(
        X_test,
        orb_descriptors=test_orb_descriptors,
        sift_descriptors=test_sift_descriptors,
    )
    labels = pipe.class_names
    names = [display_name(c) for c in labels]

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    summary = compute_confusion_metrics(cm, labels)
    acc = summary["accuracy"]
    macro_f1 = summary["macro_f1"]

    report_rows: List[Dict[str, Any]] = []
    for r in summary["per_class"]:
        report_rows.append({
            "class": r["name"],
            "TP": r["tp"],
            "TN": r["tn"],
            "FP": r["fp"],
            "FN": r["fn"],
            "accuracy": r["accuracy"],
            "precision": r["precision"],
            "recall": r["recall"],
            "specificity": r["specificity"],
            "f1-score": r["f1"],
            "support": r["support"],
        })
    report_rows.append({
        "class": "macro avg",
        "TP": "",
        "TN": "",
        "FP": "",
        "FN": "",
        "accuracy": summary["accuracy"],
        "precision": summary["macro_precision"],
        "recall": summary["macro_recall"],
        "specificity": summary["macro_specificity"],
        "f1-score": summary["macro_f1"],
        "support": summary["test_size"],
    })
    report_rows.append({
        "class": "weighted avg",
        "TP": "",
        "TN": "",
        "FP": "",
        "FN": "",
        "accuracy": summary["accuracy"],
        "precision": summary["weighted_precision"],
        "recall": summary["weighted_recall"],
        "specificity": summary["weighted_specificity"],
        "f1-score": summary["weighted_f1"],
        "support": summary["test_size"],
    })
    try:
        pd.DataFrame(report_rows).to_csv(output_dir / CLASSIFICATION_REPORT_FILE, index=False)
    except PermissionError:
        logger.warning("Berkas '%s' sedang terkunci; lewati penulisan CSV.", CLASSIFICATION_REPORT_FILE)

    save_confusion_matrix(
        y_test, y_pred, labels, names, output_dir / CONFUSION_MATRIX_FILE
    )
    if pipe.f1_vs_k:
        save_f1_vs_k_plot(pipe.f1_vs_k, output_dir / F1_VS_K_FILE)

    def _mark(value: float, target: float) -> str:
        return "OK" if value >= target else "BELUM TERCAPAI"

    report_kwargs = dict(labels=labels, target_names=names, zero_division=0)
    logger.info("=" * 60)
    logger.info("HASIL EVALUASI HOLD-OUT TESTING SET (n=%d)", len(y_test))
    logger.info("Akurasi      : %.4f (target >= %.2f) %s",
                acc, cfg.target_accuracy, _mark(acc, cfg.target_accuracy))
    logger.info("Presisi Makro: %.4f | Recall Makro: %.4f | Spesifisitas Makro: %.4f",
                summary["macro_precision"], summary["macro_recall"], summary["macro_specificity"])
    logger.info("Macro-F1     : %.4f (target >= %.2f) %s",
                macro_f1, cfg.target_macro_f1, _mark(macro_f1, cfg.target_macro_f1))
    logger.info("\n%s", classification_report(y_test, y_pred, digits=4, **report_kwargs))
    logger.info("Confusion Matrix (baris=aktual, kolom=prediksi) %s:\n%s", labels, cm)

    summary["target_met"] = acc >= cfg.target_accuracy and macro_f1 >= cfg.target_macro_f1
    if X_train is not None and y_train is not None:
        summary["cv_oof"] = _compute_oof_evaluation(
            pipe, X_train, y_train, train_orb_descriptors, train_sift_descriptors, train_coin_ids
        )
        logger.info(
            "OOF 5-Fold Group-CV (n=%d) -> Acc=%.4f, Prec=%.4f, Rec=%.4f, Spec=%.4f, F1=%.4f",
            summary["cv_oof"]["test_size"],
            summary["cv_oof"]["accuracy"],
            summary["cv_oof"]["macro_precision"],
            summary["cv_oof"]["macro_recall"],
            summary["cv_oof"]["macro_specificity"],
            summary["cv_oof"]["macro_f1"],
        )
    return summary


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

            bench_labels = sorted(set(y_train) | set(y_test))
            cm_b = confusion_matrix(y_test, y_pred_test, labels=bench_labels)
            bm = compute_confusion_metrics(cm_b, bench_labels)
            rows.append({
                "level": level_name,
                "features": feat_desc,
                "classifier": clf_name,
                "cv_macro_f1": round(float(np.mean(cv_scores)), 4),
                "test_accuracy": bm["accuracy"],
                "test_precision": bm["macro_precision"],
                "test_recall": bm["macro_recall"],
                "test_specificity": bm["macro_specificity"],
                "test_macro_f1": bm["macro_f1"],
            })

        if classes_ref is not None and "KNN" in test_probs and "SVM (RBF)" in test_probs:
            hyb_cv = []
            for (_, va_idx), pk, ps in zip(cv_splits, fold_probs["KNN"], fold_probs["SVM (RBF)"]):
                ph = 0.60 * ps + 0.40 * pk
                hyb_cv.append(f1_score(y_train[va_idx], classes_ref[np.argmax(ph, axis=1)], average="macro"))
            ph_test = 0.60 * test_probs["SVM (RBF)"] + 0.40 * test_probs["KNN"]
            y_pred_hyb = classes_ref[np.argmax(ph_test, axis=1)]
            bench_labels = sorted(set(y_train) | set(y_test))
            cm_h = confusion_matrix(y_test, y_pred_hyb, labels=bench_labels)
            bm_h = compute_confusion_metrics(cm_h, bench_labels)
            rows.append({
                "level": level_name,
                "features": feat_desc,
                "classifier": "Hybrid (SVM + KNN)",
                "cv_macro_f1": round(float(np.mean(hyb_cv)), 4),
                "test_accuracy": bm_h["accuracy"],
                "test_precision": bm_h["macro_precision"],
                "test_recall": bm_h["macro_recall"],
                "test_specificity": bm_h["macro_specificity"],
                "test_macro_f1": bm_h["macro_f1"],
            })

    df_bench = pd.DataFrame(rows)
    try:
        df_bench.to_csv(output_dir / BENCHMARK_FILE, index=False)
    except PermissionError:
        logger.warning("Berkas '%s' sedang terkunci; lewati penulisan CSV.", BENCHMARK_FILE)
    logger.info("Benchmark bertingkat disimpan:\n%s", df_bench.to_string(index=False))
    return rows
