"""
CoinClassifierPipeline: Feature Extractor (HSV + GLCM + ORB-BoVW) ->
StandardScaler -> BlockWeightTransformer -> K-Nearest Neighbors (KNN).

Artefak di ``model_dir``:
    - knn_model.joblib : bundle model KNN, BoVW encoder, & referensi tetangga
    - scaler.joblib    : StandardScaler yang sudah di-fit pada data latih
    - metadata.json    : kelas, fitur, konfigurasi, best params, metrik, benchmark
"""

from __future__ import annotations

import base64
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd

from coin_classifier._sklearn import (
    SVC,
    GridSearchCV,
    KNeighborsClassifier,
    MiniBatchKMeans,
    NotFittedError,
    Pipeline,
    StandardScaler,
    StratifiedGroupKFold,
    StratifiedKFold,
    f1_score,
)
from coin_classifier.config import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    SCALER_FILENAME,
    ExtractorConfig,
    Status,
    TrainingConfig,
    class_slug,
    display_name,
)
from coin_classifier.exceptions import NotACoinError, SegmentationError
from coin_classifier.feature_extractor import CoinFeatureExtractor, ExtractedSample
from coin_classifier.features import (
    BlockWeightTransformer,
    FisherWeightTransformer,
    ORBBoVWEncoder,
    SafeKNeighborsClassifier,
)
from coin_classifier.image_io import PathLike
from coin_classifier.preprocessing import PreprocessedCoin

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Hasil prediksi satu citra beserta tetangga terdekat & artefak visual."""

    image: str
    status: str = Status.SUCCESS.value
    label: Optional[str] = None
    slug: Optional[str] = None
    label_name: Optional[str] = None
    confidence: Optional[float] = None
    confidence_level: Optional[str] = None
    probabilities: Dict[str, float] = field(default_factory=dict)
    features: Dict[str, float] = field(default_factory=dict)
    orb_keypoints: int = 0
    sift_keypoints: int = 0
    neighbors: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: Dict[str, str] = field(default_factory=dict)
    model_info: Dict[str, Any] = field(default_factory=dict)
    timing_ms: Dict[str, float] = field(default_factory=dict)
    message: str = ""

    @property
    def is_success(self) -> bool:
        return self.status == Status.SUCCESS.value

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _encode_png_base64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_jpg_base64(img: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


class CoinClassifierPipeline:
    """Pipeline end-to-end klasifikasi koin jadul berbasis KNN."""

    def __init__(
        self,
        extractor_config: Optional[ExtractorConfig] = None,
        training_config: Optional[TrainingConfig] = None,
    ) -> None:
        self.extractor = CoinFeatureExtractor(extractor_config)
        self.training_config = training_config or TrainingConfig()

        self.scaler: Optional[StandardScaler] = None
        self.block_weight: Optional[BlockWeightTransformer] = None
        self.fisher_weight: Optional[FisherWeightTransformer] = None
        self.model: Optional[KNeighborsClassifier] = None
        self.knn_sub_model: Optional[SafeKNeighborsClassifier] = None
        self.svm_model: Optional[SVC] = None
        self.bovw: Optional[ORBBoVWEncoder] = None
        self.sift_bovw: Optional[ORBBoVWEncoder] = None
        self.best_params: Dict[str, Any] = {}
        self.cv_best_score: Optional[float] = None
        self.f1_vs_k: List[Dict[str, Any]] = []
        self.metrics: Dict[str, Any] = {}
        self.benchmarks: List[Dict[str, Any]] = []
        self.rejection_threshold: Optional[float] = None
        self.max_z_threshold: float = 5.0
        self.max_s_mean: float = 95.0
        self.model_version: str = f"knn-{datetime.now().strftime('%Y-%m-%d')}"

        # Indeks referensi gambar latih asli untuk explainability k-tetangga
        self._ref_features_weighted: Optional[np.ndarray] = None
        self._ref_files: List[str] = []
        self._ref_labels: List[str] = []
        self._ref_coin_ids: List[str] = []
        self._closeup_bundle: Optional[Dict[str, Any]] = None

    @property
    def is_fitted(self) -> bool:
        return (
            self.scaler is not None
            and self.block_weight is not None
            and self.model is not None
        )

    @property
    def class_names(self) -> List[str]:
        self._check_fitted()
        return [str(c) for c in self.model.classes_]

    def _dense_blocks(self, base_dim: int) -> Tuple[List[int], List[float]]:
        """Pisah blok fitur padat (HSV+GLCM+EdgeRim, RadialRing, LBP) dengan bobot terkalibrasi."""
        if base_dim >= 32:
            return [13, 9, base_dim - 22], [1.0, 0.85, 0.70]
        if base_dim >= 23:
            return [13, base_dim - 13], [1.0, 0.70]
        return [base_dim], [1.0]

    # ============================================================== TRAINING
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_orb_descriptors: Optional[Sequence[np.ndarray]] = None,
        train_coin_ids: Optional[np.ndarray] = None,
        train_files: Optional[List[str]] = None,
        train_coins: Optional[List[PreprocessedCoin]] = None,
        train_sift_descriptors: Optional[Sequence[np.ndarray]] = None,
    ) -> GridSearchCV:
        """Latih codebook ORB-BoVW & RootSIFT-BoVW, pembobotan Fisher,
        cari hyperparameter KNN terbaik via CV, hitung kurva F1 vs k,
        dan simpan indeks tetangga latih.
        """
        cfg = self.training_config
        ext_cfg = self.extractor.config

        # 1. Fit ORB-BoVW & RootSIFT-BoVW hanya pada descriptor data latih asli
        parts = [np.asarray(X_train, dtype=np.float64)]
        block_sizes, block_weights = self._dense_blocks(parts[0].shape[1])

        if ext_cfg.use_orb and train_orb_descriptors is not None:
            self.bovw = ORBBoVWEncoder(
                n_clusters=ext_cfg.bovw_clusters,
                random_state=cfg.random_state,
            ).fit(train_orb_descriptors)
            X_bovw = self.bovw.transform(train_orb_descriptors)
            parts.append(X_bovw)
            block_sizes.append(X_bovw.shape[1])
            block_weights.append(0.45)
        else:
            self.bovw = None

        if ext_cfg.use_sift and train_sift_descriptors is not None:
            self.sift_bovw = ORBBoVWEncoder(
                n_clusters=ext_cfg.sift_bovw_clusters,
                random_state=cfg.random_state,
            ).fit(train_sift_descriptors)
            X_sift = self.sift_bovw.transform(train_sift_descriptors)
            parts.append(X_sift)
            block_sizes.append(X_sift.shape[1])
            block_weights.append(0.70)
        else:
            self.sift_bovw = None

        X_fused = np.hstack(parts)
        blk_sizes_t = tuple(block_sizes)
        blk_weights_t = tuple(block_weights)

        # 2. Cross-validation (Group-aware bila coin_ids tersedia)
        cv = self._make_cv(y_train, train_coin_ids)
        cv_splits = list(cv.split(X_fused, y_train, groups=train_coin_ids))

        # Batas atas n_neighbors tidak melebihi jumlah sampel di fold terkecil
        min_fold_train = min(len(tr) for tr, _ in cv_splits)
        grid = {k: list(v) for k, v in cfg.param_grid.items()}
        grid["knn__n_neighbors"] = [
            k for k in grid["knn__n_neighbors"] if k <= min_fold_train
        ]
        if not grid["knn__n_neighbors"]:
            grid["knn__n_neighbors"] = [1]

        estimator = Pipeline([
            ("scaler", StandardScaler()),
            ("block_weight", BlockWeightTransformer(block_sizes=blk_sizes_t, block_weights=blk_weights_t)),
            ("fisher", FisherWeightTransformer(power=ext_cfg.fisher_power)),
            ("knn", SafeKNeighborsClassifier()),
        ])

        search = GridSearchCV(
            estimator=estimator,
            param_grid=grid,
            scoring=cfg.scoring,
            cv=cv_splits,
            n_jobs=cfg.n_jobs,
            refit=False,
            verbose=1,
        )
        search.fit(X_fused, y_train)

        # 3. Aturan PRD v5.0: bila selisih skor CV < 1%, pilih k lebih besar
        best_params, best_score = self._select_stable_params(search)
        self.cv_best_score = float(best_score)

        # 4. Catat kurva Macro-F1 vs k untuk analisis bias-variance
        self.f1_vs_k = self._compute_f1_vs_k(
            X_fused, y_train, cv_splits, blk_sizes_t, blk_weights_t,
            fisher_power=ext_cfg.fisher_power,
            weights=best_params["knn__weights"],
            metric=best_params["knn__metric"],
            k_values=grid["knn__n_neighbors"],
        )

        # 5. Kelompokkan tiap kelas menjadi 2 sub-kelas internal (Sisi Depan vs Belakang)
        y_sub = np.empty(len(y_train), dtype=object)
        if X_fused.shape[1] > 6:
            sc_sub = StandardScaler().fit_transform(X_fused[:, 6:])
            for lbl in sorted(set(y_train)):
                mask_c = y_train == lbl
                if int(np.sum(mask_c)) >= 6:
                    km = MiniBatchKMeans(
                        n_clusters=2, random_state=cfg.random_state, n_init=5
                    )
                    sub_lbls = km.fit_predict(sc_sub[mask_c])
                    y_sub[mask_c] = [f"{lbl}__{s}" for s in sub_lbls]
                else:
                    y_sub[mask_c] = f"{lbl}__0"
        else:
            y_sub[:] = [f"{lbl}__0" for lbl in y_train]
        y_sub_arr = y_sub.astype(str)

        # Siapkan data fit final (opsional: tambah augmentasi rotasi kardinal train-only)
        X_fit, y_fit, y_sub_fit = X_fused, y_train, y_sub_arr
        if cfg.augment_train and train_coins is not None:
            X_aug, y_aug, y_sub_aug = self._build_augmented_train(
                train_coins, y_train, cfg.aug_per_image, cfg.random_state, y_sub_arr
            )
            if len(X_aug) > 0:
                X_fit = np.vstack([X_fused, X_aug])
                y_fit = np.concatenate([y_train, y_aug])
                y_sub_fit = np.concatenate([y_sub_arr, y_sub_aug])
                logger.info(
                    "Augmentasi train-only: +%d sampel rotasi kardinal (total fit=%d).",
                    len(X_aug), len(y_fit),
                )

        # 6. Fit scaler & pembobotan Fisher pada data asli, lalu latih Hybrid SVM + KNN 4/8 kelas
        self.scaler = StandardScaler().fit(X_fused)
        self.block_weight = BlockWeightTransformer(
            block_sizes=blk_sizes_t, block_weights=blk_weights_t
        ).fit(X_fused)
        X_bw_orig = self.block_weight.transform(self.scaler.transform(X_fused))
        self.fisher_weight = FisherWeightTransformer(
            power=ext_cfg.fisher_power
        ).fit(X_bw_orig, y_train)

        self.best_params = {
            k.removeprefix("knn__"): v for k, v in best_params.items()
        }
        Z_fit = self.fisher_weight.transform(
            self.block_weight.transform(
                self.scaler.transform(np.atleast_2d(np.asarray(X_fit, dtype=np.float64)))
            )
        )
        self.model = SafeKNeighborsClassifier(**self.best_params).fit(Z_fit, y_fit)
        self.knn_sub_model = SafeKNeighborsClassifier(**self.best_params).fit(
            Z_fit, y_sub_fit
        )
        self.svm_model = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=cfg.random_state,
        ).fit(Z_fit, y_fit)

        # 7. Simpan indeks referensi gambar asli (non-augmented) untuk UI neighbors
        self._ref_features_weighted = self._transform_to_space(X_fused)
        self._ref_files = list(train_files) if train_files is not None else [
            f"sample_{i}.jpg" for i in range(len(y_train))
        ]
        self._ref_labels = [str(lbl) for lbl in y_train]
        self._ref_coin_ids = [
            str(cid) for cid in (train_coin_ids if train_coin_ids is not None else range(len(y_train)))
        ]

        # 7b. Bangun sub-pipeline KNN khusus foto close-up interior tanpa menggeser model utama
        if train_coins is not None:
            self._closeup_bundle = self._fit_closeup_subpipeline(
                train_coins, y_train, train_coin_ids
            )
            logger.info("Sub-pipeline close-up interior berhasil dilatih.")

        # 8. Hitung ambang rejection lintas coin_id & sebaran fitur logam koin
        cross_thresh = self._estimate_rejection_threshold(
            self._ref_features_weighted, self._ref_coin_ids
        )
        self.rejection_threshold = round(max(18.5, cross_thresh * 1.45), 4)
        n_core = min(13, X_train.shape[1])
        X_core_scaled = self.scaler.transform(X_fused)[:, :n_core]
        max_abs_z_p99 = float(np.percentile(np.max(np.abs(X_core_scaled), axis=1), 99.5))
        self.max_z_threshold = round(max(7.5, max_abs_z_p99 * 1.85), 4)
        s_mean_p99 = float(np.percentile(X_train[:, 2], 99.5))
        self.max_s_mean = round(max(95.0, s_mean_p99 * 1.35), 4)

        logger.info("Best params      : %s", self.best_params)
        logger.info("Best CV Macro-F1 : %.4f", self.cv_best_score)
        logger.info("Rejection thresh : %.4f (max_z=%.2f, max_s=%.1f)",
                    self.rejection_threshold, self.max_z_threshold, self.max_s_mean)
        return search

    def _fit_closeup_subpipeline(
        self,
        coins: List[PreprocessedCoin],
        y_train: np.ndarray,
        train_coin_ids: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        """Latih sub-pipeline KNN khusus crop close-up interior (72%) dan pencahayaan terang."""
        prep = self.extractor.preprocessor
        ext_cfg = self.extractor.config
        cfg = self.training_config
        h_o, w_o = ext_cfg.orb_size
        h_t, w_t = ext_cfg.target_size
        y2, x2 = np.ogrid[:h_o, :w_o]
        m256 = (
            (np.hypot(x2 - (w_o - 1) / 2.0, y2 - (h_o - 1) / 2.0) <= 0.47 * min(h_o, w_o))
            * 255
        ).astype(np.uint8)
        m128 = cv2.resize(m256, (w_t, h_t), interpolation=cv2.INTER_NEAREST)

        def _extract_interior(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            interp = cv2.INTER_AREA if min(img_bgr.shape[:2]) >= w_o else cv2.INTER_LINEAR
            b256 = cv2.resize(img_bgr, (w_o, h_o), interpolation=interp)
            b128 = cv2.resize(b256, (w_t, h_t), interpolation=cv2.INTER_AREA)
            hsv256 = prep.apply_smart_clahe(b256, m256)
            g256 = cv2.cvtColor(cv2.cvtColor(hsv256, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)
            hsv128 = prep.apply_smart_clahe(b128, m128)
            g128 = cv2.cvtColor(cv2.cvtColor(hsv128, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)
            zcoin = PreprocessedCoin(
                bgr=b128,
                hsv=hsv128,
                gray=g128,
                mask=m128,
                gray_orb=g256,
                mask_orb=m256,
                bgr_orb=b256,
            )
            v, _, d, _, sd = self.extractor.extract_from_coin(zcoin)
            return v, d, sd

        vecs, lbls, orb_d, sift_d = [], [], [], []
        base_orb, base_sift, base_indices, cids_base = [], [], [], []
        iy1, iy2 = int(round(h_o * 0.14)), int(round(h_o * 0.86))
        ix1, ix2 = int(round(w_o * 0.14)), int(round(w_o * 0.86))

        for idx_c, (coin, lbl) in enumerate(zip(coins, y_train)):
            src_bgr = (
                coin.bgr_orb
                if coin.bgr_orb is not None
                else cv2.resize(coin.bgr, (w_o, h_o), interpolation=cv2.INTER_LINEAR)
            )
            z184 = src_bgr[iy1:iy2, ix1:ix2]
            if z184.size == 0:
                continue

            cid = str(train_coin_ids[idx_c]) if train_coin_ids is not None else str(idx_c)
            for rot_code in (
                None,
                cv2.ROTATE_90_CLOCKWISE,
                cv2.ROTATE_180,
                cv2.ROTATE_90_COUNTERCLOCKWISE,
            ):
                zr = cv2.rotate(z184, rot_code) if rot_code is not None else z184
                variants = [(zr, False)]
                if rot_code is None:
                    htmp = cv2.cvtColor(zr, cv2.COLOR_BGR2HSV).astype(np.float32)
                    htmp[:, :, 1] = np.clip(htmp[:, :, 1] * 0.60, 0, 255)
                    zr_day = cv2.cvtColor(htmp.astype(np.uint8), cv2.COLOR_HSV2BGR)
                    variants.append(
                        (cv2.resize(zr_day, (120, 120), interpolation=cv2.INTER_AREA), True)
                    )

                for zi, is_daylight in variants:
                    try:
                        v, d, sd = _extract_interior(zi)
                    except SegmentationError:
                        continue
                    row_idx = len(vecs)
                    vecs.append(v)
                    orb_d.append(d)
                    sift_d.append(sd)
                    lbls.append(lbl)
                    if rot_code is None and not is_daylight:
                        base_orb.append(d)
                        base_sift.append(sd)
                        base_indices.append(row_idx)
                        cids_base.append(cid)

        if not vecs or not base_orb:
            return None

        cu_orb = ORBBoVWEncoder(n_clusters=16, random_state=cfg.random_state).fit(base_orb)
        cu_sift = ORBBoVWEncoder(n_clusters=32, random_state=cfg.random_state).fit(base_sift)

        X_base = np.vstack(vecs)
        base_dim = X_base.shape[1]
        X_cu = np.hstack([X_base, cu_orb.transform(orb_d), cu_sift.transform(sift_d)])

        blk_sizes = (6, 7, 9, max(1, base_dim - 22), 16, 32)
        blk_weights = (0.95, 0.90, 0.80, 0.65, 0.45, 0.85)
        cu_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("bw", BlockWeightTransformer(block_sizes=blk_sizes, block_weights=blk_weights)),
            ("fisher", FisherWeightTransformer(power=ext_cfg.fisher_power)),
            ("knn", SafeKNeighborsClassifier(n_neighbors=9, weights="distance", metric="manhattan")),
        ])
        cu_pipe.fit(X_cu, np.array(lbls))

        X_scaled = cu_pipe.named_steps["scaler"].transform(X_cu)
        X_bw = cu_pipe.named_steps["bw"].transform(X_scaled)
        Z_cu = cu_pipe.named_steps["fisher"].transform(X_bw)
        cu_svm = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=cfg.random_state,
        ).fit(Z_cu, np.array(lbls))
        Z_cu_base = Z_cu[base_indices]
        cross_cu = self._estimate_rejection_threshold(
            Z_cu_base, cids_base, k=9, metric="manhattan"
        )
        cu_thresh = round(max(24.0, cross_cu * 1.55), 4)
        tex_end = min(13, base_dim)
        tex_start = 6 if tex_end > 6 else 0
        cu_max_z_p99 = float(
            np.percentile(np.max(np.abs(X_scaled[:, tex_start:tex_end]), axis=1), 99.5)
        )
        cu_max_z = round(max(8.5, cu_max_z_p99 * 1.9), 4)

        return {
            "pipe": cu_pipe,
            "svm": cu_svm,
            "orb": cu_orb,
            "sift": cu_sift,
            "rejection_threshold": cu_thresh,
            "max_z_threshold": cu_max_z,
        }

    def _select_stable_params(
        self, search: GridSearchCV
    ) -> Tuple[Dict[str, Any], float]:
        """Pilih hyperparameter terbaik; jika skor selisih < 1%, pilih k lebih besar."""
        results = pd.DataFrame(search.cv_results_)
        top_score = float(results["mean_test_score"].max())
        near_top = results[results["mean_test_score"] >= top_score - 0.01].copy()

        # Hindari k=1 jika ada kandidat dengan k >= 3 yang nilainya setara (< 1% beda)
        if (near_top["param_knn__n_neighbors"] >= 3).any():
            near_top = near_top[near_top["param_knn__n_neighbors"] >= 3]

        near_top["is_distance"] = (near_top["param_knn__weights"] == "distance").astype(int)
        chosen = near_top.sort_values(
            by=["param_knn__n_neighbors", "is_distance", "mean_test_score"],
            ascending=[False, False, False],
        ).iloc[0]
        return dict(chosen["params"]), float(chosen["mean_test_score"])

    def _compute_f1_vs_k(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_splits: List[Tuple[np.ndarray, np.ndarray]],
        block_sizes: Tuple[int, ...],
        block_weights: Tuple[float, ...],
        fisher_power: float,
        weights: str,
        metric: str,
        k_values: List[int],
    ) -> List[Dict[str, Any]]:
        """Hitung kurva Macro-F1 train vs validasi pada tiap nilai k."""
        curve: List[Dict[str, Any]] = []
        for k in sorted(k_values):
            tr_scores, va_scores = [], []
            for tr_idx, va_idx in cv_splits:
                p = Pipeline([
                    ("scaler", StandardScaler()),
                    ("block_weight", BlockWeightTransformer(block_sizes=block_sizes, block_weights=block_weights)),
                    ("fisher", FisherWeightTransformer(power=fisher_power)),
                    ("knn", SafeKNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)),
                ])
                p.fit(X[tr_idx], y[tr_idx])
                tr_scores.append(f1_score(y[tr_idx], p.predict(X[tr_idx]), average="macro"))
                va_scores.append(f1_score(y[va_idx], p.predict(X[va_idx]), average="macro"))
            curve.append({
                "k": int(k),
                "train_f1": round(float(np.mean(tr_scores)), 4),
                "val_f1": round(float(np.mean(va_scores)), 4),
            })
        return curve

    def _build_augmented_train(
        self,
        coins: List[PreprocessedCoin],
        y_train: np.ndarray,
        aug_per_image: int,
        seed: int,
        y_sub_train: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Buat sampel latih teraugmentasi berbasis rotasi kardinal 90/180/270 deg."""
        rng = np.random.default_rng(seed)
        cardinal_angles = [90.0, 180.0, 270.0]
        vecs, lbls, sub_lbls = [], [], []
        orb_descs, sift_descs = [], []

        for idx_c, (coin, lbl) in enumerate(zip(coins, y_train)):
            sub_lbl = str(y_sub_train[idx_c]) if y_sub_train is not None else f"{lbl}__0"
            chosen_angles = cardinal_angles[:min(aug_per_image, len(cardinal_angles))]
            for idx_a, angle in enumerate(chosen_angles):
                brightness = float(rng.uniform(0.95, 1.05)) if aug_per_image > 3 or idx_a == 0 else 1.0
                aug_coin = self.extractor.preprocessor.augment_coin(
                    coin, angle_deg=angle, brightness=brightness, zoom=1.0
                )
                try:
                    v, _, d, _, sd = self.extractor.extract_from_coin(aug_coin)
                    vecs.append(v)
                    orb_descs.append(d)
                    sift_descs.append(sd)
                    lbls.append(lbl)
                    sub_lbls.append(sub_lbl)
                except SegmentationError:
                    continue

        if not vecs:
            return (
                np.empty((0, len(self.extractor.feature_names))),
                np.empty((0,), dtype=y_train.dtype),
                np.empty((0,), dtype=str),
            )

        X_full = self.build_feature_matrix(
            np.vstack(vecs), orb_descs, sift_descs
        )
        return X_full, np.array(lbls), np.array(sub_lbls, dtype=str)

    def _estimate_rejection_threshold(
        self,
        X_weighted: np.ndarray,
        coin_ids: Sequence[str],
        k: Optional[int] = None,
        metric: Optional[str] = None,
    ) -> float:
        """Estimasi ambang jarak OOD dari jarak antar-sesi (cross coin_id) data latih."""
        k_val = int(k if k is not None else self.best_params.get("n_neighbors", 5))
        metric_val = str(metric if metric is not None else self.best_params.get("metric", "euclidean"))
        cross_means: List[float] = []
        cids_arr = np.asarray(coin_ids)

        for i in range(len(X_weighted)):
            other_mask = cids_arr != cids_arr[i]
            if not np.any(other_mask):
                continue
            diff = X_weighted[other_mask] - X_weighted[i]
            if metric_val == "manhattan":
                dists = np.sum(np.abs(diff), axis=1)
            else:
                dists = np.sqrt(np.sum(diff ** 2, axis=1))
            dists.sort()
            cross_means.append(float(np.mean(dists[: min(k_val, len(dists))])))

        if not cross_means:
            return 10.0
        p99 = float(np.percentile(cross_means, 99.0))
        return round(p99 * 1.40, 4)

    def _make_cv(
        self, y: np.ndarray, groups: Optional[np.ndarray]
    ) -> StratifiedKFold | StratifiedGroupKFold:
        """Buat StratifiedGroupKFold (anti-leakage) atau fallback StratifiedKFold."""
        cfg = self.training_config
        if groups is not None:
            group_counts = [
                len(set(groups[y == lbl])) for lbl in set(y)
            ]
            min_groups = min(group_counts)
            if min_groups >= 2:
                n_splits = min(cfg.n_splits, min_groups)
                return StratifiedGroupKFold(n_splits=n_splits)

        min_count = int(pd.Series(y).value_counts().min())
        if min_count < 2:
            raise ValueError("Setiap kelas minimal butuh 2 sampel latih untuk CV.")
        n_splits = min(cfg.n_splits, min_count)
        return StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=cfg.random_state
        )

    # ============================================================ PREDICTION
    def build_feature_matrix(
        self,
        X_base_in: np.ndarray,
        orb_descriptors: Optional[Sequence[np.ndarray]] = None,
        sift_descriptors: Optional[Sequence[np.ndarray]] = None,
    ) -> np.ndarray:
        """Gabungkan fitur padat dengan blok BoVW ORB dan RootSIFT bila aktif."""
        parts = [np.atleast_2d(np.asarray(X_base_in, dtype=np.float64))]
        if self.bovw is not None and orb_descriptors is not None:
            parts.append(self.bovw.transform(orb_descriptors))
        if self.sift_bovw is not None and sift_descriptors is not None:
            parts.append(self.sift_bovw.transform(sift_descriptors))
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def _transform_to_space(self, X_full: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X_scaled = self.scaler.transform(np.atleast_2d(np.asarray(X_full, dtype=np.float64)))
        X_bw = self.block_weight.transform(X_scaled)
        if self.fisher_weight is not None:
            return self.fisher_weight.transform(X_bw)
        return X_bw

    def _predict_hybrid_proba(
        self, X_space: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Hitung probabilitas Hybrid (60% SVM-RBF + 40% KNN 4-kelas/8-subkelas)."""
        p_knn4 = self.model.predict_proba(X_space)
        classes4 = self.model.classes_
        if self.knn_sub_model is not None:
            p_sub_raw = self.knn_sub_model.predict_proba(X_space)
            p_knn8 = np.zeros_like(p_knn4)
            for j, sub_c in enumerate(self.knn_sub_model.classes_):
                base_c = str(sub_c).split("__")[0]
                matches = np.where(classes4 == base_c)[0]
                if len(matches) > 0:
                    p_knn8[:, int(matches[0])] += p_sub_raw[:, j]
            p_knn = 0.5 * p_knn4 + 0.5 * p_knn8
        else:
            p_knn = p_knn4

        if self.svm_model is not None:
            p_svm = self.svm_model.predict_proba(X_space)
            p_hyb = 0.60 * p_svm + 0.40 * p_knn
        else:
            p_svm = p_knn
            p_hyb = p_knn
        return p_hyb, p_knn, p_svm

    def predict_features(
        self,
        X: np.ndarray,
        orb_descriptors: Optional[Sequence[np.ndarray]] = None,
        sift_descriptors: Optional[Sequence[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prediksi dari fitur mentah (padat atau sudah fused bila descriptor None)."""
        self._check_fitted()
        expected = self.scaler.n_features_in_
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X_arr.shape[1] != expected:
            parts = [X_arr]
            if self.bovw is not None:
                parts.append(
                    self.bovw.transform(orb_descriptors)
                    if orb_descriptors is not None
                    else np.zeros((X_arr.shape[0], self.bovw.n_clusters), dtype=np.float64)
                )
            if self.sift_bovw is not None:
                parts.append(
                    self.sift_bovw.transform(sift_descriptors)
                    if sift_descriptors is not None
                    else np.zeros((X_arr.shape[0], self.sift_bovw.n_clusters), dtype=np.float64)
                )
            X_arr = np.hstack(parts)

        X_space = self._transform_to_space(X_arr)
        proba, _, _ = self._predict_hybrid_proba(X_space)
        return self.model.classes_[np.argmax(proba, axis=1)], proba

    def _find_reference_neighbors(
        self, x_space: np.ndarray, top_k: int
    ) -> List[Dict[str, Any]]:
        """Cari k tetangga terdekat dari sampel latih asli untuk penjelasan."""
        if self._ref_features_weighted is None or not self._ref_files:
            return []

        metric = str(self.best_params.get("metric", "euclidean"))
        diff = self._ref_features_weighted - x_space[0]
        if metric == "manhattan":
            dists = np.sum(np.abs(diff), axis=1)
        else:
            dists = np.sqrt(np.sum(diff ** 2, axis=1))

        order = np.argsort(dists)[:top_k]
        neighbors: List[Dict[str, Any]] = []
        for rank, idx in enumerate(order, start=1):
            lbl = self._ref_labels[idx]
            filepath = self._ref_files[idx]
            neighbors.append({
                "rank": rank,
                "file": filepath,
                "filename": Path(filepath).name,
                "label": lbl,
                "slug": class_slug(lbl),
                "label_name": display_name(lbl),
                "coin_id": self._ref_coin_ids[idx],
                "distance": round(float(dists[idx]), 4),
            })
        return neighbors

    def predict_array(
        self,
        image_bgr: np.ndarray,
        image_name: str = "upload.jpg",
        include_artifacts: bool = False,
    ) -> PredictionResult:
        """Prediksi satu citra BGR langsung dari memori."""
        self._check_fitted()
        t_start = time.perf_counter()
        result = PredictionResult(image=image_name)

        max_dim = self.extractor.config.max_input_dim
        if max_dim and image_bgr is not None and image_bgr.size > 0:
            h, w = image_bgr.shape[:2]
            scale = max_dim / float(max(h, w))
            if scale < 1.0:
                image_bgr = cv2.resize(
                    image_bgr,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )

        try:
            sample: ExtractedSample = self.extractor.extract_sample_from_array(image_bgr)
            if sample.is_closeup:
                mx, my, mw, mh = cv2.boundingRect(sample.mask_full)
                h_img, w_img = image_bgr.shape[:2]
                min_s = min(h_img, w_img)
                cx_m = (mx + mw // 2) if mw > 0 else w_img // 2
                cy_m = (my + mh // 2) if mh > 0 else h_img // 2
                wx0 = int(np.clip(cx_m - min_s // 2, 0, max(0, w_img - min_s)))
                wy0 = int(np.clip(cy_m - min_s // 2, 0, max(0, h_img - min_s)))
                sq_crop = image_bgr[wy0:wy0 + min_s, wx0:wx0 + min_s]
                if min_s > 124:
                    sq_crop = cv2.resize(sq_crop, (120, 120), interpolation=cv2.INTER_AREA)
                sample = self.extractor.extract_closeup_from_square(
                    sq_crop, mask_full=sample.mask_full
                )
        except NotACoinError as exc:
            result.status = Status.NOT_A_COIN.value
            result.message = str(exc)
            return result
        except SegmentationError as exc:
            result.status = Status.SEGMENTATION_FAILED.value
            result.message = str(exc)
            return result
        except (ValueError, OSError) as exc:
            result.status = Status.ERROR.value
            result.message = str(exc)
            return result

        t_cls = time.perf_counter()
        X_fused_main = self.build_feature_matrix(
            sample.base_features.reshape(1, -1),
            [sample.orb_descriptors],
            [sample.sift_descriptors],
        )
        X_space_main = self._transform_to_space(X_fused_main)

        if sample.is_closeup and self._closeup_bundle is not None:
            cu_pipe = self._closeup_bundle["pipe"]
            cu_orb = self._closeup_bundle["orb"]
            cu_sift = self._closeup_bundle["sift"]
            cu_svm = self._closeup_bundle.get("svm")
            X_cu_q = np.hstack([
                sample.base_features.reshape(1, -1),
                cu_orb.transform([sample.orb_descriptors]),
                cu_sift.transform([sample.sift_descriptors]),
            ])
            X_scaled = cu_pipe.named_steps["scaler"].transform(X_cu_q)
            X_bw = cu_pipe.named_steps["bw"].transform(X_scaled)
            X_space = cu_pipe.named_steps["fisher"].transform(X_bw)
            cu_knn = cu_pipe.named_steps["knn"]
            p_knn_row = cu_knn.predict_proba(X_space)[0]
            if cu_svm is not None:
                p_svm_row = cu_svm.predict_proba(X_space)[0]
                proba = 0.55 * p_svm_row + 0.45 * p_knn_row
            else:
                p_svm_row = p_knn_row
                proba = p_knn_row
            best_idx = int(np.argmax(proba))
            pred_label = str(cu_knn.classes_[best_idx])
            confidence = float(proba[best_idx])
            proba_dict = dict(zip(map(str, cu_knn.classes_), map(float, proba)))
            k_neighbors = int(cu_knn.n_neighbors)
            knn_dists, _ = cu_knn.kneighbors(X_space, n_neighbors=k_neighbors)
            mean_dist = float(np.mean(knn_dists[0])) if knn_dists.size else 0.0
            neighbors = self._find_reference_neighbors(X_space_main, k_neighbors)
            rej_thresh = self._closeup_bundle["rejection_threshold"]
            z_thresh = self._closeup_bundle["max_z_threshold"]
        else:
            X_scaled = self.scaler.transform(X_fused_main)
            p_hyb_all, p_knn_all, p_svm_all = self._predict_hybrid_proba(X_space_main)
            proba = p_hyb_all[0]
            p_knn_row = p_knn_all[0]
            p_svm_row = p_svm_all[0]
            best_idx = int(np.argmax(proba))
            pred_label = str(self.model.classes_[best_idx])
            confidence = float(proba[best_idx])
            proba_dict = dict(zip(self.class_names, map(float, proba)))
            k_neighbors = int(self.best_params.get("n_neighbors", 5))
            neighbors = self._find_reference_neighbors(X_space_main, k_neighbors)
            knn_dists, _ = self.model.kneighbors(X_space_main, n_neighbors=k_neighbors)
            mean_dist = float(np.mean(knn_dists[0])) if knn_dists.size else 0.0
            rej_thresh = self.rejection_threshold
            z_thresh = self.max_z_threshold

        # Validasi OOD tahan pencahayaan: evaluasi median Z-score 32D padat & warna logam asli
        dense_end = min(len(self.extractor.feature_names), X_scaled.shape[1])
        med_abs_z = float(np.median(np.abs(X_scaled[0, :dense_end])))
        h_mean_val = float(sample.base_features[0])
        s_mean_val = float(sample.base_features[2])
        s_std_val = float(sample.base_features[3])
        eff_rej_thresh = (
            max(24.0, float(rej_thresh) * 1.30) if rej_thresh is not None else None
        )
        t_cls_ms = (time.perf_counter() - t_cls) * 1000.0
        t_total_ms = (time.perf_counter() - t_start) * 1000.0

        # Tentukan tingkat keyakinan
        if confidence >= 0.70:
            conf_level = "high"
        elif confidence >= 0.50:
            conf_level = "medium"
        else:
            conf_level = "low"

        # Validasi OOD ketat: tolak objek bulat non-koin / tanpa relief / warna non-logam
        ood_reasons: List[str] = []
        if (self.extractor.config.use_orb and sample.orb_keypoints < 15) or (
            self.extractor.config.use_sift and sample.sift_keypoints < 8
        ):
            ood_reasons.append("tidak memiliki detail ukiran/relief koin")
        if eff_rej_thresh is not None and mean_dist > eff_rej_thresh:
            ood_reasons.append(
                f"jarak fitur ({mean_dist:.2f}) di luar sebaran koin ({eff_rej_thresh:.2f})"
            )
        is_off_hue = s_mean_val > 52.0 and not (11.0 <= h_mean_val <= 36.0)
        s_limit = max(220.0, self.max_s_mean) if (11.0 <= h_mean_val <= 36.0) else self.max_s_mean
        is_synthetic_gray_noncoin = s_mean_val < 1.0 and s_std_val < 1.0 and med_abs_z > 2.4
        if (
            med_abs_z > 4.2
            or s_mean_val > s_limit
            or is_off_hue
            or is_synthetic_gray_noncoin
        ):
            ood_reasons.append("karakteristik warna/tekstur bukan logam koin")

        if ood_reasons:
            result.status = Status.NOT_A_COIN.value
            result.message = (
                "Peringatan: Foto yang dimasukkan bukan uang koin jadul yang valid ("
                + "; ".join(ood_reasons)
                + ")."
            )

        result.label = pred_label
        result.slug = class_slug(pred_label)
        result.label_name = display_name(pred_label)
        result.confidence = confidence
        result.confidence_level = conf_level
        result.probabilities = proba_dict
        result.features = dict(zip(self.extractor.feature_names, map(float, sample.base_features)))
        result.orb_keypoints = int(sample.orb_keypoints)
        result.sift_keypoints = int(sample.sift_keypoints)
        result.neighbors = neighbors
        result.model_info = {
            "algorithm": "Hybrid SVM + KNN",
            "classifier_mode": "hybrid_svm_knn",
            "k": k_neighbors,
            "weights": self.best_params.get("weights", "distance"),
            "metric": self.best_params.get("metric", "manhattan"),
            "version": self.model_version,
            "mean_neighbor_distance": round(mean_dist, 4),
            "rejection_threshold": rej_thresh,
            "knn_confidence": round(float(np.max(p_knn_row)), 4),
            "svm_confidence": round(float(np.max(p_svm_row)), 4),
        }
        result.timing_ms = {
            "segmentation": sample.timing_ms["segmentation"],
            "features": sample.timing_ms["features"],
            "classification": round(t_cls_ms, 2),
            "total": round(t_total_ms, 2),
        }

        if include_artifacts:
            masked_crop = cv2.bitwise_and(sample.coin.bgr, sample.coin.bgr, mask=sample.coin.mask)
            result.artifacts = {
                "mask_png_base64": _encode_png_base64(sample.coin.mask),
                "crop_jpg_base64": _encode_jpg_base64(sample.coin.bgr),
                "masked_jpg_base64": _encode_jpg_base64(masked_crop),
            }

        return result

    def predict(
        self, image_path: PathLike, include_artifacts: bool = False
    ) -> PredictionResult:
        """Prediksi satu citra dari path file; aman terhadap input buruk."""
        self._check_fitted()
        try:
            image_bgr = self.extractor.load(image_path)
        except (FileNotFoundError, ValueError, OSError) as exc:
            return PredictionResult(
                image=str(image_path),
                status=Status.ERROR.value,
                message=str(exc),
            )
        return self.predict_array(
            image_bgr, image_name=str(image_path), include_artifacts=include_artifacts
        )

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise NotFittedError(
                "Pipeline belum di-train / di-load. Jalankan train() atau load()."
            )

    # =========================================================== PERSISTENCE
    def save(self, model_dir: PathLike) -> Path:
        """Simpan bundle KNN + BoVW + referensi tetangga, scaler, dan metadata."""
        self._check_fitted()
        out = Path(model_dir)
        out.mkdir(parents=True, exist_ok=True)

        bundle = {
            "model": self.model,
            "knn_sub_model": self.knn_sub_model,
            "svm_model": self.svm_model,
            "block_weight": self.block_weight,
            "fisher_weight": self.fisher_weight,
            "bovw": self.bovw,
            "sift_bovw": self.sift_bovw,
            "ref_features_weighted": self._ref_features_weighted,
            "ref_files": self._ref_files,
            "ref_labels": self._ref_labels,
            "ref_coin_ids": self._ref_coin_ids,
            "rejection_threshold": self.rejection_threshold,
            "max_z_threshold": self.max_z_threshold,
            "max_s_mean": self.max_s_mean,
            "model_version": self.model_version,
            "closeup_bundle": self._closeup_bundle,
        }
        joblib.dump(bundle, out / MODEL_FILENAME)
        joblib.dump(self.scaler, out / SCALER_FILENAME)

        metadata = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "model_version": self.model_version,
            "algorithm": "KNN",
            "class_names": self.class_names,
            "class_display_names": {c: display_name(c) for c in self.class_names},
            "class_slugs": {c: class_slug(c) for c in self.class_names},
            "feature_names": self.extractor.feature_names,
            "orb_bovw_clusters": self.bovw.n_clusters if self.bovw else 0,
            "sift_bovw_clusters": self.sift_bovw.n_clusters if self.sift_bovw else 0,
            "total_feature_dims": int(self.scaler.n_features_in_),
            "extractor_config": self.extractor.config.to_dict(),
            "best_params": self.best_params,
            "cv_best_macro_f1": self.cv_best_score,
            "f1_vs_k": self.f1_vs_k,
            "rejection_threshold": self.rejection_threshold,
            "metrics": self.metrics,
            "benchmarks": self.benchmarks,
        }
        (out / METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        logger.info("Artefak disimpan di: %s", out.resolve())
        return out

    @classmethod
    def load(cls, model_dir: PathLike) -> "CoinClassifierPipeline":
        """Muat pipeline KNN dari ``model_dir``."""
        src = Path(model_dir)
        missing = [
            f for f in (MODEL_FILENAME, SCALER_FILENAME, METADATA_FILENAME)
            if not (src / f).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Artefak model tidak lengkap di '{src.resolve()}': {missing}. "
                "Jalankan model_trainer.py terlebih dahulu."
            )

        metadata = json.loads((src / METADATA_FILENAME).read_text(encoding="utf-8"))
        pipe = cls(ExtractorConfig.from_dict(metadata["extractor_config"]))
        bundle = joblib.load(src / MODEL_FILENAME)

        pipe.scaler = joblib.load(src / SCALER_FILENAME)
        pipe.model = bundle["model"]
        pipe.knn_sub_model = bundle.get("knn_sub_model")
        pipe.svm_model = bundle.get("svm_model")
        pipe.block_weight = bundle["block_weight"]
        pipe.fisher_weight = bundle.get("fisher_weight")
        pipe.bovw = bundle.get("bovw")
        pipe.sift_bovw = bundle.get("sift_bovw")
        pipe._ref_features_weighted = bundle.get("ref_features_weighted")
        pipe._ref_files = bundle.get("ref_files", [])
        pipe._ref_labels = bundle.get("ref_labels", [])
        pipe._ref_coin_ids = bundle.get("ref_coin_ids", [])
        pipe.rejection_threshold = bundle.get("rejection_threshold")
        pipe.max_z_threshold = float(bundle.get("max_z_threshold", 5.0))
        pipe.max_s_mean = float(bundle.get("max_s_mean", 95.0))
        pipe.model_version = bundle.get("model_version", metadata.get("model_version", "knn"))
        pipe._closeup_bundle = bundle.get("closeup_bundle")

        pipe.best_params = metadata.get("best_params", {})
        pipe.cv_best_score = metadata.get("cv_best_macro_f1")
        pipe.f1_vs_k = metadata.get("f1_vs_k", [])
        pipe.metrics = metadata.get("metrics", {})
        pipe.benchmarks = metadata.get("benchmarks", [])

        expected_base = len(pipe.extractor.feature_names)
        expected_bovw = pipe.bovw.n_clusters if pipe.bovw is not None else 0
        expected_sift = pipe.sift_bovw.n_clusters if pipe.sift_bovw is not None else 0
        expected_total = expected_base + expected_bovw + expected_sift
        if pipe.scaler.n_features_in_ != expected_total:
            raise ValueError(
                f"Scaler mengharapkan {pipe.scaler.n_features_in_} fitur, "
                f"extractor menghasilkan {expected_total}. Latih ulang model."
            )
        return pipe
