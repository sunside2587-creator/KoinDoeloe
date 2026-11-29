"""
Loader dataset: ekstraksi fitur massal, penugasan ``coin_id`` anti-leakage,
pembuatan ``metadata_dataset.csv`` (PRD v5.0), dan group-aware split.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from coin_classifier.config import SUPPORTED_EXTENSIONS, Status
from coin_classifier.exceptions import SegmentationError
from coin_classifier.feature_extractor import CoinFeatureExtractor
from coin_classifier.image_io import PathLike
from coin_classifier.preprocessing import PreprocessedCoin

logger = logging.getLogger(__name__)

_TS_RE = re.compile(r"(\d{8})_(\d{2})(\d{2})(\d{2})")

_CLASS_META: Dict[str, Dict[str, str]] = {
    "50 komodo": {"denomination": "50", "version": "komodo", "year": "1991", "prefix": "K50KM"},
    "50 cendrawasih": {"denomination": "50", "version": "cendrawasih", "year": "1971", "prefix": "K50CD"},
    "1000 kelapasawit": {"denomination": "1000", "version": "kelapa_sawit", "year": "1993", "prefix": "K1000KS"},
    "1000 kelapa sawit": {"denomination": "1000", "version": "kelapa_sawit", "year": "1993", "prefix": "K1000KS"},
    "100 koin": {"denomination": "100", "version": "rumah_gadang", "year": "1978", "prefix": "K100RG"},
    "100 rumah gadang": {"denomination": "100", "version": "rumah_gadang", "year": "1978", "prefix": "K100RG"},
    "100 karapan sapi": {"denomination": "100", "version": "karapan_sapi", "year": "1991", "prefix": "K100KS"},
}


def _extract_timestamp_seconds(filepath: str) -> Optional[int]:
    """Ekstrak kunci waktu terurut dari pola nama file kamera ``YYYYMMDD_HHMMSS``."""
    m = _TS_RE.search(Path(filepath).name)
    if not m:
        return None
    date_int = int(m.group(1))
    hh, mm, ss = int(m.group(2)), int(m.group(3)), int(m.group(4))
    return date_int * 100000 + hh * 3600 + mm * 60 + ss


def assign_coin_ids(
    files: List[str],
    labels: List[str],
    gap_seconds: int = 4,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Kelompokkan foto burst berdekatan menjadi satu ``coin_id`` anti-leakage.

    Foto dengan selisih timestamp <= ``gap_seconds`` di kelas yang sama
    dianggap berasal dari koin fisik / sesi burst yang sama sehingga tidak
    pernah terpecah antara data latih dan data uji.
    """
    n = len(files)
    coin_ids = [""] * n
    session_ids = [""] * n
    unique_labels = sorted(set(labels))

    for lbl in unique_labels:
        meta = _CLASS_META.get(lbl, {"prefix": "COIN"})
        prefix = meta["prefix"]
        indices = [i for i, l in enumerate(labels) if l == lbl]
        ts_pairs = [(i, _extract_timestamp_seconds(files[i])) for i in indices]

        ts_valid = sorted([(i, s) for i, s in ts_pairs if s is not None], key=lambda t: (t[1], files[t[0]]))
        non_ts = sorted([i for i, s in ts_pairs if s is None], key=lambda i: files[i])

        group_num = 0
        prev_sec: Optional[int] = None
        for idx, sec in ts_valid:
            if prev_sec is None or (sec - prev_sec) > gap_seconds:
                group_num += 1
            coin_ids[idx] = f"{prefix}-{group_num:02d}"
            session_ids[idx] = f"S-{prefix}-{group_num:02d}"
            prev_sec = sec

        for idx in non_ts:
            group_num += 1
            coin_ids[idx] = f"{prefix}-{group_num:02d}"
            session_ids[idx] = f"S-{prefix}-{group_num:02d}"

    rows = []
    for file, lbl, cid, sid in zip(files, labels, coin_ids, session_ids):
        meta = _CLASS_META.get(lbl, {"denomination": "unknown", "version": lbl, "year": ""})
        rows.append({
            "file": file,
            "coin_id": cid,
            "label": lbl,
            "denomination": meta["denomination"],
            "version": meta["version"],
            "year": meta["year"],
            "side": "mixed",
            "condition": "circulated",
            "session_id": sid,
        })
    return np.array(coin_ids), pd.DataFrame(rows)


@dataclass
class FeatureDataset:
    """Hasil ekstraksi fitur massal beserta descriptor ORB/RootSIFT dan grup ``coin_id``."""

    X: np.ndarray               # (N, 23) fitur HSV + GLCM + EdgeRim + LBP
    y: np.ndarray               # (N,)   label = nama folder kelas
    files: List[str]            # (N,)   path relatif citra valid
    coin_ids: np.ndarray        # (N,)   group ID anti-leakage
    orb_descriptors: List[np.ndarray]
    orb_keypoints: List[int]
    sift_descriptors: List[np.ndarray]
    sift_keypoints: List[int]
    coins: List[PreprocessedCoin]
    report: pd.DataFrame        # status ekstraksi tiap file
    metadata_df: pd.DataFrame   # metadata_dataset.csv sesuai PRD v5.0
    feature_names: List[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        """Gabungkan label, coin_id, jumlah keypoint ORB, dan fitur dasar."""
        df = pd.DataFrame(self.X, columns=self.feature_names)
        df.insert(0, "orb_keypoints", self.orb_keypoints)
        df.insert(0, "coin_id", self.coin_ids)
        df.insert(0, "label", self.y)
        df.insert(0, "file", self.files)
        return df


def group_train_test_split(
    dataset: FeatureDataset,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pisah train/test berdasarkan ``coin_id`` secara terstratifikasi menurut sesi tanggal.

    Memastikan sesi pemotretan lama maupun sesi pemotretan baru (tanggal berbeda)
    keduanya terwakili di Train dan Hold-out Test tanpa kebocoran ``coin_id``.
    """
    rng = np.random.default_rng(random_state)
    train_idx: List[int] = []
    test_idx: List[int] = []

    def _date_key(filepath: str) -> str:
        m = _TS_RE.search(Path(filepath).name)
        return m.group(1) if m else "other"

    for lbl in sorted(set(dataset.y)):
        cls_indices = [i for i, y_val in enumerate(dataset.y) if y_val == lbl]
        cls_groups = sorted({str(dataset.coin_ids[i]) for i in cls_indices})
        if len(cls_groups) < 2:
            raise ValueError(
                f"Kelas '{lbl}' hanya memiliki {len(cls_groups)} grup coin_id; "
                "minimal 2 grup diperlukan untuk group-aware split."
            )

        by_date: Dict[str, List[str]] = {}
        for g in cls_groups:
            first_idx = next(i for i in cls_indices if str(dataset.coin_ids[i]) == g)
            d_key = _date_key(dataset.files[first_idx])
            by_date.setdefault(d_key, []).append(g)

        test_groups: set[str] = set()
        if len(by_date) > 1:
            for d_key in sorted(by_date):
                d_groups = list(by_date[d_key])
                if len(d_groups) < 2:
                    continue
                rng.shuffle(d_groups)
                n_te = max(1, round(len(d_groups) * test_size))
                n_te = min(n_te, len(d_groups) - 1)
                test_groups.update(d_groups[:n_te])

        if not test_groups:
            shuffled_groups = list(cls_groups)
            rng.shuffle(shuffled_groups)
            n_test_groups = max(2 if len(cls_groups) >= 5 else 1, round(len(cls_groups) * test_size))
            n_test_groups = min(n_test_groups, len(cls_groups) - 1)
            test_groups = set(shuffled_groups[:n_test_groups])

        for i in cls_indices:
            if str(dataset.coin_ids[i]) in test_groups:
                test_idx.append(i)
            else:
                train_idx.append(i)

    train_arr = np.array(sorted(train_idx), dtype=int)
    test_arr = np.array(sorted(test_idx), dtype=int)

    overlap = set(dataset.coin_ids[train_arr]) & set(dataset.coin_ids[test_arr])
    assert not overlap, f"Data leakage terdeteksi pada coin_id: {overlap}"
    return train_arr, test_arr


class DatasetLoader:
    """Memindai folder dataset dan mengekstraksi fitur HSV, GLCM, dan ORB."""

    def __init__(self, extractor: CoinFeatureExtractor, burst_gap_seconds: int = 4) -> None:
        self.extractor = extractor
        self.burst_gap_seconds = burst_gap_seconds

    def load(self, dataset_dir: PathLike) -> FeatureDataset:
        """Ekstraksi fitur seluruh citra valid.

        Citra yang gagal segmentasi dilewati dan dicatat di ``report``.
        """
        root = Path(dataset_dir)
        class_dirs = self._find_class_dirs(root)

        features: List[np.ndarray] = []
        labels: List[str] = []
        files: List[str] = []
        orb_descs: List[np.ndarray] = []
        orb_kps: List[int] = []
        sift_descs: List[np.ndarray] = []
        sift_kps: List[int] = []
        coins: List[PreprocessedCoin] = []
        records: List[Dict[str, object]] = []

        for class_dir in class_dirs:
            class_files = self._list_images(class_dir)
            logger.info("Kelas '%s': %d file.", class_dir.name, len(class_files))
            for file in class_files:
                record = self._process_file(
                    file,
                    class_dir.name,
                    features,
                    labels,
                    files,
                    orb_descs,
                    orb_kps,
                    sift_descs,
                    sift_kps,
                    coins,
                )
                records.append(record)

        report = pd.DataFrame(records)
        self._validate(labels)

        coin_ids, metadata_df = assign_coin_ids(
            files, labels, gap_seconds=self.burst_gap_seconds
        )
        logger.info(
            "Ekstraksi selesai: %d valid (%d grup coin_id), %d dilewati.",
            len(labels), len(set(coin_ids)), len(records) - len(labels),
        )

        return FeatureDataset(
            X=np.vstack(features),
            y=np.array(labels),
            files=files,
            coin_ids=coin_ids,
            orb_descriptors=orb_descs,
            orb_keypoints=orb_kps,
            sift_descriptors=sift_descs,
            sift_keypoints=sift_kps,
            coins=coins,
            report=report,
            metadata_df=metadata_df,
            feature_names=self.extractor.feature_names,
        )

    @staticmethod
    def _find_class_dirs(root: Path) -> List[Path]:
        if not root.is_dir():
            raise FileNotFoundError(
                f"Folder dataset tidak ditemukan: '{root.resolve()}'. "
                "Pastikan folder dataset berisi subfolder per kelas."
            )
        class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        if len(class_dirs) < 2:
            raise ValueError(f"Dataset '{root}' minimal harus berisi 2 folder kelas.")
        return class_dirs

    @staticmethod
    def _list_images(class_dir: Path) -> List[Path]:
        return sorted(
            f for f in class_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    def _process_file(
        self,
        file: Path,
        label: str,
        features: List[np.ndarray],
        labels: List[str],
        files: List[str],
        orb_descs: List[np.ndarray],
        orb_kps: List[int],
        sift_descs: List[np.ndarray],
        sift_kps: List[int],
        coins: List[PreprocessedCoin],
    ) -> Dict[str, object]:
        """Ekstraksi satu file; mengembalikan record status."""
        record: Dict[str, object] = {
            "file": str(file),
            "label": label,
            "status": Status.SUCCESS.value,
            "orb_keypoints": 0,
            "sift_keypoints": 0,
            "message": "",
        }
        try:
            sample = self.extractor.extract_sample_from_path(file)
            features.append(sample.base_features)
            labels.append(label)
            files.append(str(file))
            orb_descs.append(sample.orb_descriptors)
            orb_kps.append(sample.orb_keypoints)
            sift_descs.append(sample.sift_descriptors)
            sift_kps.append(sample.sift_keypoints)
            coins.append(sample.coin)
            record["orb_keypoints"] = sample.orb_keypoints
            record["sift_keypoints"] = sample.sift_keypoints
        except SegmentationError as exc:
            record.update(status=Status.SEGMENTATION_FAILED.value, message=str(exc))
            logger.warning("[SKIP] %s -> %s", file.name, exc)
        except (ValueError, OSError) as exc:
            record.update(status=Status.ERROR.value, message=str(exc))
            logger.warning("[SKIP] %s -> %s", file.name, exc)
        return record

    @staticmethod
    def _validate(labels: List[str]) -> None:
        if not labels:
            raise ValueError("Tidak ada satu pun citra yang berhasil diekstraksi.")
        if len(set(labels)) < 2:
            raise ValueError("Sampel valid hanya berasal dari < 2 kelas.")
