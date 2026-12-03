"""
Backend REST API (FastAPI) untuk KoinDoeloe - Sistem Klasifikasi Uang Koin Jadul.

Menghubungkan model KNN (HSV + GLCM + ORB-BoVW) dengan frontend React + Vite
serta basis pengetahuan 16 blok di ``backend/data/coin_catalog.json``.
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from coin_classifier.config import Status, class_slug, display_name  # noqa: E402
from coin_classifier.evaluation import compute_confusion_metrics  # noqa: E402
from coin_classifier.pipeline import CoinClassifierPipeline  # noqa: E402

logger = logging.getLogger("koindoeloe_api")

MODEL_DIR = ROOT_DIR / "models"
CATALOG_PATH = ROOT_DIR / "backend" / "data" / "coin_catalog.json"
DATASET_DEFAULT_DIR = ROOT_DIR / "data uang jadul" / "data uang jadul"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

# Foto contoh representatif per sisi koin (obverse & reverse diverifikasi ada di dataset)
SAMPLE_SIDES: Dict[str, Dict[str, str]] = {
    "50-komodo": {
        "default": "IMG_20261005_191704.jpg",
        "reverse": "IMG_20261005_191704.jpg",
        "obverse": "IMG_20261005_192013.jpg",
    },
    "50-cendrawasih": {
        "default": "IMG_20261005_192645.jpg",
        "reverse": "IMG_20261005_192645.jpg",
        "obverse": "IMG_20261005_193145.jpg",
    },
    "1000-kelapa-sawit": {
        "default": "IMG_20261129_211803.jpg",
        "reverse": "IMG_20261129_211803.jpg",
        "obverse": "IMG_20261129_211619.jpg",
    },
}


class AppState:
    pipeline: Optional[CoinClassifierPipeline] = None
    metadata: Dict[str, Any] = {}
    catalog_list: List[Dict[str, Any]] = []
    catalog_by_slug: Dict[str, Dict[str, Any]] = {}
    catalog_by_label: Dict[str, Dict[str, Any]] = {}
    image_index: Dict[str, Path] = {}
    sample_by_slug: Dict[str, Dict[str, Path]] = {}


state = AppState()


def _detect_magic_image(raw: bytes) -> Optional[str]:
    """Verifikasi magic bytes citra (JPEG, PNG, WEBP)."""
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def _build_image_index() -> None:
    """Bangun peta basename -> path file di dataset untuk thumbnail & contoh."""
    state.image_index.clear()
    state.sample_by_slug.clear()

    if not DATASET_DEFAULT_DIR.is_dir():
        return

    for class_dir in sorted(p for p in DATASET_DEFAULT_DIR.iterdir() if p.is_dir()):
        slug = class_slug(class_dir.name)
        imgs = sorted(
            f for f in class_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        for img in imgs:
            state.image_index[img.name] = img
        if imgs:
            side_map = SAMPLE_SIDES.get(slug, {})
            resolved: Dict[str, Path] = {}
            for side_key in ("default", "obverse", "reverse"):
                target_name = side_map.get(side_key)
                resolved[side_key] = next(
                    (f for f in imgs if f.name == target_name), imgs[0]
                )
            state.sample_by_slug[slug] = resolved


@lru_cache(maxsize=256)
def _render_coin_crop_jpeg(path_str: str, size: int = 240, pad_ratio: float = 0.22) -> bytes:
    """Baca citra penuh, deteksi lokasi koin, crop dari resolusi asli, lalu encode ke JPEG."""
    path = Path(path_str)
    img_orig = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_orig is None:
        raise FileNotFoundError(f"Citra tidak dapat didekode: {path.name}")

    h0, w0 = img_orig.shape[:2]
    crop = img_orig
    if state.pipeline is not None:
        try:
            small = img_orig
            if max(h0, w0) > 1024:
                sc_down = 1024.0 / float(max(h0, w0))
                small = cv2.resize(
                    img_orig,
                    (max(1, int(w0 * sc_down)), max(1, int(h0 * sc_down))),
                    interpolation=cv2.INTER_AREA,
                )
            mask = state.pipeline.extractor.preprocessor.segmenter.segment(small)
            sx, sy, sw, sh = cv2.boundingRect(mask)
            scale_x = w0 / float(small.shape[1])
            scale_y = h0 / float(small.shape[0])
            x = int(round(sx * scale_x))
            y = int(round(sy * scale_y))
            w = int(round(sw * scale_x))
            h = int(round(sh * scale_y))
            side = int(max(w, h) * (1.0 + 2.0 * pad_ratio))
            cx, cy = x + w // 2, y + h // 2
            x1 = max(0, cx - side // 2)
            y1 = max(0, cy - side // 2)
            x2 = min(w0, x1 + side)
            y2 = min(h0, y1 + side)
            if (x2 - x1) > 40 and (y2 - y1) > 40:
                crop = img_orig[y1:y2, x1:x2]
        except Exception:
            pass

    ch, cw = crop.shape[:2]
    max_side = max(ch, cw)
    min_output = min(size, 320)
    if max_side > size:
        scale = size / float(max_side)
        crop = cv2.resize(
            crop,
            (max(1, int(cw * scale)), max(1, int(ch * scale))),
            interpolation=cv2.INTER_AREA,
        )
    elif max_side < min_output:
        scale = min_output / float(max_side)
        crop = cv2.resize(
            crop,
            (max(1, int(cw * scale)), max(1, int(ch * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Gagal mengenkode thumbnail JPEG.")
    return buf.tobytes()


def load_resources() -> None:
    """Muat model KNN, metadata, dan katalog koin."""
    _render_coin_crop_jpeg.cache_clear()
    if CATALOG_PATH.is_file():
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        state.catalog_list = catalog
        state.catalog_by_slug = {item["slug"]: item for item in catalog}
        state.catalog_by_label = {item["model_label"]: item for item in catalog}
    else:
        logger.warning("Katalog tidak ditemukan di %s", CATALOG_PATH)

    meta_path = MODEL_DIR / "metadata.json"
    if meta_path.is_file():
        state.metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    try:
        state.pipeline = CoinClassifierPipeline.load(MODEL_DIR)
        logger.info("Pipeline KNN dimuat dari %s", MODEL_DIR)
    except Exception as exc:
        state.pipeline = None
        logger.error("Gagal memuat pipeline KNN: %s", exc)

    _build_image_index()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_resources()
    yield


app = FastAPI(
    title="KoinDoeloe API - Klasifikasi Uang Koin Jadul",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": state.pipeline is not None,
        "model_version": state.metadata.get("model_version", "knn"),
        "classes": len(state.catalog_list),
    }


@app.post("/api/predict")
async def predict(
    image: UploadFile = File(...),
    include_artifacts: bool = Query(True),
    include_neighbors: bool = Query(True),
) -> Dict[str, Any]:
    if state.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail={"error": "MODEL_NOT_READY", "message": "Model klasifikasi belum siap."},
        )

    raw = await image.read()
    if not raw:
        raise HTTPException(
            status_code=400,
            detail={"error": "INVALID_IMAGE", "message": "Berkas gambar kosong."},
        )
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail={"error": "FILE_TOO_LARGE", "message": "Ukuran berkas melebihi batas 10 MB."},
        )

    detected_mime = _detect_magic_image(raw)
    if detected_mime is None or (
        image.content_type and image.content_type.lower() not in ALLOWED_MIME_TYPES
    ):
        raise HTTPException(
            status_code=415,
            detail={
                "error": "UNSUPPORTED_TYPE",
                "message": "Format gambar harus JPG, PNG, atau WEBP.",
            },
        )

    img_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "INVALID_IMAGE", "message": "Berkas gambar tidak dapat dibaca."},
        )

    req_id = str(uuid.uuid4())
    res = state.pipeline.predict_array(
        img_bgr,
        image_name=image.filename or "upload.jpg",
        include_artifacts=include_artifacts,
    )

    if res.status == Status.NOT_A_COIN.value:
        api_status = "not_a_coin"
    elif res.status == Status.SEGMENTATION_FAILED.value:
        api_status = "not_a_coin"
    elif res.status == Status.UNRECOGNIZED.value:
        api_status = "not_a_coin"
    elif res.status == Status.ERROR.value:
        api_status = "error"
    else:
        api_status = "success"

    if api_status in ("not_a_coin", "segmentation_failed", "error"):
        return {
            "request_id": req_id,
            "status": api_status,
            "message": res.message,
            "prediction": None,
            "coin": None,
            "neighbors": [],
            "features": None,
            "artifacts": None,
            "model": state.metadata.get("best_params", {}),
            "timing_ms": res.timing_ms,
        }

    probs_list = sorted(
        [
            {
                "slug": class_slug(lbl),
                "label": lbl,
                "name": state.catalog_by_label.get(lbl, {}).get("identity", {}).get("name")
                or display_name(lbl),
                "probability": round(float(prob), 4),
            }
            for lbl, prob in res.probabilities.items()
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )

    coin_info = state.catalog_by_label.get(res.label or "")
    if coin_info is None and res.slug:
        coin_info = state.catalog_by_slug.get(res.slug)

    neighbors_payload: List[Dict[str, Any]] = []
    if include_neighbors:
        for nb in res.neighbors:
            fname = nb["filename"]
            has_thumb = fname in state.image_index
            neighbors_payload.append({
                "rank": nb["rank"],
                "slug": nb["slug"],
                "name": state.catalog_by_slug.get(nb["slug"], {}).get("identity", {}).get("name")
                or nb["label_name"],
                "coin_id": nb["coin_id"],
                "distance": nb["distance"],
                "thumbnail_url": f"/api/thumbnails/{fname}" if has_thumb else None,
            })

    return {
        "request_id": req_id,
        "status": api_status,
        "message": res.message,
        "prediction": {
            "label": res.label,
            "slug": res.slug,
            "name": (coin_info["identity"]["name"] if coin_info else res.label_name),
            "confidence": round(float(res.confidence or 0.0), 4),
            "confidence_level": res.confidence_level,
            "probabilities": probs_list,
        },
        "coin": coin_info if api_status == "success" else None,
        "neighbors": neighbors_payload,
        "features": {
            "hsv": {
                k: round(float(v), 4)
                for k, v in res.features.items()
                if k.startswith(("H_", "S_", "V_"))
            },
            "glcm": {
                (
                    k.removeprefix("GLCM_")
                    if k.startswith("GLCM_")
                    else (
                        f"radial_{k.removeprefix('RADIAL_')}"
                        if k.startswith("RADIAL_")
                        else f"edge_{k.removeprefix('EDGE_')}"
                    )
                ): round(float(v), 4)
                for k, v in res.features.items()
                if k.startswith(("GLCM_", "EDGE_", "RADIAL_"))
            },
            "orb": {"keypoints": res.orb_keypoints + res.sift_keypoints},
        },
        "artifacts": res.artifacts if include_artifacts else None,
        "model": res.model_info,
        "timing_ms": res.timing_ms,
    }


@app.get("/api/coins")
def list_coins() -> List[Dict[str, Any]]:
    return [
        {
            "slug": item["slug"],
            "model_label": item["model_label"],
            "name": item["identity"]["name"],
            "denomination": item["identity"]["denomination"],
            "emission_year": item["identity"]["emission_year"],
            "color": item["specs"]["color"],
            "material": item["specs"]["material"],
            "origin_region": item["story"]["origin_region"],
            "legal_status": item["legal_status"]["status"],
            "thumbnail_url": f"/api/samples/{item['slug']}",
        }
        for item in state.catalog_list
    ]


@app.get("/api/coins/{slug}")
def get_coin(slug: str) -> Dict[str, Any]:
    coin = state.catalog_by_slug.get(slug)
    if coin is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "NOT_FOUND", "message": f"Koin '{slug}' tidak ditemukan."},
        )
    return coin


def _format_eval_block(block: Dict[str, Any], fallback_labels: List[str]) -> Dict[str, Any]:
    """Pastikan blok evaluasi memiliki Akurasi, Presisi, Recall, Spesifisitas, F1, dan TP/TN/FP/FN lengkap."""
    raw_cm = block.get("confusion_matrix", [])
    raw_labels = block.get("confusion_matrix_labels") or fallback_labels
    if raw_cm and raw_labels and (
        "macro_specificity" not in block
        or not block.get("per_class")
        or "specificity" not in block["per_class"][0]
    ):
        computed = compute_confusion_metrics(np.asarray(raw_cm, dtype=np.int64), list(raw_labels))
        merged = {**computed, **block}
        merged["per_class"] = computed["per_class"]
        for k in (
            "macro_precision",
            "macro_recall",
            "macro_specificity",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_specificity",
            "weighted_f1",
        ):
            merged[k] = computed[k]
        block = merged

    return {
        "test_size": block.get("test_size"),
        "accuracy": block.get("accuracy"),
        "macro_precision": block.get("macro_precision"),
        "macro_recall": block.get("macro_recall"),
        "macro_specificity": block.get("macro_specificity"),
        "macro_f1": block.get("macro_f1"),
        "weighted_precision": block.get("weighted_precision"),
        "weighted_recall": block.get("weighted_recall"),
        "weighted_specificity": block.get("weighted_specificity"),
        "weighted_f1": block.get("weighted_f1"),
        "target_met": block.get("target_met"),
        "per_class": block.get("per_class", []),
        "confusion_matrix": {
            "labels": block.get("confusion_matrix_display_labels")
            or block.get("confusion_matrix_labels", []),
            "matrix": block.get("confusion_matrix", []),
        },
    }


@app.get("/api/model")
def get_model_info() -> Dict[str, Any]:
    if not state.metadata:
        raise HTTPException(
            status_code=503,
            detail={"error": "MODEL_NOT_READY", "message": "Metadata model belum tersedia."},
        )
    metrics = state.metadata.get("metrics", {})
    ds_summary = metrics.get("dataset_summary", {})
    cls_names = state.metadata.get("class_names", [])
    cv_oof_raw = metrics.get("cv_oof")
    return {
        "algorithm": state.metadata.get("algorithm", "KNN"),
        "model_version": state.metadata.get("model_version", "knn"),
        "trained_at": state.metadata.get("created_at"),
        "best_params": state.metadata.get("best_params", {}),
        "cv_macro_f1": state.metadata.get("cv_best_macro_f1"),
        "orb_bovw_clusters": state.metadata.get("orb_bovw_clusters", 0),
        "total_feature_dims": state.metadata.get("total_feature_dims", 10),
        "rejection_threshold": state.metadata.get("rejection_threshold"),
        "f1_vs_k": state.metadata.get("f1_vs_k", []),
        "benchmarks": state.metadata.get("benchmarks", []),
        "test": _format_eval_block(metrics, cls_names),
        "cv_oof": _format_eval_block(cv_oof_raw, cls_names) if isinstance(cv_oof_raw, dict) else None,
        "dataset": {
            "total_images": ds_summary.get("total_images", 245),
            "valid_images": ds_summary.get("valid_images", 245),
            "failed_images": ds_summary.get("failed_images", 0),
            "unique_coins": ds_summary.get("unique_coins", 60),
            "train_images": ds_summary.get("train_images", 200),
            "test_images": ds_summary.get("test_images", 45),
            "classes": ds_summary.get("classes", len(state.catalog_list)),
        },
    }


@app.get("/api/thumbnails/{filename}")
def get_thumbnail(filename: str) -> Response:
    safe_name = Path(filename).name
    path = state.image_index.get(safe_name)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Thumbnail tidak ditemukan."})
    data = _render_coin_crop_jpeg(str(path), 240, 0.20)
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/samples/{slug}")
def get_sample_image(
    slug: str,
    side: str = Query("default", pattern="^(default|obverse|reverse)$"),
) -> Response:
    side_paths = state.sample_by_slug.get(slug)
    if not side_paths:
        raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Sampel koin tidak ditemukan."})
    path = side_paths.get(side) or side_paths.get("default")
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Berkas sampel tidak ditemukan."})
    data = _render_coin_crop_jpeg(str(path), 768, 0.25)
    return Response(content=data, media_type="image/jpeg")


# Optional SPA static serving when frontend/dist has been built
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="spa-assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str) -> Response:
    if full_path.startswith("api/") or full_path == "api":
        raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Endpoint API tidak ditemukan."})
    index_file = FRONTEND_DIST / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Frontend belum di-build."})
    return FileResponse(
        index_file,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )
