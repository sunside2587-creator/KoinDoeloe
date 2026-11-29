"""
Verifikasi live HTTP terhadap server FastAPI (uvicorn) + pipeline ML KNN.
Menjalankan server sementara di port 8765, menguji seluruh endpoint API,
halaman SPA, keakuratan data 3 koin, dan penolakan gambar random/non-koin,
lalu mematikan server dengan bersih.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coin_classifier.config import Status  # noqa: E402
from coin_classifier.dataset import DatasetLoader, group_train_test_split  # noqa: E402
from coin_classifier.pipeline import CoinClassifierPipeline  # noqa: E402


def _multipart_body(field: str, filename: str, data: bytes, mime: str) -> tuple[bytes, str]:
    boundary = f"----KoinDoeloeBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


def _get_json(url: str) -> dict | list:
    with urllib.request.urlopen(url, timeout=10) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _get_bytes(url: str) -> tuple[int, str, bytes]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, resp.headers.get("content-type", ""), resp.read()


def _post_image(url: str, filename: str, data: bytes, mime: str = "image/jpeg") -> tuple[int, dict]:
    body, ctype = _multipart_body("image", filename, data, mime)
    req = urllib.request.Request(
        url, data=body, method="POST", headers={"Content-Type": ctype}
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_pipeline_direct() -> None:
    pipe = CoinClassifierPipeline.load(ROOT / "models")
    rng = np.random.default_rng(42)

    # Non-coin tests
    non_coins = {
        "blank_black": np.zeros((400, 400, 3), dtype=np.uint8),
        "random_noise": rng.integers(0, 255, (500, 500, 3), dtype=np.uint8),
    }
    rect = np.full((500, 700, 3), 230, dtype=np.uint8)
    cv2.rectangle(rect, (150, 100), (550, 400), (40, 80, 160), -1)
    non_coins["rectangle_box"] = rect

    red_circle = np.full((500, 500, 3), 235, dtype=np.uint8)
    cv2.circle(red_circle, (250, 250), 120, (20, 20, 230), -1)
    non_coins["bright_red_circle"] = red_circle

    blue_cap = np.full((500, 500, 3), 235, dtype=np.uint8)
    cv2.circle(blue_cap, (250, 250), 120, (220, 80, 20), -1)
    cv2.circle(blue_cap, (250, 250), 95, (200, 60, 10), 3)
    non_coins["blue_bottle_cap"] = blue_cap

    gray_circle = np.full((500, 500, 3), 235, dtype=np.uint8)
    cv2.circle(gray_circle, (250, 250), 120, (140, 140, 140), -1)
    non_coins["smooth_gray_circle"] = gray_circle

    skin_circle = np.full((500, 500, 3), 230, dtype=np.uint8)
    cv2.circle(skin_circle, (250, 250), 95, (120, 150, 205), -1)
    skin_noise = rng.integers(-20, 20, (500, 500, 3), dtype=np.int16)
    skin_circle = np.clip(skin_circle.astype(np.int16) + skin_noise, 0, 255).astype(np.uint8)
    non_coins["skin_tone_disk"] = skin_circle

    ss_path = Path(
        r"C:\Users\Martrio\.gemini\antigravity\brain\d923100f-0f41-48cf-81e8-7eda28e48423\.user_uploaded\media_1795933384321_6e2f29aa.jpg"
    )
    if ss_path.is_file():
        ss = cv2.imread(str(ss_path))
        rh, rw = ss.shape[:2]
        selfie_box = ss[int(rh * 0.13):int(rh * 0.87), int(rw * 0.59):int(rw * 0.96)]
        non_coins["user_screenshot"] = ss
        non_coins["selfie_full"] = selfie_box
        non_coins["selfie_head_crop"] = selfie_box[
            int(selfie_box.shape[0] * 0.32):int(selfie_box.shape[0] * 0.82),
            int(selfie_box.shape[1] * 0.38):int(selfie_box.shape[1] * 0.88),
        ]
        face_sq = cv2.resize(ss[200:420, 740:920], (200, 200))
        circ_face = np.full((500, 500, 3), 225, dtype=np.uint8)
        cmask = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(cmask, (100, 100), 95, 255, -1)
        circ_face[150:350, 150:350][cmask > 0] = face_sq[cmask > 0]
        non_coins["circ_gray_selfie"] = circ_face

    ss2_path = Path(
        r"C:\Users\Martrio\.gemini\antigravity\brain\d923100f-0f41-48cf-81e8-7eda28e48423\.user_uploaded\media_1795936540049_5ece4bbc.jpg"
    )
    if ss2_path.is_file():
        ss2 = cv2.imread(str(ss2_path))
        non_coins["user_alert_screenshot"] = ss2

    ss3_path = Path(
        r"C:\Users\Martrio\.gemini\antigravity\brain\d923100f-0f41-48cf-81e8-7eda28e48423\.user_uploaded\media_1795946608451_8f0d8f90.jpg"
    )
    if ss3_path.is_file():
        non_coins["latest_ui_screenshot"] = cv2.imread(str(ss3_path))

    ss4_path = Path(
        r"C:\Users\Martrio\.gemini\antigravity\brain\d923100f-0f41-48cf-81e8-7eda28e48423\.user_uploaded\media_1795959798437_576400ef.png"
    )
    if ss4_path.is_file():
        non_coins["crop_preview_ui_ss"] = cv2.imread(str(ss4_path))

    ss5_path = Path(
        r"C:\Users\Martrio\.gemini\antigravity\brain\d923100f-0f41-48cf-81e8-7eda28e48423\.user_uploaded\media_1795959798438_e8b6f490.png"
    )
    if ss5_path.is_file():
        non_coins["crop_alert_ui_ss"] = cv2.imread(str(ss5_path))

    for name, img in non_coins.items():
        res = pipe.predict_array(img, image_name=name)
        assert res.status == Status.NOT_A_COIN.value, f"{name} -> {res.status} ({res.label})"
        print(f"  [ML REJECT OK] {name:22s} -> {res.status}")

    # Test 8 difficult real-world lighting/angle/shadow/background coin scenarios
    seg_ref = pipe.extractor.preprocessor.segmenter
    s_c = pipe.extractor.load(ROOT / "data uang jadul" / "data uang jadul" / "50 cendrawasih" / "IMG_20261129_153747.jpg")
    s_k = pipe.extractor.load(ROOT / "data uang jadul" / "data uang jadul" / "50 komodo" / "IMG_20261129_154826.jpg")
    m_c = seg_ref.segment(s_c)
    xc, yc, wc, hc = cv2.boundingRect(m_c)
    coin_c, coin_m_c = s_c[yc:yc + hc, xc:xc + wc].copy(), m_c[yc:yc + hc, xc:xc + wc].copy()
    m_k = seg_ref.segment(s_k)
    xk, yk, wk, hk = cv2.boundingRect(m_k)

    cool_coin = s_c.copy().astype(np.float32)
    cool_coin[:, :, 0] = np.clip(cool_coin[:, :, 0] * 1.25, 0, 255)
    cool_coin[:, :, 2] = np.clip(cool_coin[:, :, 2] * 0.80, 0, 255)

    studio_coin = np.full((600, 600, 3), 252, dtype=np.uint8)
    gray_c = cv2.cvtColor(coin_c, cv2.COLOR_BGR2GRAY)
    silver_c = np.stack([gray_c, gray_c, gray_c], axis=2).astype(np.uint8)
    cy0, cx0 = (600 - hc) // 2, (600 - wc) // 2
    studio_coin[cy0:cy0 + hc, cx0:cx0 + wc][coin_m_c > 0] = silver_c[coin_m_c > 0]

    cast_shadow = s_c.copy()
    cv2.ellipse(cast_shadow, (xc + int(wc * 0.85), yc + int(hc * 0.60)), (int(wc * 0.48), int(hc * 0.36)), 15, 0, 360, (65, 65, 68), -1)
    cast_shadow[yc:yc + hc, xc:xc + wc][coin_m_c > 0] = coin_c[coin_m_c > 0]

    heavy_shadow = s_k.copy()
    pts_hs = np.array([[xk + wk // 2, yk + hk // 2], [xk + wk + 180, yk + hk // 2 - 40], [xk + wk + 220, yk + hk + 120], [xk + 40, yk + hk + 90]], dtype=np.int32)
    cv2.fillPoly(heavy_shadow, [pts_hs], (95, 95, 100))
    heavy_shadow[yk:yk + hk, xk:xk + wk][m_k[yk:yk + hk, xk:xk + wk] > 0] = s_k[yk:yk + hk, xk:xk + wk][m_k[yk:yk + hk, xk:xk + wk] > 0]

    tilted_coin = cv2.resize(s_c, (s_c.shape[1], int(s_c.shape[0] * 0.72)))

    sh_h, sh_w = s_c.shape[:2]
    wood_desk = np.full((sh_h, sh_w, 3), (75, 115, 155), dtype=np.uint8)
    stripes = (np.sin(np.linspace(0, 50, sh_h))[:, None] * 18 + rng.normal(0, 6, (sh_h, sh_w))).astype(np.int16)
    for c_i in range(3):
        wood_desk[:, :, c_i] = np.clip(wood_desk[:, :, c_i].astype(np.int16) + stripes, 0, 255).astype(np.uint8)
    wood_desk[yc:yc + hc, xc:xc + wc][coin_m_c > 0] = coin_c[coin_m_c > 0]

    blurry_coin = cv2.GaussianBlur(s_c, (9, 9), 2.4)
    glare_lut = np.clip((np.arange(256, dtype=np.float32) - 128.0) * 1.65 + 128.0, 0, 255).astype(np.uint8)
    glare_coin = cv2.LUT(s_k, glare_lut)

    hard_real_coins = {
        "cool_daylight_silver": cool_coin.astype(np.uint8),
        "studio_white_silver": studio_coin,
        "cast_shadow_coin": cast_shadow,
        "heavy_shadow_hough_coin": heavy_shadow,
        "tilted_angle_coin": tilted_coin,
        "wooden_desk_coin": wood_desk,
        "slightly_blurry_coin": blurry_coin,
        "high_contrast_glare_coin": glare_coin,
    }
    for hname, himg in hard_real_coins.items():
        rh_res = pipe.predict_array(himg, image_name=hname)
        assert rh_res.status == Status.SUCCESS.value, f"Hard coin {hname} rejected: {rh_res.status} ({rh_res.message})"
        print(f"  [ML HARD COIN OK] {hname:24s} -> {rh_res.slug} ({(rh_res.confidence or 0):.0%})")

    # Test user's close-up coin crop extracted from media_1795936540049_5ece4bbc.jpg -> 50-cendrawasih!
    if ss2_path.is_file():
        ss2 = cv2.imread(str(ss2_path))
        h2, w2 = ss2.shape[:2]
        user_coin = ss2[int(h2 * 0.303):int(h2 * 0.606), int(w2 * 0.454):int(w2 * 0.598)]
        r_user = pipe.predict_array(user_coin, "user_closeup_50_cendrawasih.jpg")
        assert r_user.status == Status.SUCCESS.value and r_user.slug == "50-cendrawasih", (
            f"User close-up coin failed: {r_user.status} ({r_user.slug}) {r_user.message}"
        )
        print(f"  [ML USER CLOSEUP OK] user_closeup_50 -> {r_user.slug} ({r_user.confidence:.0%})")

    # Test rectangular strip crop (227x497) & striped woven cloth across active 3 coin classes
    sawit_rev = ROOT / "data uang jadul" / "data uang jadul" / "1000 kelapasawit" / "uang 1000 kelapasawit" / "IMG_20261129_211803.jpg"
    sawit_obv = ROOT / "data uang jadul" / "data uang jadul" / "1000 kelapasawit" / "uang 1000 kelapasawit" / "IMG_20261129_211619.jpg"
    if sawit_rev.is_file():
        sw_full = cv2.imdecode(np.fromfile(str(sawit_rev), dtype=np.uint8), cv2.IMREAD_COLOR)
        sw_small = pipe.extractor.load(sawit_rev)
        sw_m = seg_ref.segment(sw_small)
        sc_sw = sw_full.shape[1] / sw_small.shape[1]
        x_s, y_s, w_s, h_s = [int(v * sc_sw) for v in cv2.boundingRect(sw_m)]
        # Rectangular 227x497 strip crop around center of coin
        cx_s, cy_s = x_s + w_s // 2, y_s + h_s // 2
        half_w = max(80, int(w_s * 0.27))
        half_h = max(160, int(h_s * 0.58))
        sw_strip = sw_full[max(0, cy_s - half_h):min(sw_full.shape[0], cy_s + half_h), max(0, cx_s - half_w):min(sw_full.shape[1], cx_s + half_w)]
        sw_strip_227 = cv2.resize(sw_strip, (227, 497), interpolation=cv2.INTER_AREA)
        r_sw_strip = pipe.predict_array(sw_strip_227, "sawit_strip_227x497.jpg")
        assert r_sw_strip.status == Status.SUCCESS.value and r_sw_strip.slug == "1000-kelapa-sawit", (
            f"Sawit strip_227x497 failed: {r_sw_strip.status} ({r_sw_strip.slug}) {r_sw_strip.message}"
        )
        print(f"  [ML SAWITS STRIP OK] strip_227x497 -> {r_sw_strip.slug} ({r_sw_strip.confidence:.0%})")

        # Striped woven cloth background (pad=0.20 and pad=0.02)
        for pad_r in (0.20, 0.02):
            sx_k, sy_k, sw_k, sh_k = cv2.boundingRect(sw_m)
            side_k = int(max(sw_k, sh_k) * (1.0 + 2.0 * pad_r))
            yy_f, xx_f = np.mgrid[:side_k, :side_k]
            fabric = np.full((side_k, side_k, 3), 210, dtype=np.float32)
            weave = np.sin(xx_f * 2.0 * np.pi / 7.0) * 22.0 + np.sin(yy_f * 2.0 * np.pi / 5.0) * 8.0
            for c_i in range(3):
                fabric[:, :, c_i] += weave
            stripe = np.abs((xx_f - side_k * 0.35) + (yy_f - side_k * 0.25) * 0.6) < (side_k * 0.07)
            fabric[stripe] = fabric[stripe] * 0.22
            fabric_u8 = np.clip(fabric, 0, 255).astype(np.uint8)
            ox_k, oy_k = (side_k - sw_k) // 2, (side_k - sh_k) // 2
            fabric_u8[oy_k:oy_k + sh_k, ox_k:ox_k + sw_k][sw_m[sy_k:sy_k + sh_k, sx_k:sx_k + sw_k] > 0] = sw_small[sy_k:sy_k + sh_k, sx_k:sx_k + sw_k][sw_m[sy_k:sy_k + sh_k, sx_k:sx_k + sw_k] > 0]
            r_fab = pipe.predict_array(fabric_u8, f"striped_cloth_sawit_{pad_r}.jpg")
            assert r_fab.status == Status.SUCCESS.value and r_fab.slug == "1000-kelapa-sawit", (
                f"Striped cloth sawit pad={pad_r} gagal: {r_fab.status} ({r_fab.slug}) {r_fab.message}"
            )
            print(f"  [ML STRIPED CLOTH OK] pad={pad_r:.2f} -> {r_fab.slug} ({r_fab.confidence:.0%})")

    # Test Hold-out across all 3 coin classes
    data = DatasetLoader(pipe.extractor, burst_gap_seconds=4).load(
        ROOT / "data uang jadul" / "data uang jadul"
    )
    _, te_idx = group_train_test_split(data, test_size=0.2, random_state=42)
    te_ok = 0
    for idx in te_idx:
        r_te = pipe.predict(data.files[idx])
        if r_te.status == Status.SUCCESS.value and r_te.label == data.y[idx]:
            te_ok += 1
        else:
            print(f"  [HOLDOUT MISS] {data.files[idx]} true={data.y[idx]} got={r_te.label} status={r_te.status}")
    assert (te_ok / len(te_idx)) >= 0.98, f"Holdout {te_ok}/{len(te_idx)}"
    print(f"  [ML HOLDOUT 3-COIN OK] {te_ok}/{len(te_idx)} ({te_ok / len(te_idx):.1%})")

    # Test daytime / sample captures across all 3 classes
    new_samples = [
        ("50-komodo", ROOT / "data uang jadul" / "data uang jadul" / "50 komodo" / "IMG_20261129_154826.jpg"),
        ("50-cendrawasih", ROOT / "data uang jadul" / "data uang jadul" / "50 cendrawasih" / "IMG_20261129_153747.jpg"),
        ("1000-kelapa-sawit", sawit_rev),
        ("1000-kelapa-sawit", sawit_obv),
    ]
    for exp_slug, np_path in new_samples:
        r_new = pipe.predict(np_path)
        assert r_new.status == Status.SUCCESS.value and r_new.slug == exp_slug, (
            f"Sample {np_path.name} gagal: {r_new.status} ({r_new.slug}) {r_new.message}"
        )
        print(f"  [ML SAMPLE OK] {np_path.name:24s} -> {r_new.slug} ({r_new.confidence:.0%})")

    # Test tight crop (pad=0.00), close crop (pad=0.05), padded crop (pad=0.15) & rot90 on all 3 real coins
    crop_samples = [
        ("50-komodo", ROOT / "data uang jadul" / "data uang jadul" / "50 komodo" / "IMG_20261005_191704.jpg"),
        ("50-cendrawasih", ROOT / "data uang jadul" / "data uang jadul" / "50 cendrawasih" / "IMG_20261005_192645.jpg"),
        ("1000-kelapa-sawit", sawit_rev),
        ("1000-kelapa-sawit", sawit_obv),
    ]
    for expected_slug, path in crop_samples:
        full_img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        small = cv2.resize(
            full_img,
            (1024, max(1, int(full_img.shape[0] * (1024 / full_img.shape[1])))),
            interpolation=cv2.INTER_AREA,
        )
        mask = pipe.extractor.preprocessor.segmenter.segment(small)
        sc = full_img.shape[1] / small.shape[1]
        x, y, w, h = [int(v * sc) for v in cv2.boundingRect(mask)]
        for pad, rot90 in [(0.0, False), (0.05, False), (0.15, False), (0.15, True)]:
            side = int(max(w, h) * (1.0 + 2.0 * pad))
            cx, cy = x + w // 2, y + h // 2
            x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
            crop = full_img[y1:min(full_img.shape[0], y1 + side), x1:min(full_img.shape[1], x1 + side)]
            if rot90:
                crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
            r_crop = pipe.predict_array(crop, f"{expected_slug}_pad{pad}_rot{rot90}")
            assert r_crop.status == Status.SUCCESS.value and r_crop.slug == expected_slug, (
                f"Crop {expected_slug} pad={pad} rot={rot90} gagal: {r_crop.status} ({r_crop.slug})"
            )
            print(f"  [ML CROP OK] {expected_slug:18s} pad={pad:.2f} rot90={str(rot90):5s} -> {r_crop.slug} ({r_crop.confidence:.0%})")

        # Test zoomed 72% interior crop (without outer coin rim) in 0 deg & 90 deg
        z_pad = -0.14
        z_side = max(96, int(max(w, h) * (1.0 + 2.0 * z_pad)))
        zcx, zcy = x + w // 2, y + h // 2
        zx1, zy1 = max(0, zcx - z_side // 2), max(0, zcy - z_side // 2)
        z_crop = full_img[zy1:min(full_img.shape[0], zy1 + z_side), zx1:min(full_img.shape[1], zx1 + z_side)]
        for z_rot in (False, True):
            z_in = cv2.rotate(z_crop, cv2.ROTATE_90_CLOCKWISE) if z_rot else z_crop
            r_z = pipe.predict_array(z_in, f"{expected_slug}_zoom_interior_rot{z_rot}")
            assert r_z.status == Status.SUCCESS.value and r_z.slug == expected_slug, (
                f"Zoom interior {expected_slug} rot={z_rot} gagal: {r_z.status} ({r_z.slug}) {r_z.message}"
            )
            print(f"  [ML ZOOM INTERIOR OK] {expected_slug:18s} rot90={str(z_rot):5s} -> {r_z.slug} ({r_z.confidence:.0%})")


def test_live_http() -> None:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8765"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base = "http://127.0.0.1:8765"
        for _ in range(40):
            if proc.poll() is not None:
                out, err = proc.communicate()
                raise RuntimeError(f"uvicorn exited early ({proc.returncode}):\n{err.decode('utf-8', 'ignore')}")
            try:
                h = _get_json(f"{base}/api/health")
                if h.get("model_loaded"):
                    break
            except Exception:
                time.sleep(0.25)
        else:
            proc.terminate()
            _, err = proc.communicate(timeout=3)
            raise RuntimeError(f"Server uvicorn gagal siap dalam 10 detik:\n{err.decode('utf-8', 'ignore')}")

        print(f"  [HTTP OK] /api/health -> {h}")

        # Test SPA routes
        for route in ["/", "/identifikasi", "/katalog", "/katalog/50-komodo", "/metodologi", "/riwayat"]:
            st, ctype, html = _get_bytes(f"{base}{route}")
            html_str = html.decode("utf-8")
            assert st == 200 and "text/html" in ctype and "KoinDoeloe" in html_str and "NUMISMA" not in html_str
        print("  [HTTP OK] All 6 SPA routes return 200 HTML with KoinDoeloe branding")

        # Test catalog & accurate data
        coins = _get_json(f"{base}/api/coins")
        assert len(coins) == 3
        c50_c = _get_json(f"{base}/api/coins/50-cendrawasih")
        assert c50_c["specs"]["diameter_mm"] == 24.0 and c50_c["specs"]["weight_g"] == 6.06
        c1000_ks = _get_json(f"{base}/api/coins/1000-kelapa-sawit")
        assert (
            c1000_ks["identity"]["emission_year"] == "1993"
            and c1000_ks["specs"]["diameter_mm"] == 26.0
            and c1000_ks["specs"]["weight_g"] == 8.6
            and c1000_ks["legal_status"]["exchangeable"] is True
        )
        print("  [HTTP OK] /api/coins & verified coin specs")

        # Test distinct obverse & reverse samples + sample dimensions >= 500x500 + /api/predict on default sample
        for slug in ["50-komodo", "50-cendrawasih", "1000-kelapa-sawit"]:
            _, _, obv = _get_bytes(f"{base}/api/samples/{slug}?side=obverse")
            _, _, rev = _get_bytes(f"{base}/api/samples/{slug}?side=reverse")
            assert len(obv) > 2000 and len(rev) > 2000 and obv != rev
            _, _, samp_bytes = _get_bytes(f"{base}/api/samples/{slug}")
            samp_img = cv2.imdecode(np.frombuffer(samp_bytes, np.uint8), cv2.IMREAD_COLOR)
            assert samp_img is not None and samp_img.shape[1] >= 500 and samp_img.shape[0] >= 500, (
                f"Sample {slug} terlalu kecil: {None if samp_img is None else samp_img.shape[:2]}"
            )
            st_samp, res_samp = _post_image(f"{base}/api/predict", f"sample-{slug}.jpg", samp_bytes)
            assert st_samp == 200 and res_samp["status"] == "success" and res_samp["prediction"]["slug"] == slug, (
                f"Sample {slug} gagal predict: {res_samp}"
            )
        print("  [HTTP OK] Distinct high-res samples (>=500px) and sample predictions pass for all 3 coins")

        # Test /api/model
        m = _get_json(f"{base}/api/model")
        assert m["algorithm"] == "KNN" and m["test"]["macro_f1"] >= 0.85
        print(f"  [HTTP OK] /api/model -> acc={m['test']['accuracy']}, f1={m['test']['macro_f1']}")

        # Test /api/predict for all 3 real coins
        test_files = [
            ("50-komodo", ROOT / "data uang jadul" / "data uang jadul" / "50 komodo" / "IMG_20261005_191704.jpg"),
            ("50-cendrawasih", ROOT / "data uang jadul" / "data uang jadul" / "50 cendrawasih" / "IMG_20261005_192645.jpg"),
            ("1000-kelapa-sawit", ROOT / "data uang jadul" / "data uang jadul" / "1000 kelapasawit" / "uang 1000 kelapasawit" / "IMG_20261129_211803.jpg"),
            ("1000-kelapa-sawit", ROOT / "data uang jadul" / "data uang jadul" / "1000 kelapasawit" / "uang 1000 kelapasawit" / "IMG_20261129_211619.jpg"),
        ]
        for expected_slug, path in test_files:
            st, res = _post_image(f"{base}/api/predict", path.name, path.read_bytes())
            assert st == 200 and res["status"] == "success", f"{path.name}: {res}"
            assert res["prediction"]["slug"] == expected_slug
            assert res["coin"]["slug"] == expected_slug
            print(f"  [PREDICT COIN OK] {path.name:24s} -> {res['prediction']['slug']} ({res['prediction']['confidence']:.0%})")

        # Test /api/predict for random non-coin image (design-web.jpg)
        design_bytes = (ROOT / "design-web.jpg").read_bytes()
        st, res_rand = _post_image(f"{base}/api/predict", "design-web.jpg", design_bytes)
        assert st == 200 and res_rand["status"] == "not_a_coin" and res_rand["coin"] is None
        print(f"  [PREDICT RANDOM OK] design-web.jpg -> {res_rand['status']}: {res_rand['message']}")

        # Test /api/predict for selfie screenshot -> not_a_coin
        ss1_path = Path(
            r"C:\Users\Martrio\.gemini\antigravity\brain\d923100f-0f41-48cf-81e8-7eda28e48423\.user_uploaded\media_1795933384321_6e2f29aa.jpg"
        )
        if ss1_path.is_file():
            st_s, res_s = _post_image(f"{base}/api/predict", "selfie_ss.jpg", ss1_path.read_bytes())
            assert st_s == 200 and res_s["status"] == "not_a_coin" and res_s["coin"] is None
            print(f"  [PREDICT SELFIE OK] selfie_ss.jpg -> {res_s['status']}")

        # Test /api/predict for user_closeup_50 extracted from screenshot -> 50-cendrawasih
        ss2_path = Path(
            r"C:\Users\Martrio\.gemini\antigravity\brain\d923100f-0f41-48cf-81e8-7eda28e48423\.user_uploaded\media_1795936540049_5ece4bbc.jpg"
        )
        if ss2_path.is_file():
            ss2 = cv2.imread(str(ss2_path))
            h2, w2 = ss2.shape[:2]
            user_coin = ss2[int(h2 * 0.303):int(h2 * 0.606), int(w2 * 0.454):int(w2 * 0.598)]
            ok_enc, enc_buf = cv2.imencode(".jpg", user_coin)
            assert ok_enc
            st_u, res_u = _post_image(f"{base}/api/predict", "user_closeup_50.jpg", enc_buf.tobytes())
            assert st_u == 200 and res_u["status"] == "success" and res_u["prediction"]["slug"] == "50-cendrawasih", res_u
            print(f"  [PREDICT USER CLOSEUP OK] user_closeup_50 -> {res_u['prediction']['slug']} ({res_u['prediction']['confidence']:.0%})")

        # Test /api/predict for rectangular strip_227x497 crop of 1000-kelapa-sawit
        sawit_rev = ROOT / "data uang jadul" / "data uang jadul" / "1000 kelapasawit" / "uang 1000 kelapasawit" / "IMG_20261129_211803.jpg"
        if sawit_rev.is_file():
            sw_full = cv2.imdecode(np.fromfile(str(sawit_rev), dtype=np.uint8), cv2.IMREAD_COLOR)
            h_f, w_f = sw_full.shape[:2]
            cx_f, cy_f = w_f // 2, h_f // 2
            hw, hh = max(120, int(w_f * 0.14)), max(260, int(h_f * 0.30))
            sw_strip = cv2.resize(
                sw_full[max(0, cy_f - hh):min(h_f, cy_f + hh), max(0, cx_f - hw):min(w_f, cx_f + hw)],
                (227, 497),
                interpolation=cv2.INTER_AREA,
            )
            ok4, buf4 = cv2.imencode(".jpg", sw_strip)
            assert ok4
            st4, res4 = _post_image(f"{base}/api/predict", "sawit_strip_227x497.jpg", buf4.tobytes())
            assert st4 == 200 and res4["status"] == "success" and res4["prediction"]["slug"] == "1000-kelapa-sawit", res4
            print(f"  [PREDICT SAWITS STRIP OK] strip_227x497 -> {res4['prediction']['slug']} ({res4['prediction']['confidence']:.0%})")

        # Test invalid mime type -> 415
        st_bad, _ = _post_image(f"{base}/api/predict", "notes.txt", b"hello world", mime="text/plain")
        assert st_bad == 415
        print("  [PREDICT INVALID MIME OK] -> HTTP 415")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    test_pipeline_direct()
    test_live_http()
    print("ALL END-TO-END VERIFICATIONS PASSED!")
