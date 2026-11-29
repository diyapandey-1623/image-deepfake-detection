"""
experiments/phone_eval/run_eval_big_suite.py
--------------------------------------------
Steps 3, 4, and 5 evaluation on data/eval_big (1000 real + 1000 fake) and data/phone_real:
- Step 3: Current backend inference on data/eval_big + 1000-resample bootstrap 95% CIs + score histograms
- Step 4a: Plain Kaggle eval_big crop ON vs OFF comparison
- Step 4b/4c: Wide-scene pasted-face test (face ~20-40% of frame area, varied backgrounds & JPEG qualities)
              testing crop ON (margin=0.20), crop OFF, and wider margins (0.40, 0.60, 0.80)
- Step 5: Re-score data/phone_real across every setting
"""

import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from facenet_pytorch import MTCNN
from backend.config import DEVICE, FACE_MARGIN_PERCENT, MODEL_ID
from backend.model.checks import detect_and_crop_faces
from backend.model.inference import HuggingFaceModel
from src.class_config import DECISION_THRESHOLD, get_verdict

OUT_DIR = PROJECT_ROOT / "experiments" / "phone_eval"
EVAL_BIG_DIR = PROJECT_ROOT / "data" / "eval_big"
PHONE_DIR = PROJECT_ROOT / "data" / "phone_real"


def bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 1000, seed: int = 123) -> Dict[str, List[float]]:
    """Computes 95% bootstrap confidence intervals for accuracy, real recall, and fake recall."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = (probs >= DECISION_THRESHOLD).astype(int)
    accs, r_reals, r_fakes = [], [], []
    real_mask_all = (y_true == 0)
    fake_mask_all = (y_true == 1)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        accs.append(float(np.mean(yt == yp)))
        rm = (yt == 0)
        fm = (yt == 1)
        r_reals.append(float(np.mean(yp[rm] == 0)) if np.any(rm) else 0.0)
        r_fakes.append(float(np.mean(yp[fm] == 1)) if np.any(fm) else 0.0)

    return {
        "accuracy_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "real_recall_ci95": [round(float(np.percentile(r_reals, 2.5)), 4), round(float(np.percentile(r_reals, 97.5)), 4)],
        "fake_recall_ci95": [round(float(np.percentile(r_fakes, 2.5)), 4), round(float(np.percentile(r_fakes, 97.5)), 4)],
    }


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, include_hist: bool = False) -> Dict[str, Any]:
    y_pred = (probs >= DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    real_probs = probs[y_true == 0]
    fake_probs = probs[y_true == 1]
    cis = bootstrap_ci(y_true, probs)

    res: Dict[str, Any] = {
        "total": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "real_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "fake_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "precision_fake": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_fake": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "avg_fake_prob_real": round(float(np.mean(real_probs)), 4),
        "avg_fake_prob_fake": round(float(np.mean(fake_probs)), 4),
        **cis,
    }
    if include_hist:
        bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
        r_hist, _ = np.histogram(real_probs, bins=bins)
        f_hist, _ = np.histogram(fake_probs, bins=bins)
        res["score_histogram_bins"] = ["0.0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-1.0"]
        res["real_score_histogram"] = r_hist.tolist()
        res["fake_score_histogram"] = f_hist.tolist()
    return res


def predict_batch(model: HuggingFaceModel, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
    """Runs batched HuggingFaceModel inference matching single-image model.predict()."""
    probs_out: List[float] = []
    for i in range(0, len(images), batch_size):
        chunk = [im.convert("RGB") if im.mode != "RGB" else im for im in images[i:i + batch_size]]
        inputs = model.processor(images=chunk, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            probs = torch.softmax(model.model(**inputs).logits, dim=-1)[:, model.fake_label_id]
        probs_out.extend(round(float(x), 4) for x in probs.cpu().tolist())
    return np.array(probs_out, dtype=np.float64)


def detect_largest_raw_box(img: Image.Image, mtcnn: MTCNN) -> Optional[Tuple[float, float, float, float]]:
    boxes, probs = mtcnn.detect(img)
    if boxes is None or len(boxes) == 0:
        return None
    valid = [(b, p) for b, p in zip(boxes, probs) if p is None or p >= 0.70]
    if not valid:
        return None
    box, _ = max(valid, key=lambda bp: (bp[0][2] - bp[0][0]) * (bp[0][3] - bp[0][1]))
    return tuple(float(v) for v in box)


def crop_with_margin(img: Image.Image, raw_box: Optional[Tuple[float, float, float, float]], margin: float, apply_area_gate: bool = True) -> Tuple[Image.Image, bool]:
    if raw_box is None:
        return img, False
    x1, y1, x2, y2 = raw_box
    iw, ih = img.size
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)
    cx1 = max(0, int(x1 - mx))
    cy1 = max(0, int(y1 - my))
    cx2 = min(iw, int(x2 + mx))
    cy2 = min(ih, int(y2 + my))
    area_ratio = ((cx2 - cx1) * (cy2 - cy1)) / max(1, iw * ih)
    if apply_area_gate and area_ratio > 0.55:
        return img, False
    return img.crop((cx1, cy1, cx2, cy2)), True


def make_natural_background(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """Generates varied natural bokeh/outdoor/indoor color-graded photographic backgrounds."""
    palettes = [
        ((38, 65, 34), (125, 165, 95)),   # foliage green
        ((60, 105, 155), (175, 205, 230)), # daylight sky
        ((95, 78, 62), (185, 162, 138)),   # warm indoor wall / wood
        ((42, 48, 58), (110, 122, 136)),   # overcast neutral street
        ((115, 82, 55), (210, 175, 135)),  # golden hour warm bokeh
    ]
    c1, c2 = palettes[int(rng.integers(0, len(palettes)))]
    yy = np.linspace(0.0, 1.0, h)[:, None]
    xx = np.linspace(0.0, 1.0, w)[None, :]
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    grad = np.clip(0.5 + 0.45 * (np.cos(angle) * (xx - 0.5) + np.sin(angle) * (yy - 0.5)), 0.0, 1.0)
    bg = np.zeros((h, w, 3), dtype=np.float32)
    for ch in range(3):
        bg[:, :, ch] = c1[ch] * (1.0 - grad) + c2[ch] * grad

    # Soft bokeh patches
    for _ in range(int(rng.integers(6, 14))):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        rad = int(rng.integers(max(20, min(w, h) // 10), max(40, min(w, h) // 3)))
        delta = rng.uniform(-35, 35, size=3)
        overlay = bg.copy()
        cv2.circle(overlay, (cx, cy), rad, tuple(np.clip(bg[cy, cx] + delta, 0, 255).tolist()), -1)
        alpha = float(rng.uniform(0.15, 0.40))
        bg = cv2.addWeighted(overlay, alpha, bg, 1.0 - alpha, 0)

    bg = cv2.GaussianBlur(bg, (31, 31), sigmaX=12)
    # Subtle natural camera sensor noise
    bg += rng.normal(0.0, 2.5, size=bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def create_wide_scene_image(face_tile: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Pastes a 256x256 Kaggle face tile onto a larger natural scene so the face is ~20-35% of frame."""
    # Kaggle face itself is ~40% of the 256x256 tile; making tile 50%-82% of canvas area -> face ~20%-33% of canvas
    # Wait: to ensure MTCNN bbox_area_ratio <= 0.55 triggers crop ON reliably (testing wide-scene behavior),
    # choose canvas so tile area is ~28%-48% of frame (canvas ~370..480px; face ~12-20% raw, ~24-40% with margin).
    tile_w, tile_h = face_tile.size  # 256x256
    target_tile_frac = float(rng.uniform(0.28, 0.48))
    canvas_area = (tile_w * tile_h) / target_tile_frac
    aspect = float(rng.choice([0.75, 1.0, 1.333]))
    cw = max(tile_w + 40, int(round(np.sqrt(canvas_area * aspect))))
    ch = max(tile_h + 40, int(round(canvas_area / cw)))

    bg_arr = make_natural_background(rng, cw, ch)
    px = int(rng.integers(0, cw - tile_w + 1))
    py = int(rng.integers(0, ch - tile_h + 1))

    # Feather tile edges smoothly (8px border mask)
    mask = np.ones((tile_h, tile_w), dtype=np.float32)
    feather = 10
    for k in range(feather):
        val = (k + 1) / (feather + 1)
        mask[k, :] = np.minimum(mask[k, :], val)
        mask[tile_h - 1 - k, :] = np.minimum(mask[tile_h - 1 - k, :], val)
        mask[:, k] = np.minimum(mask[:, k], val)
        mask[:, tile_w - 1 - k] = np.minimum(mask[:, tile_w - 1 - k], val)
    mask = mask[:, :, None]

    tile_arr = np.array(face_tile.convert("RGB"), dtype=np.float32)
    roi = bg_arr[py:py + tile_h, px:px + tile_w].astype(np.float32)
    blended = tile_arr * mask + roi * (1.0 - mask)
    bg_arr[py:py + tile_h, px:px + tile_w] = np.clip(blended, 0, 255).astype(np.uint8)

    scene = Image.fromarray(bg_arr)
    q = int(rng.choice([75, 85, 95]))
    buf = io.BytesIO()
    scene.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> None:
    t0 = time.time()
    mtcnn = MTCNN(keep_all=True, device="cpu")
    model = HuggingFaceModel(model_id=MODEL_ID, device=DEVICE)

    real_files = sorted((EVAL_BIG_DIR / "real").iterdir())
    fake_files = sorted((EVAL_BIG_DIR / "fake").iterdir())
    all_files = [(0, p) for p in real_files] + [(1, p) for p in fake_files]
    y_true = np.array([lbl for lbl, _ in all_files], dtype=int)

    # Verify batched vs single-image equivalence on first 6 images
    plain_imgs = []
    for _, p in all_files:
        with Image.open(p) as raw:
            plain_imgs.append(ImageOps.exif_transpose(raw).convert("RGB"))
    single_probs = [model.predict(im)["fake_probability"] for im in plain_imgs[:6]]
    batch_probs_check = predict_batch(model, plain_imgs[:6], batch_size=6).tolist()
    max_diff = max(abs(a - b) for a, b in zip(single_probs, batch_probs_check))
    print(f"[Equivalence Check] max |single - batch| = {max_diff:.6f}")
    assert max_diff < 1e-3

    # --- STEP 3 & 4a: Plain data/eval_big ---
    print(f"\n[Step 3 & 4a] Evaluating plain data/eval_big ({len(plain_imgs)} images)...")
    probs_plain_off = predict_batch(model, plain_imgs, batch_size=32)

    plain_on_imgs = []
    plain_crops_triggered = 0
    for idx, im in enumerate(plain_imgs, 1):
        box = detect_largest_raw_box(im, mtcnn)
        cropped, used = crop_with_margin(im, box, margin=FACE_MARGIN_PERCENT, apply_area_gate=True)
        plain_on_imgs.append(cropped)
        plain_crops_triggered += int(used)
        if idx % 500 == 0:
            print(f"  [Plain MTCNN] {idx}/{len(plain_imgs)} (crops triggered={plain_crops_triggered})")

    probs_plain_on = probs_plain_off if plain_crops_triggered == 0 else predict_batch(model, plain_on_imgs, batch_size=32)
    label_changes_4a = [
        {
            "filename": all_files[i][1].name,
            "true_label": "real" if y_true[i] == 0 else "fake",
            "p_fake_crop_off": float(probs_plain_off[i]),
            "p_fake_crop_on": float(probs_plain_on[i]),
        }
        for i in range(len(y_true))
        if (probs_plain_off[i] >= DECISION_THRESHOLD) != (probs_plain_on[i] >= DECISION_THRESHOLD)
    ]

    step3_metrics = compute_metrics(y_true, probs_plain_on, include_hist=True)
    step4a_off_metrics = compute_metrics(y_true, probs_plain_off, include_hist=False)
    print(f"[Step 3 Plain Current Backend] {json.dumps(step3_metrics)}")
    print(f"[Step 4a] Plain crops triggered={plain_crops_triggered}/2000, label changes={len(label_changes_4a)}")

    # --- STEP 4b & 4c: Wide-scene test ---
    print("\n[Step 4b & 4c] Generating and scoring 2,000 wide-scene images...")
    rng = np.random.default_rng(123)
    wide_imgs = [create_wide_scene_image(im, rng) for im in plain_imgs]
    # Save 4 sample wide-scene images for visual inspection
    wide_sample_dir = OUT_DIR / "wide_scene_samples"
    wide_sample_dir.mkdir(parents=True, exist_ok=True)
    for idx in (0, 1, 1000, 1001):
        wide_imgs[idx].save(wide_sample_dir / f"sample_{idx}_{all_files[idx][1].name}")

    wide_boxes: List[Optional[Tuple[float, float, float, float]]] = []
    wide_face_detected = 0
    for idx, im in enumerate(wide_imgs, 1):
        b = detect_largest_raw_box(im, mtcnn)
        wide_boxes.append(b)
        if b is not None:
            wide_face_detected += 1
        if idx % 500 == 0:
            print(f"  [Wide MTCNN] {idx}/{len(wide_imgs)} (faces detected={wide_face_detected})")

    # Score wide-scene with crop OFF
    probs_wide_off = predict_batch(model, wide_imgs, batch_size=32)
    wide_off_metrics = compute_metrics(y_true, probs_wide_off)
    print(f"  [Wide Crop OFF]       {json.dumps(wide_off_metrics)}")

    # Score wide-scene with crop ON across margins 0.20 (baseline gate), 0.40, 0.60, 0.80 (raw-box gate)
    wide_margin_results: Dict[str, Any] = {}
    for margin, apply_gate in [(0.20, True), (0.40, False), (0.60, False), (0.80, False)]:
        cropped_list = []
        used_cnt = 0
        for im, b in zip(wide_imgs, wide_boxes):
            c_im, used = crop_with_margin(im, b, margin=margin, apply_area_gate=apply_gate)
            cropped_list.append(c_im)
            used_cnt += int(used)
        probs_m = predict_batch(model, cropped_list, batch_size=32)
        m_res = compute_metrics(y_true, probs_m)
        m_res["crops_used"] = used_cnt
        key = f"margin_{margin:.2f}"
        wide_margin_results[key] = m_res
        print(f"  [Wide Crop {key}] {json.dumps(m_res)}")

    # --- STEP 5: Phone photos across all settings ---
    print("\n[Step 5] Scoring data/phone_real across all settings...")
    phone_files = sorted(PHONE_DIR.iterdir())
    phone_imgs = []
    for p in phone_files:
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                buf.seek(0)
                im = Image.open(buf).convert("RGB")
            phone_imgs.append(im)
    phone_boxes = [detect_largest_raw_box(im, mtcnn) for im in phone_imgs]

    phone_settings: Dict[str, Any] = {}
    # Crop OFF
    p_off = predict_batch(model, phone_imgs, batch_size=5)
    phone_settings["crop_off"] = {
        "real_correct": int(sum(x < DECISION_THRESHOLD for x in p_off)),
        "total": len(p_off),
        "accuracy": round(float(np.mean(p_off < DECISION_THRESHOLD)), 4),
        "per_file": [{"filename": phone_files[i].name, "p_fake": float(p_off[i]), "label": get_verdict(float(p_off[i]))} for i in range(len(phone_files))],
    }
    for margin, apply_gate in [(0.20, True), (0.40, False), (0.60, False), (0.80, False)]:
        c_imgs = [crop_with_margin(im, b, margin=margin, apply_area_gate=apply_gate)[0] for im, b in zip(phone_imgs, phone_boxes)]
        pm = predict_batch(model, c_imgs, batch_size=5)
        key = f"margin_{margin:.2f}"
        phone_settings[key] = {
            "real_correct": int(sum(x < DECISION_THRESHOLD for x in pm)),
            "total": len(pm),
            "accuracy": round(float(np.mean(pm < DECISION_THRESHOLD)), 4),
            "per_file": [{"filename": phone_files[i].name, "p_fake": float(pm[i]), "label": get_verdict(float(pm[i]))} for i in range(len(phone_files))],
        }

    # Bootstrap CI on data/small/test baseline too for fair comparison
    baseline_kaggle = json.loads((OUT_DIR / "baseline_kaggle.json").read_text(encoding="utf-8"))

    final_payload = {
        "elapsed_sec": round(time.time() - t0, 1),
        "step3_eval_big_baseline": step3_metrics,
        "step3_comparison_small_test": baseline_kaggle,
        "step4a_plain_crop_off": step4a_off_metrics,
        "step4a_plain_crops_triggered": plain_crops_triggered,
        "step4a_label_changes": label_changes_4a,
        "step4b_wide_faces_detected": wide_face_detected,
        "step4b_wide_crop_off": wide_off_metrics,
        "step4bc_wide_crop_margins": wide_margin_results,
        "step5_phone_real_all_settings": phone_settings,
    }
    (OUT_DIR / "eval_big_report.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(f"\n[Done in {final_payload['elapsed_sec']}s] Saved {OUT_DIR / 'eval_big_report.json'}")


if __name__ == "__main__":
    main()
