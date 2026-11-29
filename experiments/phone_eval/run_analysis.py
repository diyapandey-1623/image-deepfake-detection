"""
experiments/phone_eval/run_analysis.py
--------------------------------------
Read-only diagnostic pipeline for Steps 1, 2, and 3:
- Step 1: Baseline evaluation on data/small/test and data/phone_real/
- Step 2: Image & EXIF inspection across phone_real, Kaggle train real, and Kaggle train fake
- Step 3: Controlled ablation experiments & Grad-CAM inspection on phone_real
"""

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import ExifTags, Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from facenet_pytorch import MTCNN
from backend.config import DEVICE, FACE_MARGIN_PERCENT, MODEL_ID
from backend.model.checks import check_metadata, detect_and_crop_faces
from backend.model.inference import HuggingFaceModel
from src.class_config import DECISION_THRESHOLD, get_verdict
from src.vit_transforms import get_vit_transform

OUT_DIR = PROJECT_ROOT / "experiments" / "phone_eval"
GRADCAM_DIR = OUT_DIR / "gradcam"

# Standard IJG JPEG luminance quantization table (quality=50 baseline)
_STD_LUMA_Q50 = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)


def estimate_jpeg_quality(img: Image.Image) -> Optional[int]:
    """Estimates IJG JPEG quality (1-100) from luminance quantization table 0."""
    qtables = getattr(img, "quantization", None)
    if not qtables or 0 not in qtables:
        return None
    q0 = np.array(qtables[0], dtype=np.float32).reshape(8, 8)
    if np.all(q0 == 1):
        return 100
    best_q = 50
    best_err = float("inf")
    for q in range(1, 101):
        s = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
        cand = np.floor((_STD_LUMA_Q50 * s + 50.0) / 100.0)
        cand = np.clip(cand, 1.0, 255.0)
        err = float(np.mean(np.abs(cand - q0)))
        if err < best_err:
            best_err = err
            best_q = q
    return int(best_q)


def extract_exif_summary(raw_image: Image.Image) -> Dict[str, Any]:
    """Extracts relevant EXIF/metadata tags including orientation, software, HDR, and filter hints."""
    summary: Dict[str, Any] = {
        "orientation": 1,
        "has_exif": False,
        "software": None,
        "make": None,
        "model": None,
        "hdr_or_filter_hints": [],
        "raw_info_keys": sorted(str(k) for k in raw_image.info.keys()),
    }
    try:
        exif = raw_image.getexif()
        if exif and len(exif) > 0:
            summary["has_exif"] = True
            named = {ExifTags.TAGS.get(tid, str(tid)): val for tid, val in exif.items()}
            summary["orientation"] = int(named.get("Orientation", 1) or 1)
            summary["software"] = str(named.get("Software")) if named.get("Software") else None
            summary["make"] = str(named.get("Make")) if named.get("Make") else None
            summary["model"] = str(named.get("Model")) if named.get("Model") else None

            # Check sub-IFDs / ExifOffset for HDR, scene capture, custom rendered, filters
            try:
                exif_ifd = exif.get_ifd(0x8769)
                for tid, val in exif_ifd.items():
                    tname = ExifTags.TAGS.get(tid, str(tid))
                    if any(k in tname.lower() for k in ("hdr", "scene", "custom", "contrast", "saturation", "sharpness", "filter", "gain")):
                        summary["hdr_or_filter_hints"].append(f"{tname}={val}")
            except Exception:
                pass
    except Exception as exc:
        summary["exif_error"] = str(exc)

    # Check XMP/ICC/info chunks for HDR/filter strings
    for k, v in raw_image.info.items():
        if k.lower() in ("icc_profile", "exif"):
            continue
        vs = str(v)
        if any(tok in vs.lower() for tok in ("hdr", "filter", "portrait", "beauty", "effect", "whatsapp")):
            summary["hdr_or_filter_hints"].append(f"{k}={vs[:80]}")

    _, meta_flags = check_metadata(raw_image)
    summary["suspicious_flags"] = meta_flags
    return summary


def exact_backend_preprocess(raw_image: Image.Image) -> Image.Image:
    """Matches backend/main.py lines 184-191."""
    pil_image = ImageOps.exif_transpose(raw_image).convert("RGB")
    if max(pil_image.size) > 1024:
        pil_image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        norm_buf = io.BytesIO()
        pil_image.save(norm_buf, format="JPEG", quality=90)
        norm_buf.seek(0)
        pil_image = Image.open(norm_buf).convert("RGB")
    return pil_image


def exact_backend_predict(raw_image: Image.Image, mtcnn: MTCNN, model: HuggingFaceModel) -> Dict[str, Any]:
    """Matches backend/main.py lines 184-224 without modifying scans.db."""
    pil_image = exact_backend_preprocess(raw_image)
    face_crops_with_bbox, face_detected = detect_and_crop_faces(
        pil_image,
        mtcnn,
        margin_percent=FACE_MARGIN_PERCENT,
    )
    primary_target = pil_image
    use_full = True
    bbox_area_ratio = 0.0
    if face_detected and face_crops_with_bbox:
        face_crops_with_bbox.sort(key=lambda c: c[1][2] * c[1][3], reverse=True)
        primary_crop, primary_bbox = face_crops_with_bbox[0]
        img_w, img_h = pil_image.size
        bbox_area_ratio = (primary_bbox[2] * primary_bbox[3]) / max(1, img_w * img_h)
        use_full = bbox_area_ratio > 0.55
        primary_target = pil_image if use_full else primary_crop

    pred = model.predict(primary_target)
    return {
        "fake_probability": pred["fake_probability"],
        "verdict": get_verdict(pred["fake_probability"]),
        "face_detected": face_detected,
        "num_faces": len(face_crops_with_bbox),
        "used_crop": bool(face_detected and not use_full),
        "bbox_area_ratio": round(float(bbox_area_ratio), 4),
        "target_size": list(primary_target.size),
        "primary_target": primary_target,
    }


def step1_baseline(mtcnn: MTCNN, model: HuggingFaceModel) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    print("\n=== STEP 1: BASELINE ===")
    test_dir = PROJECT_ROOT / "data" / "small" / "test"
    real_files = sorted((test_dir / "real").iterdir())
    fake_files = sorted((test_dir / "fake").iterdir())

    y_true, y_pred, probs_real, probs_fake = [], [], [], []
    for label, files, bucket in ((0, real_files, probs_real), (1, fake_files, probs_fake)):
        for idx, path in enumerate(files, 1):
            with Image.open(path) as raw:
                res = exact_backend_predict(raw, mtcnn, model)
            p = res["fake_probability"]
            y_true.append(label)
            y_pred.append(1 if p >= DECISION_THRESHOLD else 0)
            bucket.append(p)
            if idx % 100 == 0:
                print(f"  [Kaggle Test] class={label} {idx}/{len(files)}")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    kaggle_summary = {
        "model_id": str(MODEL_ID),
        "dataset": "data/small/test",
        "total_images": len(y_true),
        "real_count": len(real_files),
        "fake_count": len(fake_files),
        "threshold": DECISION_THRESHOLD,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "real_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "fake_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "precision_fake": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_fake": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "confusion_matrix": cm.tolist(),
        "avg_fake_prob_real": round(float(np.mean(probs_real)), 6),
        "avg_fake_prob_fake": round(float(np.mean(probs_fake)), 6),
    }
    (OUT_DIR / "baseline_kaggle.json").write_text(json.dumps(kaggle_summary, indent=2), encoding="utf-8")
    print("[Baseline Kaggle]", json.dumps(kaggle_summary, indent=2))

    phone_dir = PROJECT_ROOT / "data" / "phone_real"
    phone_files = sorted(phone_dir.iterdir())
    phone_results = []
    for path in phone_files:
        with Image.open(path) as raw:
            res = exact_backend_predict(raw, mtcnn, model)
        phone_results.append({
            "filename": path.name,
            "fake_probability": res["fake_probability"],
            "predicted_label": res["verdict"],
            "face_detected": res["face_detected"],
            "used_crop": res["used_crop"],
            "bbox_area_ratio": res["bbox_area_ratio"],
            "target_size": res["target_size"],
        })
    fake_called = sum(1 for r in phone_results if r["predicted_label"] == "fake")
    phone_payload = {
        "model_id": str(MODEL_ID),
        "total": len(phone_results),
        "called_fake": fake_called,
        "called_real": len(phone_results) - fake_called,
        "results": phone_results,
    }
    (OUT_DIR / "baseline_phone.json").write_text(json.dumps(phone_payload, indent=2), encoding="utf-8")
    print(f"[Baseline Phone] {fake_called}/{len(phone_results)} called FAKE:")
    for r in phone_results:
        print(f"  {r['filename']}: p_fake={r['fake_probability']:.4f}, label={r['predicted_label']}, crop={r['used_crop']}, bbox_ratio={r['bbox_area_ratio']}")
    return kaggle_summary, phone_results


def inspect_group(name: str, files: List[Path], mtcnn: MTCNN) -> Dict[str, Any]:
    widths, heights, aspects, sizes_kb, jpeg_qs = [], [], [], [], []
    formats = set()
    face_detected_count = 0
    raw_face_pcts, cropped_face_pcts = [], []
    orientations = {}
    exif_count = 0
    hdr_hints = []
    per_file = []

    for path in files:
        fsize_kb = path.stat().st_size / 1024.0
        sizes_kb.append(fsize_kb)
        with Image.open(path) as raw:
            fmt = raw.format or path.suffix.upper().lstrip(".")
            formats.add(fmt)
            jq = estimate_jpeg_quality(raw)
            if jq is not None:
                jpeg_qs.append(jq)
            exif_sum = extract_exif_summary(raw)
            if exif_sum["has_exif"]:
                exif_count += 1
            orientations[exif_sum["orientation"]] = orientations.get(exif_sum["orientation"], 0) + 1
            if exif_sum["hdr_or_filter_hints"]:
                hdr_hints.extend(exif_sum["hdr_or_filter_hints"])

            img_oriented = ImageOps.exif_transpose(raw).convert("RGB")
            w, h = img_oriented.size
            widths.append(w)
            heights.append(h)
            aspects.append(w / max(1, h))

            # Detect raw face box (without margin) to measure actual face coverage %
            boxes, probs = mtcnn.detect(img_oriented)
            detected = False
            face_pct = 0.0
            if boxes is not None and len(boxes) > 0:
                valid = [(b, p) for b, p in zip(boxes, probs) if p is None or p >= 0.70]
                if valid:
                    detected = True
                    face_detected_count += 1
                    # Largest face
                    best_box, _ = max(valid, key=lambda bp: (bp[0][2] - bp[0][0]) * (bp[0][3] - bp[0][1]))
                    bw = max(0.0, float(best_box[2] - best_box[0]))
                    bh = max(0.0, float(best_box[3] - best_box[1]))
                    face_pct = (bw * bh) / max(1, w * h) * 100.0
                    raw_face_pcts.append(face_pct)
                    # With 20% margin
                    cbw = min(w, bw * 1.4)
                    cbh = min(h, bh * 1.4)
                    cropped_face_pcts.append((cbw * cbh) / max(1, w * h) * 100.0)

            if name == "phone_real":
                per_file.append({
                    "filename": path.name,
                    "resolution": f"{w}x{h}",
                    "aspect_ratio": round(w / max(1, h), 3),
                    "format": fmt,
                    "jpeg_quality": jq,
                    "size_kb": round(fsize_kb, 1),
                    "face_detected": detected,
                    "face_pct": round(face_pct, 2),
                    "exif": exif_sum,
                })

    summary = {
        "group": name,
        "count": len(files),
        "width_range": [int(min(widths)), int(max(widths))],
        "height_range": [int(min(heights)), int(max(heights))],
        "mean_resolution": f"{np.mean(widths):.0f}x{np.mean(heights):.0f}",
        "aspect_ratio_range": [round(float(min(aspects)), 3), round(float(max(aspects)), 3)],
        "formats": sorted(formats),
        "jpeg_quality_mean": round(float(np.mean(jpeg_qs)), 1) if jpeg_qs else None,
        "jpeg_quality_range": [int(min(jpeg_qs)), int(max(jpeg_qs))] if jpeg_qs else None,
        "size_kb_mean": round(float(np.mean(sizes_kb)), 1),
        "size_kb_range": [round(float(min(sizes_kb)), 1), round(float(max(sizes_kb)), 1)],
        "face_detected_count": face_detected_count,
        "face_detected_pct": round(face_detected_count / max(1, len(files)) * 100.0, 1),
        "face_area_pct_mean": round(float(np.mean(raw_face_pcts)), 2) if raw_face_pcts else None,
        "face_area_pct_range": [round(float(min(raw_face_pcts)), 2), round(float(max(raw_face_pcts)), 2)] if raw_face_pcts else None,
        "has_exif_count": exif_count,
        "orientations": orientations,
        "hdr_or_filter_hints": sorted(set(hdr_hints))[:10],
    }
    if per_file:
        summary["per_file"] = per_file
    return summary


def step2_inspect(mtcnn: MTCNN) -> Dict[str, Any]:
    print("\n=== STEP 2: INSPECT PHONE vs KAGGLE TRAIN IMAGES ===")
    phone_files = sorted((PROJECT_ROOT / "data" / "phone_real").iterdir())
    kaggle_real_files = sorted((PROJECT_ROOT / "data" / "small" / "train" / "real").iterdir())
    kaggle_fake_files = sorted((PROJECT_ROOT / "data" / "small" / "train" / "fake").iterdir())

    out = {
        "phone_real": inspect_group("phone_real", phone_files, mtcnn),
        "kaggle_train_real": inspect_group("kaggle_train_real", kaggle_real_files, mtcnn),
        "kaggle_train_fake": inspect_group("kaggle_train_fake", kaggle_fake_files, mtcnn),
    }
    (OUT_DIR / "step2_inspection.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out.items():
        brief = {kk: vv for kk, vv in v.items() if kk != "per_file"}
        print(f"[{k}] {json.dumps(brief)}")
    return out


def crop_to_face_area_pct(img: Image.Image, mtcnn: MTCNN, target_face_pct: float = 42.0) -> Optional[Image.Image]:
    """Crops a square region centered on the face so the raw MTCNN box fills ~target_face_pct of the crop."""
    boxes, probs = mtcnn.detect(img)
    if boxes is None or len(boxes) == 0:
        return None
    valid = [(b, p) for b, p in zip(boxes, probs) if p is None or p >= 0.70]
    if not valid:
        return None
    box, _ = max(valid, key=lambda bp: (bp[0][2] - bp[0][0]) * (bp[0][3] - bp[0][1]))
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    # Area of square side S: bw*bh / S^2 = target_face_pct/100 => S = sqrt(bw*bh * 100 / target_face_pct)
    side = float(np.sqrt(max(1.0, bw * bh) * 100.0 / target_face_pct))
    iw, ih = img.size
    half = side / 2.0
    sx1 = max(0, int(round(cx - half)))
    sy1 = max(0, int(round(cy - half)))
    sx2 = min(iw, int(round(cx + half)))
    sy2 = min(ih, int(round(cy + half)))
    return img.crop((sx1, sy1, sx2, sy2))


def step3_experiments(mtcnn: MTCNN, model: HuggingFaceModel, kaggle_real_stats: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== STEP 3: CONTROLLED ABLATIONS & GRAD-CAM ===")
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    phone_files = sorted((PROJECT_ROOT / "data" / "phone_real").iterdir())
    kaggle_face_pct = kaggle_real_stats.get("face_area_pct_mean") or 42.0
    kaggle_q = int(round(kaggle_real_stats.get("jpeg_quality_mean") or 90))
    vit_tf = get_vit_transform()

    per_image_rows = []
    for path in phone_files:
        with Image.open(path) as raw:
            raw_rgb = raw.convert("RGB")
            oriented_rgb = ImageOps.exif_transpose(raw).convert("RGB")

        # (0) Raw untransposed full image (no EXIF transpose, no downscale, no crop)
        p_raw_full = model.predict(raw_rgb)["fake_probability"]

        # (a) Respect EXIF orientation only (full image, no crop, no downscale)
        p_exif_full = model.predict(oriented_rgb)["fake_probability"]

        # (b1) Backend default crop (margin=0.20 when bbox_area_ratio<=0.55) after 1024px norm
        pre_1024 = exact_backend_preprocess(Image.open(path))
        crops_20, det_20 = detect_and_crop_faces(pre_1024, mtcnn, margin_percent=0.20)
        if det_20 and crops_20:
            crops_20.sort(key=lambda c: c[1][2] * c[1][3], reverse=True)
            crop_20 = crops_20[0][0]
            p_crop_20 = model.predict(crop_20)["fake_probability"]
        else:
            crop_20 = pre_1024
            p_crop_20 = model.predict(pre_1024)["fake_probability"]

        # (b2) Square face crop matched to Kaggle mean face-area %
        crop_kaggle = crop_to_face_area_pct(oriented_rgb, mtcnn, target_face_pct=kaggle_face_pct)
        p_crop_kaggle = model.predict(crop_kaggle)["fake_probability"] if crop_kaggle is not None else p_exif_full

        # (c1) Downscale full EXIF-oriented image to 256x256 + JPEG re-compress at Kaggle quality
        full_256 = oriented_rgb.resize((256, 256), Image.Resampling.LANCZOS)
        buf1 = io.BytesIO()
        full_256.save(buf1, format="JPEG", quality=kaggle_q)
        buf1.seek(0)
        p_full_256_q = model.predict(Image.open(buf1).convert("RGB"))["fake_probability"]

        # (c2) Kaggle-matched face crop -> 256x256 + JPEG re-compress at Kaggle quality
        if crop_kaggle is not None:
            ck_256 = crop_kaggle.resize((256, 256), Image.Resampling.LANCZOS)
            buf2 = io.BytesIO()
            ck_256.save(buf2, format="JPEG", quality=kaggle_q)
            buf2.seek(0)
            ck_256_q = Image.open(buf2).convert("RGB")
            p_crop_kaggle_256_q = model.predict(ck_256_q)["fake_probability"]
        else:
            p_crop_kaggle_256_q = p_full_256_q

        # (d) Exact training transform (get_vit_transform) vs HuggingFace AutoImageProcessor on backend target
        with Image.open(path) as raw:
            backend_res = exact_backend_predict(raw, mtcnn, model)
        backend_target = backend_res["primary_target"]
        with np.errstate(all="ignore"):
            import torch
            t_train = vit_tf(backend_target).unsqueeze(0)
            with torch.inference_mode():
                probs_train_tf = torch.softmax(model.model(t_train).logits, dim=-1)[0]
                p_train_tf = round(float(probs_train_tf[model.fake_label_id].item()), 4)

        # (e) Grad-CAM on backend primary target
        verdict = get_verdict(backend_res["fake_probability"])
        hm_b64, regions, rationale = model.generate_heatmap_and_regions(
            backend_target,
            verdict=verdict,
            fake_prob=backend_res["fake_probability"],
        )
        if hm_b64 and "," in hm_b64:
            img_bytes = base64.b64decode(hm_b64.split(",", 1)[1])
            (GRADCAM_DIR / f"{path.stem}_gradcam.png").write_bytes(img_bytes)

        row = {
            "filename": path.name,
            "raw_full_no_exif": p_raw_full,
            "a_exif_full": p_exif_full,
            "backend_current": backend_res["fake_probability"],
            "b1_mtcnn_crop_20pct": p_crop_20,
            "b2_kaggle_matched_crop": p_crop_kaggle,
            "c1_full_256_jpeg": p_full_256_q,
            "c2_kaggle_crop_256_jpeg": p_crop_kaggle_256_q,
            "d_train_transform_on_backend_target": p_train_tf,
            "e_gradcam_regions": [
                {"region": r["region"], "level": r["influence_level"], "score": r["score"]}
                for r in regions
            ],
            "e_rationale": rationale,
        }
        per_image_rows.append(row)

    # Aggregate mean probabilities per condition
    cond_keys = [
        "raw_full_no_exif",
        "a_exif_full",
        "backend_current",
        "b1_mtcnn_crop_20pct",
        "b2_kaggle_matched_crop",
        "c1_full_256_jpeg",
        "c2_kaggle_crop_256_jpeg",
        "d_train_transform_on_backend_target",
    ]
    summary = {
        k: {
            "mean_p_fake": round(float(np.mean([r[k] for r in per_image_rows])), 4),
            "fake_count": sum(1 for r in per_image_rows if r[k] >= DECISION_THRESHOLD),
        }
        for k in cond_keys
    }
    payload = {
        "kaggle_target_face_pct": kaggle_face_pct,
        "kaggle_target_jpeg_q": kaggle_q,
        "summary": summary,
        "per_image": per_image_rows,
    }
    (OUT_DIR / "step3_experiments.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("[Step 3 Summary]")
    for k, v in summary.items():
        print(f"  {k:36s}: mean_p_fake={v['mean_p_fake']:.4f}, called_fake={v['fake_count']}/{len(per_image_rows)}")
    return payload


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mtcnn = MTCNN(keep_all=True, device=DEVICE if DEVICE == "cpu" else "cpu")
    model = HuggingFaceModel(model_id=MODEL_ID, device=DEVICE)

    step1_baseline(mtcnn, model)
    step2 = step2_inspect(mtcnn)
    step3_experiments(mtcnn, model, step2["kaggle_train_real"])


if __name__ == "__main__":
    main()
