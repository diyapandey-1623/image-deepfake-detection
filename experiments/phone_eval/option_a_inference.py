"""
experiments/phone_eval/option_a_inference.py
--------------------------------------------
Option A inference wrapper in a new standalone module.
Applies EXIF orientation normalization and 1024px web-JPEG normalization,
and only runs MTCNN face detect-and-crop when enable_face_crop is explicitly True.
"""

import io
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.model.checks import detect_and_crop_faces
from backend.model.inference import BaseDeepfakeModel
from experiments.phone_eval.option_a_config import (
    ENABLE_FACE_CROP,
    FACE_CROP_AREA_THRESHOLD,
    FACE_CROP_MARGIN_PERCENT,
)
from src.class_config import get_verdict


def preprocess_for_inference(raw_image: Image.Image) -> Image.Image:
    """Applies EXIF transpose and optional >1024px JPEG normalization matching backend."""
    pil_image = ImageOps.exif_transpose(raw_image).convert("RGB")
    if max(pil_image.size) > 1024:
        pil_image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        pil_image.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        pil_image = Image.open(buf).convert("RGB")
    return pil_image


def predict_with_option_a(
    raw_image: Image.Image,
    model: BaseDeepfakeModel,
    mtcnn: Optional[Any] = None,
    enable_face_crop: bool = ENABLE_FACE_CROP,
) -> Dict[str, Any]:
    """Runs inference with optional MTCNN face-cropping (defaults to OFF)."""
    pil_image = preprocess_for_inference(raw_image)
    target_image = pil_image
    face_detected = False
    used_crop = False
    bbox_area_ratio = 0.0

    if enable_face_crop and mtcnn is not None:
        crops, face_detected = detect_and_crop_faces(
            pil_image,
            mtcnn,
            margin_percent=FACE_CROP_MARGIN_PERCENT,
        )
        if face_detected and crops:
            crops.sort(key=lambda c: c[1][2] * c[1][3], reverse=True)
            primary_crop, primary_bbox = crops[0]
            img_w, img_h = pil_image.size
            bbox_area_ratio = (primary_bbox[2] * primary_bbox[3]) / max(1, img_w * img_h)
            if bbox_area_ratio <= FACE_CROP_AREA_THRESHOLD:
                target_image = primary_crop
                used_crop = True

    pred = model.predict(target_image)
    fake_prob = float(pred["fake_probability"])
    return {
        "fake_probability": fake_prob,
        "verdict": get_verdict(fake_prob),
        "enable_face_crop": bool(enable_face_crop),
        "face_detected": face_detected,
        "used_crop": used_crop,
        "bbox_area_ratio": round(float(bbox_area_ratio), 4),
    }
