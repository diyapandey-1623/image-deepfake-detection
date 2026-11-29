"""
experiments/phone_eval/option_a_config.py
-----------------------------------------
Configuration for Option A experimental inference preprocessing.
Default keeps face-crop OFF (False) to prevent tight-crop false positives on phone photos,
while leaving all existing backend/ files untouched.
"""

import os


def _parse_bool(val: str) -> bool:
    return str(val).strip().lower() in ("1", "true", "yes", "on")


# Default OFF; set PHONEREAL_ENABLE_FACE_CROP=true to re-enable MTCNN cropping
ENABLE_FACE_CROP: bool = _parse_bool(os.getenv("PHONEREAL_ENABLE_FACE_CROP", "false"))
FACE_CROP_MARGIN_PERCENT: float = float(os.getenv("PHONEREAL_FACE_CROP_MARGIN", "0.20"))
FACE_CROP_AREA_THRESHOLD: float = float(os.getenv("PHONEREAL_FACE_CROP_AREA_THRESHOLD", "0.55"))
