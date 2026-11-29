"""Pre-convert HuggingFace model to sharded float16 for low-memory deployment."""

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = "dima806/deepfake_vs_real_image_detection"
OUTPUT_DIR = "/app/models/vit_fp16"

print(f"[Convert] Downloading {MODEL_ID}...")
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID, torch_dtype=torch.float16)

print(f"[Convert] Saving sharded fp16 model to {OUTPUT_DIR}...")
processor.save_pretrained(OUTPUT_DIR)
model.save_pretrained(OUTPUT_DIR, max_shard_size="50MB")

print("[Convert] Done.")
