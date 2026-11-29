"""
experiments/phone_eval/sample_eval_big.py
-----------------------------------------
Draws an evaluation-only sample of 1,000 real + 1,000 fake images (seed=123)
from the full Kaggle dataset's test/ split into data/eval_big/{real,fake}/,
excluding any SHA256 present in data/small/ and any duplicates within the sample.
"""

import csv
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FULL_TEST_DIR = Path(r"C:\Users\Asus\Downloads\kaggle dataset\real_vs_fake\real-vs-fake\test")
SMALL_DIR = PROJECT_ROOT / "data" / "small"
EVAL_BIG_DIR = PROJECT_ROOT / "data" / "eval_big"
OUT_DIR = PROJECT_ROOT / "experiments" / "phone_eval"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def collect_small_hashes() -> set:
    hashes = set()
    for split in ("train", "valid", "test"):
        for cls in ("real", "fake"):
            d = SMALL_DIR / split / cls
            if not d.is_dir():
                continue
            for p in d.iterdir():
                if p.is_file():
                    hashes.add(sha256_file(p))
    return hashes


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


def main() -> None:
    assert FULL_TEST_DIR.is_dir(), f"Full dataset test dir not found: {FULL_TEST_DIR}"

    if EVAL_BIG_DIR.exists():
        raise RuntimeError(f"{EVAL_BIG_DIR} already exists; refusing to overwrite.")

    small_hashes = collect_small_hashes()
    print(f"[Step 2] Loaded {len(small_hashes)} unique SHA256 hashes from data/small/")

    rng = random.Random(123)
    seen_hashes = set(small_hashes)
    manifest_rows = []
    skipped_overlap = 0
    skipped_corrupt = 0

    for cls in ("real", "fake"):
        src_cls_dir = FULL_TEST_DIR / cls
        dst_cls_dir = EVAL_BIG_DIR / cls
        dst_cls_dir.mkdir(parents=True, exist_ok=True)

        candidates = sorted(p for p in src_cls_dir.iterdir() if p.is_file())
        rng.shuffle(candidates)

        picked = 0
        for src in candidates:
            if picked >= 1000:
                break
            h = sha256_file(src)
            if h in seen_hashes:
                skipped_overlap += 1
                continue
            if not is_valid_image(src):
                skipped_corrupt += 1
                continue
            seen_hashes.add(h)
            dst = dst_cls_dir / src.name
            shutil.copy2(src, dst)
            manifest_rows.append({
                "filename": src.name,
                "label": cls,
                "sha256": h,
                "source_path": str(src),
            })
            picked += 1

        print(f"  [{cls}] Copied {picked} unique valid images from {len(candidates)} candidates.")

    manifest_path = EVAL_BIG_DIR / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label", "sha256", "source_path"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Independent verification of copied files
    copied_hashes = {"real": [], "fake": []}
    corrupted = []
    non_regular = []
    for cls in ("real", "fake"):
        for p in sorted((EVAL_BIG_DIR / cls).iterdir()):
            if p.is_symlink() or os.stat(p).st_nlink != 1:
                non_regular.append(str(p))
            if not is_valid_image(p):
                corrupted.append(str(p))
            copied_hashes[cls].append(sha256_file(p))

    all_copied_hashes = copied_hashes["real"] + copied_hashes["fake"]
    overlap_with_small = len(set(all_copied_hashes) & small_hashes)
    internal_dups = len(all_copied_hashes) - len(set(all_copied_hashes))

    summary = {
        "seed": 123,
        "source_test_dir": str(FULL_TEST_DIR),
        "real_count": len(copied_hashes["real"]),
        "fake_count": len(copied_hashes["fake"]),
        "total_count": len(all_copied_hashes),
        "unique_hashes": len(set(all_copied_hashes)),
        "overlap_with_data_small": overlap_with_small,
        "internal_duplicates": internal_dups,
        "corrupted_files": len(corrupted),
        "non_regular_or_linked_files": len(non_regular),
        "skipped_overlap_during_draw": skipped_overlap,
        "skipped_corrupt_during_draw": skipped_corrupt,
        "manifest_path": str(manifest_path),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "step2_eval_big_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Verification]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
