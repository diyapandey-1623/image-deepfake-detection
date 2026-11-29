"""
experiments/phone_eval/run_step5_6_eval.py
-----------------------------------------
Step 5 & Step 6 measurement-only evaluation for Option A (ENABLE_FACE_CROP=False)
compared against the recorded baseline (baseline_kaggle.json & baseline_phone.json).
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from facenet_pytorch import MTCNN
from backend.config import DEVICE, MODEL_ID
from backend.model.inference import HuggingFaceModel
from experiments.phone_eval.option_a_config import ENABLE_FACE_CROP
from experiments.phone_eval.option_a_inference import predict_with_option_a
from src.class_config import DECISION_THRESHOLD

OUT_DIR = PROJECT_ROOT / "experiments" / "phone_eval"


def eval_labeled_folder(folder: Path, model: HuggingFaceModel, mtcnn: MTCNN, enable_face_crop: bool) -> Dict[str, Any]:
    real_files = sorted((folder / "real").iterdir())
    fake_files = sorted((folder / "fake").iterdir())

    y_true, y_pred, probs_real, probs_fake = [], [], [], []
    crops_used = 0
    for label, files, bucket in ((0, real_files, probs_real), (1, fake_files, probs_fake)):
        for p in files:
            with Image.open(p) as raw:
                res = predict_with_option_a(raw, model, mtcnn=mtcnn, enable_face_crop=enable_face_crop)
            prob = res["fake_probability"]
            crops_used += int(res["used_crop"])
            y_true.append(label)
            y_pred.append(1 if prob >= DECISION_THRESHOLD else 0)
            bucket.append(prob)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "dataset": str(folder.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "enable_face_crop": enable_face_crop,
        "total_images": len(y_true),
        "real_count": len(real_files),
        "fake_count": len(fake_files),
        "crops_used": crops_used,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "real_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 6),
        "fake_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "precision_fake": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_fake": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "confusion_matrix": cm.tolist(),
        "avg_fake_prob_real": round(float(np.mean(probs_real)), 6),
        "avg_fake_prob_fake": round(float(np.mean(probs_fake)), 6),
    }


def eval_phone_folder(folder: Path, model: HuggingFaceModel, mtcnn: MTCNN, enable_face_crop: bool) -> Dict[str, Any]:
    files = sorted(folder.iterdir())
    rows: List[Dict[str, Any]] = []
    for p in files:
        with Image.open(p) as raw:
            res = predict_with_option_a(raw, model, mtcnn=mtcnn, enable_face_crop=enable_face_crop)
        rows.append({
            "filename": p.name,
            "fake_probability": res["fake_probability"],
            "predicted_label": res["verdict"],
            "correct": res["verdict"] == "real",
            "used_crop": res["used_crop"],
        })
    correct_count = sum(1 for r in rows if r["correct"])
    return {
        "enable_face_crop": enable_face_crop,
        "total": len(rows),
        "called_real": correct_count,
        "called_fake": len(rows) - correct_count,
        "accuracy": round(correct_count / max(1, len(rows)), 6),
        "mean_p_fake": round(float(np.mean([r["fake_probability"] for r in rows])), 6),
        "results": rows,
    }


def main() -> None:
    assert ENABLE_FACE_CROP is False, f"Expected Option A default OFF, got {ENABLE_FACE_CROP}"
    baseline_kaggle = json.loads((OUT_DIR / "baseline_kaggle.json").read_text(encoding="utf-8"))
    baseline_phone = json.loads((OUT_DIR / "baseline_phone.json").read_text(encoding="utf-8"))

    mtcnn = MTCNN(keep_all=True, device=DEVICE if DEVICE == "cpu" else "cpu")
    model = HuggingFaceModel(model_id=MODEL_ID, device=DEVICE)

    print("\n=== STEP 5: OPTION A GATE EVALUATION (ENABLE_FACE_CROP=False) ===")
    opt_a_kaggle = eval_labeled_folder(PROJECT_ROOT / "data" / "small" / "test", model, mtcnn, enable_face_crop=False)
    opt_a_phone = eval_phone_folder(PROJECT_ROOT / "data" / "phone_real", model, mtcnn, enable_face_crop=False)

    acc_drop_pp = (baseline_kaggle["accuracy"] - opt_a_kaggle["accuracy"]) * 100.0
    fake_rec_drop_pp = (baseline_kaggle["fake_recall"] - opt_a_kaggle["fake_recall"]) * 100.0
    phone_before_acc = baseline_phone["called_real"] / max(1, baseline_phone["total"])
    phone_after_acc = opt_a_phone["accuracy"]

    gate_passed = (
        fake_rec_drop_pp <= 1.0
        and acc_drop_pp <= 1.0
        and phone_after_acc > phone_before_acc
    )

    gate_report = {
        "option": "Option A (new module, ENABLE_FACE_CROP=False default)",
        "gate_passed": gate_passed,
        "checks": {
            "fake_recall_drop_pp": round(fake_rec_drop_pp, 4),
            "fake_recall_gate_ok": fake_rec_drop_pp <= 1.0,
            "kaggle_accuracy_drop_pp": round(acc_drop_pp, 4),
            "kaggle_accuracy_gate_ok": acc_drop_pp <= 1.0,
            "phone_real_accuracy_before": round(phone_before_acc, 4),
            "phone_real_accuracy_after": round(phone_after_acc, 4),
            "phone_real_improved": phone_after_acc > phone_before_acc,
        },
        "kaggle_baseline": baseline_kaggle,
        "kaggle_option_a": opt_a_kaggle,
        "phone_baseline": baseline_phone,
        "phone_option_a": opt_a_phone,
    }
    (OUT_DIR / "step5_gate_option_a.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")

    print(f"Gate Passed: {gate_passed}")
    print(f"  Kaggle Accuracy:     {baseline_kaggle['accuracy']*100:.2f}% -> {opt_a_kaggle['accuracy']*100:.2f}% (drop={acc_drop_pp:.2f} pp)")
    print(f"  Kaggle Real Recall:  {baseline_kaggle['real_recall']*100:.2f}% -> {opt_a_kaggle['real_recall']*100:.2f}%")
    print(f"  Kaggle Fake Recall:  {baseline_kaggle['fake_recall']*100:.2f}% -> {opt_a_kaggle['fake_recall']*100:.2f}% (drop={fake_rec_drop_pp:.2f} pp)")
    print(f"  Phone Real Accuracy: {phone_before_acc*100:.2f}% ({baseline_phone['called_real']}/{baseline_phone['total']}) -> {phone_after_acc*100:.2f}% ({opt_a_phone['called_real']}/{opt_a_phone['total']})")

    print("\n=== STEP 6: ADDITIONAL NON-KAGGLE / CROSS-GENERATOR MEASUREMENTS ===")
    web_bench_base = eval_labeled_folder(PROJECT_ROOT / "tests" / "web_benchmark", model, mtcnn, enable_face_crop=True)
    web_bench_opt_a = eval_labeled_folder(PROJECT_ROOT / "tests" / "web_benchmark", model, mtcnn, enable_face_crop=False)
    web_eval_base = eval_labeled_folder(PROJECT_ROOT / "tests" / "web_eval_200", model, mtcnn, enable_face_crop=True)
    web_eval_opt_a = eval_labeled_folder(PROJECT_ROOT / "tests" / "web_eval_200", model, mtcnn, enable_face_crop=False)

    step6_report = {
        "note": "No additional unseen phone photos or external user-provided generator fakes exist beyond data/phone_real/ (5 photos). Measured on existing repo cross-source sets tests/web_benchmark and tests/web_eval_200 for evidence.",
        "web_benchmark_baseline": web_bench_base,
        "web_benchmark_option_a": web_bench_opt_a,
        "web_eval_200_baseline": web_eval_base,
        "web_eval_200_option_a": web_eval_opt_a,
    }
    (OUT_DIR / "step6_additional_eval.json").write_text(json.dumps(step6_report, indent=2), encoding="utf-8")
    print(f"  web_benchmark (5R/5F):   Baseline Acc={web_bench_base['accuracy']*100:.1f}% (FakeRec={web_bench_base['fake_recall']*100:.1f}%, crops={web_bench_base['crops_used']}) | Option A Acc={web_bench_opt_a['accuracy']*100:.1f}% (FakeRec={web_bench_opt_a['fake_recall']*100:.1f}%)")
    print(f"  web_eval_200 (100R/100F): Baseline Acc={web_eval_base['accuracy']*100:.2f}% (RealRec={web_eval_base['real_recall']*100:.1f}%, FakeRec={web_eval_base['fake_recall']*100:.1f}%, crops={web_eval_base['crops_used']}) | Option A Acc={web_eval_opt_a['accuracy']*100:.2f}% (RealRec={web_eval_opt_a['real_recall']*100:.1f}%, FakeRec={web_eval_opt_a['fake_recall']*100:.1f}%)")


if __name__ == "__main__":
    main()
