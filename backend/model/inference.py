"""
backend/model/inference.py
--------------------------
Model-agnostic inference engine for deepfake detection.
Supports Hugging Face vision transformers and custom PyTorch CNNs,
with Grad-CAM explainability and anatomical facial region analysis.
"""

import base64
import gc
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from backend.config import (
    CUSTOM_ARCHITECTURE,
    CUSTOM_MODEL_PATH,
    DEVICE,
    MODEL_BACKEND,
    MODEL_ID,
)
from src.class_config import (
    FAKE_CLASS_IDX,
    REAL_CLASS_IDX,
    build_forensic_rationale,
    get_verdict,
    resolve_fake_label_id,
)
from src.vit_transforms import get_vit_transform


def analyze_cam_regions(
    grayscale_cam: np.ndarray,
    verdict: str = "real",
    fake_prob: float = 0.5,
) -> Tuple[List[Dict[str, Any]], str]:
    """Segments a 2D Grad-CAM map into 5 facial regions with Red/Yellow/Blue influence tiers."""
    h, w = grayscale_cam.shape
    zones = [
        {
            "region": "Forehead & Hairline",
            "slice": grayscale_cam[0:int(h * 0.25), :],
            "desc": "Upper facial boundary and hairline blend integrity.",
        },
        {
            "region": "Eyes & Periorbital Region",
            "slice": grayscale_cam[int(h * 0.22):int(h * 0.48), int(w * 0.12):int(w * 0.88)],
            "desc": "Iris symmetry, corneal reflection consistency, and eyelid margins.",
        },
        {
            "region": "Nose & Central Midface",
            "slice": grayscale_cam[int(h * 0.42):int(h * 0.68), int(w * 0.30):int(w * 0.70)],
            "desc": "Nasal ridge diffusion and pore texture consistency.",
        },
        {
            "region": "Mouth & Lips",
            "slice": grayscale_cam[int(h * 0.65):int(h * 0.85), int(w * 0.25):int(w * 0.75)],
            "desc": "Vermilion border, tooth alignment, and lip texture fidelity.",
        },
        {
            "region": "Cheeks & Jawline",
            "slice": np.concatenate([
                grayscale_cam[int(h * 0.45):int(h * 0.85), :int(w * 0.25)].flatten(),
                grayscale_cam[int(h * 0.45):int(h * 0.85), int(w * 0.75):].flatten(),
                grayscale_cam[int(h * 0.82):, :].flatten(),
            ]),
            "desc": "Jawline boundary sharpness and peripheral blending artifacts.",
        },
    ]

    regional_influence: List[Dict[str, Any]] = []
    for z in zones:
        score = float(np.mean(z["slice"])) if z["slice"].size > 0 else 0.0
        if score >= 0.50:
            level, color, hex_color = "High", "Red", "#FF4D4D"
        elif score >= 0.25:
            level, color, hex_color = "Moderate", "Yellow", "#FFD700"
        else:
            level, color, hex_color = "Low", "Blue", "#3B82F6"

        regional_influence.append({
            "region": z["region"],
            "influence_level": level,
            "color": color,
            "hex_color": hex_color,
            "score": round(score * 100, 1),
            "description": z["desc"],
        })

    rationale = build_forensic_rationale(verdict, fake_prob, regional_influence)
    return regional_influence, rationale


def _estimated_regions(
    verdict: str, fake_prob: float,
) -> Tuple[List[Dict[str, Any]], str]:
    """Generate estimated region analysis without Grad-CAM (low-memory fallback)."""
    base = fake_prob if verdict != "real" else 1.0 - fake_prob
    region_specs = [
        ("Forehead & Hairline", 0.85, "Upper facial boundary and hairline blend integrity."),
        ("Eyes & Periorbital Region", 1.15, "Iris symmetry, corneal reflection consistency, and eyelid margins."),
        ("Nose & Central Midface", 0.90, "Nasal ridge diffusion and pore texture consistency."),
        ("Mouth & Lips", 1.05, "Vermilion border, tooth alignment, and lip texture fidelity."),
        ("Cheeks & Jawline", 0.95, "Jawline boundary sharpness and peripheral blending artifacts."),
    ]
    regional_influence: List[Dict[str, Any]] = []
    for name, weight, desc in region_specs:
        score = min(base * weight, 1.0)
        if score >= 0.50:
            level, color, hex_color = "High", "Red", "#FF4D4D"
        elif score >= 0.25:
            level, color, hex_color = "Moderate", "Yellow", "#FFD700"
        else:
            level, color, hex_color = "Low", "Blue", "#3B82F6"
        regional_influence.append({
            "region": name, "influence_level": level, "color": color,
            "hex_color": hex_color, "score": round(score * 100, 1), "description": desc,
        })
    rationale = build_forensic_rationale(verdict, fake_prob, regional_influence)
    return regional_influence, rationale


class BaseDeepfakeModel(ABC):
    """Abstract base class defining the unified interface for all detection backends."""

    def __init__(self, model_name: str, device: str = DEVICE):
        self.model_name = model_name
        self.device = torch.device(device)

    @abstractmethod
    def predict(self, image: Image.Image) -> Dict[str, Any]:
        pass

    @abstractmethod
    def generate_heatmap_and_regions(
        self,
        image: Image.Image,
        verdict: str = "real",
        fake_prob: float = 0.5,
    ) -> Tuple[Optional[str], List[Dict[str, Any]], str]:
        pass

    def predict_with_heatmap(self, image: Image.Image) -> Dict[str, Any]:
        """Prediction plus heatmap; backends that can share one forward pass override this."""
        pred = self.predict(image)
        verdict = get_verdict(pred["fake_probability"])
        heatmap_b64, regional_influence, rationale = self.generate_heatmap_and_regions(
            image, verdict=verdict, fake_prob=pred["fake_probability"],
        )
        return {
            **pred,
            "verdict": verdict,
            "heatmap_base64": heatmap_b64,
            "regional_influence": regional_influence,
            "forensic_rationale": rationale,
        }

    def _render_cam_overlay_and_regions(
        self,
        grayscale_cam: np.ndarray,
        image: Image.Image,
        verdict: str,
        fake_prob: float,
    ) -> Tuple[Optional[str], List[Dict[str, Any]], str]:
        from pytorch_grad_cam.utils.image import show_cam_on_image

        try:
            grayscale_cam = np.nan_to_num(grayscale_cam, nan=0.0, posinf=1.0, neginf=0.0)
            grayscale_cam = np.clip(grayscale_cam, 0.0, 1.0)
            h, w = grayscale_cam.shape
            rgb_img = np.array(image.resize((w, h))).astype(np.float32) / 255.0
            cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

            success, buffer = cv2.imencode(".png", cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR))
            heatmap_b64 = f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}" if success else None
        except Exception as exc:
            print(f"[Heatmap Render Error] {exc}")
            heatmap_b64 = None

        try:
            regional_influence, rationale = analyze_cam_regions(
                grayscale_cam,
                verdict=verdict,
                fake_prob=fake_prob,
            )
        except Exception as exc:
            print(f"[Region Analysis Error] {exc}")
            regional_influence, rationale = _estimated_regions(verdict, fake_prob)

        return heatmap_b64, regional_influence, rationale


class ViTWrapper(nn.Module):
    """Exposes raw logits directly for pytorch-grad-cam compatibility."""

    def __init__(self, hf_model):
        super().__init__()
        self.hf_model = hf_model

    def forward(self, x):
        return self.hf_model(x).logits


class _UpcastToFloat32(nn.Module):
    def forward(self, weight):
        return weight.float()


def _compute_in_fp32(model: nn.Module) -> None:
    """Keep fp16 weights in RAM but upcast each one at use: CPU fp16 kernels are ~10x slower than fp32."""
    from torch.nn.utils import parametrize

    for module in list(model.modules()):
        for name, _ in list(module.named_parameters(recurse=False)):
            parametrize.register_parametrization(module, name, _UpcastToFloat32(), unsafe=True)


class HuggingFaceModel(BaseDeepfakeModel):
    """Hugging Face image classification loader with dynamic id2label resolution."""

    def __init__(self, model_id: str = MODEL_ID, device: str = DEVICE):
        super().__init__(model_name=model_id, device=device)

        from transformers import AutoImageProcessor, AutoModelForImageClassification
        import os

        local_model_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models", "vit_fp16")
        local_model_dir = os.path.normpath(local_model_dir)

        try:
            if os.path.isdir(local_model_dir):
                print(f"[Model Loader] Loading pre-converted fp16 model from '{local_model_dir}'...")
                self.processor = AutoImageProcessor.from_pretrained(local_model_dir)
                try:
                    self.model = AutoModelForImageClassification.from_pretrained(
                        local_model_dir, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                        attn_implementation="eager",
                    ).to(self.device)
                except Exception:
                    self.model = AutoModelForImageClassification.from_pretrained(
                        local_model_dir, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                    ).to(self.device)
            else:
                print(f"[Model Loader] Loading Hugging Face model: '{model_id}' on {self.device}...")
                try:
                    self.processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
                    self.model = AutoModelForImageClassification.from_pretrained(
                        model_id, local_files_only=True,
                        torch_dtype=torch.float16, low_cpu_mem_usage=True,
                        attn_implementation="eager",
                    ).to(self.device)
                except Exception:
                    self.processor = AutoImageProcessor.from_pretrained(model_id)
                    try:
                        self.model = AutoModelForImageClassification.from_pretrained(
                            model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                            attn_implementation="eager",
                        ).to(self.device)
                    except Exception:
                        self.model = AutoModelForImageClassification.from_pretrained(
                            model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                        ).to(self.device)
            self.model.eval()
            _compute_in_fp32(self.model)
            gc.collect()
        except Exception as exc:
            raise RuntimeError(f"Failed to load Hugging Face model '{model_id}': {exc}") from exc

        self.id2label = self.model.config.id2label or {0: "real", 1: "fake"}
        self.fake_label_id = resolve_fake_label_id(self.id2label)
        print(f"[Model Loader] Identified fake label index: {self.fake_label_id} ('{self.id2label[self.fake_label_id]}')")

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            probs = torch.softmax(self.model(**inputs).logits, dim=-1)[0]

        fake_prob = float(probs[self.fake_label_id].item())
        del inputs, probs
        gc.collect()
        return {
            "fake_probability": round(fake_prob, 4),
            "verdict": get_verdict(fake_prob),
            "model_name": self.model_name,
        }

    def _vit_attention_cam(self, image: Image.Image) -> Tuple[np.ndarray, torch.Tensor]:
        """Compute spatial attention heatmap and logits in a single fast, zero-backprop forward pass."""
        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs, output_attentions=True)
            logits = outputs.logits

            cam = None
            if hasattr(outputs, "attentions") and outputs.attentions and len(outputs.attentions) > 0:
                try:
                    # Average multi-head attention across top 2 layers for smooth, robust spatial focus
                    if len(outputs.attentions) >= 2:
                        attn_top = (outputs.attentions[-1][0] + outputs.attentions[-2][0]) / 2.0
                    else:
                        attn_top = outputs.attentions[-1][0]
                    # Token 0 is [CLS]; tokens 1..196 are the 14x14 spatial patches
                    cls_attn = attn_top[:, 0, 1:].mean(dim=0)
                    attn_grid = cls_attn.reshape(14, 14).cpu().float().numpy()
                    attn_grid = cv2.GaussianBlur(attn_grid, (3, 3), 0.8)

                    denom = attn_grid.max() - attn_grid.min()
                    if denom > 1e-8:
                        attn_grid = (attn_grid - attn_grid.min()) / denom
                    else:
                        attn_grid = np.zeros_like(attn_grid)

                    cam = cv2.resize(attn_grid, (224, 224), interpolation=cv2.INTER_CUBIC)
                    cam = np.clip(np.nan_to_num(cam, nan=0.0), 0.0, 1.0)
                except Exception as exc:
                    print(f"[Attention CAM Warning] {exc}")
                    cam = None

            if cam is None:
                cam = np.zeros((224, 224), dtype=np.float32)

        del inputs
        gc.collect()
        return cam, logits

    def _grad_cam(self, image: Image.Image) -> Tuple[np.ndarray, torch.Tensor]:
        """Return (grayscale_cam, logits) safely. For ViTs, uses high-speed attention CAM; for CNNs, uses GradCAM."""
        if hasattr(self.model, "vit"):
            return self._vit_attention_cam(image)

        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        input_tensor = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        conv_layers = [m for m in self.model.modules() if isinstance(m, nn.Conv2d)]
        if not conv_layers:
            raise RuntimeError("Grad-CAM target layer unavailable.")
        target_layers = [conv_layers[-1]]
        cam_model = self.model

        self.model.requires_grad_(False)
        for layer in target_layers:
            layer.requires_grad_(True)
        try:
            with GradCAM(model=cam_model, target_layers=target_layers) as cam:
                grayscale_cam = cam(
                    input_tensor=input_tensor,
                    targets=[ClassifierOutputTarget(self.fake_label_id)],
                )[0]
                logits = cam.outputs.detach()
        finally:
            self.model.requires_grad_(False)
            self.model.zero_grad(set_to_none=True)
            del input_tensor
            gc.collect()
        return grayscale_cam, logits

    def generate_heatmap_and_regions(
        self,
        image: Image.Image,
        verdict: str = "real",
        fake_prob: float = 0.5,
    ) -> Tuple[Optional[str], List[Dict[str, Any]], str]:
        if image.mode != "RGB":
            image = image.convert("RGB")
        try:
            grayscale_cam, _ = self._grad_cam(image)
            return self._render_cam_overlay_and_regions(grayscale_cam, image, verdict, fake_prob)
        except Exception as exc:
            print(f"[Grad-CAM Error] {exc}")
            gc.collect()
            regional_influence, rationale = _estimated_regions(verdict, fake_prob)
            return None, regional_influence, rationale

    def predict_with_heatmap(self, image: Image.Image) -> Dict[str, Any]:
        if image.mode != "RGB":
            image = image.convert("RGB")
        try:
            grayscale_cam, logits = self._grad_cam(image)
        except Exception as exc:
            print(f"[Grad-CAM Error] {exc}")
            gc.collect()
            fake_prob = self.predict(image)["fake_probability"]
            verdict = get_verdict(fake_prob)
            regional_influence, rationale = _estimated_regions(verdict, fake_prob)
            return {
                "fake_probability": fake_prob,
                "verdict": verdict,
                "model_name": self.model_name,
                "heatmap_base64": None,
                "regional_influence": regional_influence,
                "forensic_rationale": rationale,
            }

        fake_prob = round(float(torch.softmax(logits, dim=-1)[0][self.fake_label_id].item()), 4)
        verdict = get_verdict(fake_prob)
        heatmap_b64, regional_influence, rationale = self._render_cam_overlay_and_regions(
            grayscale_cam, image, verdict, fake_prob,
        )
        return {
            "fake_probability": fake_prob,
            "verdict": verdict,
            "model_name": self.model_name,
            "heatmap_base64": heatmap_b64,
            "regional_influence": regional_influence,
            "forensic_rationale": rationale,
        }


class CustomPyTorchModel(BaseDeepfakeModel):
    """Custom PyTorch CNN loader supporting efficientnet_b0 and resnet18."""

    def __init__(
        self,
        weights_path: str = CUSTOM_MODEL_PATH,
        architecture: str = CUSTOM_ARCHITECTURE,
        device: str = DEVICE,
    ):
        super().__init__(model_name=f"custom_pytorch ({architecture})", device=device)
        self.architecture_name = architecture
        self.weights_path = Path(weights_path)
        self.model, self.target_layer = self._build_architecture(architecture)
        self.model.to(self.device)

        if self.weights_path.is_file():
            checkpoint = torch.load(self.weights_path, map_location=self.device, weights_only=False)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            self.model.load_state_dict(state_dict)
            print(f"[Model Loader] Loaded weights from {self.weights_path}")
        else:
            print(f"[Model Loader] Warning: Weights file '{self.weights_path}' not found. Using untrained weights.")

        self.model.eval()
        self.transform = get_vit_transform()

    def _build_architecture(self, architecture: str) -> Tuple[nn.Module, nn.Module]:
        from torchvision import models

        if architecture == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None, num_classes=2)
            return model, model.features[-1]
        if architecture == "resnet18":
            model = models.resnet18(weights=None, num_classes=2)
            return model, model.layer4[-1]
        raise ValueError(f"Unsupported custom architecture: {architecture}. Supported: ['efficientnet_b0', 'resnet18']")

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        if image.mode != "RGB":
            image = image.convert("RGB")

        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(self.model(tensor), dim=-1)[0]

        fake_prob = float(probs[FAKE_CLASS_IDX].item())
        return {
            "fake_probability": round(fake_prob, 4),
            "verdict": get_verdict(fake_prob),
            "raw_output": {
                "Real": round(float(probs[REAL_CLASS_IDX].item()), 4),
                "Fake": round(float(probs[FAKE_CLASS_IDX].item()), 4),
            },
            "model_name": self.model_name,
        }

    def generate_heatmap_and_regions(
        self,
        image: Image.Image,
        verdict: str = "real",
        fake_prob: float = 0.5,
    ) -> Tuple[Optional[str], List[Dict[str, Any]], str]:
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

            if image.mode != "RGB":
                image = image.convert("RGB")

            tensor = self.transform(image).unsqueeze(0).to(self.device)
            cam = GradCAM(model=self.model, target_layers=[self.target_layer])
            grayscale_cam = cam(
                input_tensor=tensor,
                targets=[ClassifierOutputTarget(FAKE_CLASS_IDX)],
            )[0]
            return self._render_cam_overlay_and_regions(grayscale_cam, image, verdict, fake_prob)
        except Exception as exc:
            print(f"[Grad-CAM] Error generating heatmap: {exc}")
            return None, [], build_forensic_rationale(verdict, fake_prob)


def create_model_loader(
    backend_type: Optional[str] = None,
    model_id: Optional[str] = None,
    device: Optional[str] = None,
) -> BaseDeepfakeModel:
    backend = (backend_type or MODEL_BACKEND).lower()
    active_device = device or DEVICE

    if backend == "huggingface":
        return HuggingFaceModel(model_id=model_id or MODEL_ID, device=active_device)
    if backend == "custom_pytorch":
        return CustomPyTorchModel(
            weights_path=CUSTOM_MODEL_PATH,
            architecture=CUSTOM_ARCHITECTURE,
            device=active_device,
        )
    raise ValueError(f"Unsupported MODEL_BACKEND '{backend}'. Must be 'huggingface' or 'custom_pytorch'.")
