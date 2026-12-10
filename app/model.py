from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

# Urutan kelas harus persis sama dengan index output saat training (0..30)
CLASS_NAMES: list[str] = [
    "asinan_jakarta",
    "ayam_betutu",
    "ayam_bumbu_rujak",
    "ayam_goreng",
    "bakso",
    "bebek_betutu",
    "bika_ambon",
    "bubur_manado",
    "gado_gado",
    "gudeg",
    "gulai_ikan_mas",
    "keladi",
    "kerak_telor",
    "klappertart",
    "kolak",
    "kue_lumpur",
    "laksa_bogor",
    "lumpia_semarang",
    "mie_aceh",
    "nagasari",
    "nasi_goreng",
    "nasi_padang",
    "papeda",
    "pempek",
    "rawon",
    "rendang",
    "rujak_cingur",
    "sate",
    "soerabi",
    "soto",
    "tahu_telur",
]

# Preprocessing standar torchvision EfficientNet-B0 (ImageNet normalization)
EVAL_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Ekstrak state_dict dari berbagai format simpanan PyTorch."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        return checkpoint
    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()
    raise ValueError(f"Format checkpoint tidak dikenali: {type(checkpoint)}")


def build_efficientnet_b0(num_classes: int) -> nn.Module:
    """Bangun arsitektur torchvision EfficientNet-B0 sesuai head 31 kelas."""
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


class FoodClassifier:
    """Wrapper inferensi EfficientNet-B0 untuk klasifikasi makanan Indonesia."""

    def __init__(self, weights_dir: Path, default_model: str = "efficientnet_b0_best.pth") -> None:
        self.weights_dir = weights_dir
        self.default_model = default_model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: dict[str, nn.Module] = {}

    def available_models(self) -> list[str]:
        """Daftar file .pth yang tersedia di folder project."""
        return sorted(p.name for p in self.weights_dir.glob("*.pth"))

    def get_model(self, model_name: str | None = None) -> tuple[str, nn.Module]:
        """Load dan cache model EfficientNet-B0 sesuai nama file checkpoint."""
        target_name = model_name or self.default_model
        if target_name not in self._models:
            # Cegah path traversal dengan memastikan hanya nama file valid
            available = self.available_models()
            if target_name not in available:
                raise FileNotFoundError(
                    f"Model '{target_name}' tidak ditemukan. Tersedia: {available}"
                )

            weight_path = self.weights_dir / target_name
            checkpoint = torch.load(weight_path, map_location=self.device, weights_only=True)
            state_dict = _extract_state_dict(checkpoint)

            model = build_efficientnet_b0(num_classes=len(CLASS_NAMES))
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            self._models[target_name] = model

        return target_name, self._models[target_name]

    def predict(
        self,
        image: Image.Image,
        top_k: int = 3,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Jalankan inferensi pada gambar PIL dan kembalikan Top-K prediksi."""
        used_model, model = self.get_model(model_name)

        # Perbaiki orientasi EXIF (penting untuk foto HP) & pastikan mode RGB
        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = EVAL_TRANSFORMS(rgb_image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        k = max(1, min(top_k, len(CLASS_NAMES)))
        top_probs, top_indices = torch.topk(probs, k=k)

        predictions = [
            {
                "class_id": CLASS_NAMES[idx],
                "class_index": int(idx),
                "confidence": round(float(prob), 6),
                "confidence_percent": round(float(prob) * 100.0, 2),
            }
            for prob, idx in zip(top_probs.tolist(), top_indices.tolist())
        ]

        return {
            "model_used": used_model,
            "device": str(self.device),
            "top_prediction": predictions[0],
            "top_k": predictions,
        }
