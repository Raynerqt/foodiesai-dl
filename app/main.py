from __future__ import annotations

import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.model import CLASS_NAMES, FoodClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
RECIPES_PATH = Path(__file__).resolve().parent / "data" / "recipes.json"
STATIC_DIR = BASE_DIR / "static"
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

DEFAULT_MODEL = os.getenv("MODEL_NAME", "efficientnet_b0_best.pth")

classifier = FoodClassifier(weights_dir=BASE_DIR, default_model=DEFAULT_MODEL)
recipes_db: dict[str, dict[str, Any]] = {}


def load_recipes() -> dict[str, dict[str, Any]]:
    """Muat database resep dari recipes.json dan validasi kelengkapan kelas."""
    with RECIPES_PATH.open("r", encoding="utf-8") as f:
        data: dict[str, dict[str, Any]] = json.load(f)

    missing = [cls for cls in CLASS_NAMES if cls not in data]
    if missing:
        raise RuntimeError(f"Resep belum tersedia untuk kelas: {missing}")
    return data


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload resep dan model PyTorch sekali saat server startup."""
    global recipes_db
    recipes_db = load_recipes()

    available = classifier.available_models()
    if available:
        target = DEFAULT_MODEL if DEFAULT_MODEL in available else available[0]
        classifier.default_model = target
        classifier.get_model(target)

    yield


app = FastAPI(
    title="DapurVision — Pengenal Makanan & Resep Nusantara",
    description="API klasifikasi makanan Indonesia menggunakan EfficientNet-B0 (PyTorch) + Resep otomatis.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Sajikan halaman utama web."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Cek status server, device inferensi, dan model yang tersedia."""
    return {
        "status": "ok",
        "device": str(classifier.device),
        "default_model": classifier.default_model,
        "available_models": classifier.available_models(),
        "num_classes": len(CLASS_NAMES),
        "num_recipes": len(recipes_db),
    }


@app.get("/api/recipes")
async def list_recipes() -> dict[str, Any]:
    """Kembalikan seluruh daftar resep makanan dari database resep."""
    items = [
        {"class_id": cls, **recipe}
        for cls, recipe in sorted(recipes_db.items(), key=lambda kv: kv[1].get("index", 999))
    ]
    return {"total": len(items), "recipes": items}


@app.get("/api/recipes/{class_id}")
async def get_recipe(class_id: str) -> dict[str, Any]:
    """Ambil detail resep berdasarkan class_id."""
    if class_id not in recipes_db:
        raise HTTPException(status_code=404, detail=f"Resep '{class_id}' tidak ditemukan.")
    return {"class_id": class_id, **recipes_db[class_id]}


@app.post("/api/predict")
async def predict_food(
    file: UploadFile = File(...),
    model_name: str | None = Form(default=None),
    top_k: int = Form(default=3),
) -> dict[str, Any]:
    """Terima gambar makanan, prediksi kelas dengan PyTorch, dan kembalikan resepnya."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File yang diunggah harus berupa gambar.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar melebihi batas 10 MB.")

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="File tidak dapat dibaca sebagai gambar valid.") from exc

    try:
        result = classifier.predict(image=image, top_k=top_k, model_name=model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    enriched_top_k = []
    for item in result["top_k"]:
        recipe_meta = recipes_db.get(item["class_id"], {})
        enriched_top_k.append(
            {
                **item,
                "name": recipe_meta.get("name", item["class_id"]),
                "region": recipe_meta.get("region", "Nusantara"),
                "category": recipe_meta.get("category", "Kuliner"),
            }
        )

    top_class_id = result["top_prediction"]["class_id"]
    top_recipe = {"class_id": top_class_id, **recipes_db[top_class_id]}

    return {
        "model_used": result["model_used"],
        "device": result["device"],
        "prediction": enriched_top_k[0],
        "alternatives": enriched_top_k,
        "recipe": top_recipe,
    }
