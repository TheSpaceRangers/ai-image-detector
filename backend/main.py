"""
main.py — API FastAPI pour le détecteur d'images IA.
Supporte v1 (CIFAKE / best_detector.pt) et v2 (GenImage / best_detector_v2.pt).
Sélection via la variable d'environnement MODEL_VERSION (défaut : 1).
"""

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).parent
VERSION  = int(os.getenv("MODEL_VERSION", "1"))

if VERSION == 2:
    from detector_v2 import AIDetectorV2 as ModelClass, val_transform, device
    CHECKPOINT_PATH = BASE_DIR / "models" / "best_detector_v2.pt"
else:
    from detector import AIDetector as ModelClass, val_transform, device
    CHECKPOINT_PATH = BASE_DIR / "models" / "best_detector.pt"

model: ModelClass


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = ModelClass().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    model.eval()
    print(f"Modèle v{VERSION} chargé ({device}) — {CHECKPOINT_PATH.name}")
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Image non reconnue")

    tensor = val_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(tensor)
        # v1 : sigmoid déjà appliqué. v2 : logit brut → sigmoid ici
        prob = (torch.sigmoid(out) if VERSION == 2 else out).item()

    label      = "REAL" if prob > 0.5 else "FAKE"
    confidence = prob if label == "REAL" else (1 - prob)
    return {
        "label":      label,
        "confidence": round(confidence, 4),
        "raw_score":  round(prob, 4),
        "model":      f"v{VERSION}",
    }
