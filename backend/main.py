from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import io

from detector import AIDetector, val_transform, device

CHECKPOINT_PATH = Path(__file__).parent / "models" / "best_detector.pt"

model: AIDetector


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = AIDetector().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    model.eval()
    print(f"Modèle chargé ({device})")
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
        prob = model(tensor).item()

    label = "REAL" if prob > 0.5 else "FAKE"
    confidence = prob if label == "REAL" else (1 - prob)
    return {"label": label, "confidence": round(confidence, 4), "raw_score": round(prob, 4)}
