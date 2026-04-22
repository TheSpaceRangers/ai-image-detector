# AI Image Detector

Classifieur binaire **image réelle vs image générée par IA**, entraîné sur [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images).

**Résultats sur le test set CIFAKE (20 000 images) :**

| Métrique | Score |
|---|---|
| Accuracy | 98% |
| F1 FAKE | 0.98 |
| F1 REAL | 0.98 |

> ⚠️ Modèle entraîné sur Stable Diffusion v1.4 uniquement — performance limitée sur d'autres générateurs (MidJourney, DALL-E, Flux…)

---

## Stack

- **Backend** — Python 3.14, PyTorch, EfficientNet-B0, FastAPI
- **Frontend** — React 19, Vite, TypeScript
- **Device** — Apple Silicon MPS / CUDA

---

## Structure

```
ai-image-detector/
├── backend/
│   ├── detector.py      # Modèle + entraînement
│   ├── main.py          # API FastAPI
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   └── App.css
│   └── vite.config.ts
└── .gitignore
```

---

## Installation

### Backend

```bash
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate

pip install -r backend/requirements.txt
```

### Dataset (entraînement uniquement)

```bash
kaggle datasets download birdy654/cifake-real-and-ai-generated-synthetic-images \
  -p backend/data/cifake --unzip
```

### Frontend

```bash
cd frontend
npm install
```

---

## Entraînement

```bash
cd backend
source ../.venv/bin/activate
python detector.py
```

Le checkpoint est sauvegardé dans `backend/models/best_detector.pt`.

---

## Lancement de l'app

```bash
# Terminal 1 — backend (port 8000)
cd backend
source ../.venv/bin/activate
uvicorn main:app --reload

# Terminal 2 — frontend (port 5173)
cd frontend
npm run dev
```

Ouvre [http://localhost:5173](http://localhost:5173), glisse une image et le modèle prédit **REAL** ou **FAKE** avec un score de confiance.

---

## Contexte

Projet réalisé dans le cadre du TP *Introduction aux IA Génératives* — Nexa Digital School.
