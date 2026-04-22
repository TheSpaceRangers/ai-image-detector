"""
detector_v2.py — Classifieur binaire généraliste image réelle vs image générée par IA.
Fine-tuning EfficientNet-B0 sur GenImage (1.3M images, 8 générateurs).

Optimisé pour GPU à VRAM limitée (ex. Quadro K620 2GB) :
  - Mixed precision (fp16) via torch.cuda.amp
  - Gradient accumulation (batch effectif = BATCH_SIZE × ACCUMULATION_STEPS)
  - BCEWithLogitsLoss (plus stable en fp16 que BCELoss + Sigmoid)
  - Matplotlib headless (backend Agg) pour serveur sans affichage
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless — pas de display requis
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import classification_report, confusion_matrix
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR   = Path("data/genimage")
MODEL_DIR  = Path("models")
CHECKPOINT_PATH = MODEL_DIR / "best_detector_v2.pt"

# K620 : 2GB VRAM → batch physique petit + accumulation
BATCH_SIZE         = 8     # images par forward/backward pass
ACCUMULATION_STEPS = 8     # gradient accumulé → batch effectif = 64
NUM_WORKERS        = 4     # 6 cœurs dispo, 4 pour le data loading
VAL_SPLIT          = 0.1

PHASE1_EPOCHS = 5
PHASE2_EPOCHS = 15
LR_PHASE1     = 1e-3
LR_PHASE2     = 1e-4

# Limite optionnelle pour tester rapidement (None = dataset complet)
MAX_SAMPLES: int | None = None  # ex: 200_000 pour un run de validation

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")
if device.type == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

train_transform = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(p=0.1),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    T.RandomGrayscale(p=0.05),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------------
# Dataset GenImage
#
# Structure attendue après téléchargement :
#   data/genimage/
#   ├── train/
#   │   ├── REAL/       (images ImageNet)
#   │   └── FAKE/       (tous les générateurs fusionnés OU sous-dossiers)
#   └── val/            (optionnel, sinon on split le train)
#       ├── REAL/
#       └── FAKE/
#
# Si les générateurs sont en sous-dossiers séparés, utilise
# scripts/merge_genimage.py pour les fusionner (ou pointe FAKE_DIRS).
# ---------------------------------------------------------------------------


class BinaryImageDataset(Dataset):
    """Dataset binaire REAL/FAKE depuis des dossiers explicites."""

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(
        self,
        real_dirs: list[Path],
        fake_dirs: list[Path],
        transform: T.Compose | None = None,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.transform = transform

        real_paths = self._collect(real_dirs)
        fake_paths = self._collect(fake_dirs)

        # Équilibrage optionnel : limiter au min des deux classes
        if max_samples is not None:
            per_class = max_samples // 2
            real_paths = real_paths[:per_class]
            fake_paths = fake_paths[:per_class]

        # label : FAKE=0, REAL=1  (cohérent avec v1)
        self.samples = [(p, 1) for p in real_paths] + [(p, 0) for p in fake_paths]

    def _collect(self, dirs: list[Path]) -> list[Path]:
        paths: list[Path] = []
        for d in dirs:
            paths.extend(
                p for p in d.rglob("*") if p.suffix.lower() in self.EXTENSIONS
            )
        return sorted(paths)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_dataloaders(data_dir: Path) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Construit les DataLoaders depuis la structure GenImage."""

    train_dir = data_dir / "train"
    val_dir   = data_dir / "val"

    real_train = [train_dir / "REAL"]
    fake_train = _discover_fake_dirs(train_dir / "FAKE")

    full_train = BinaryImageDataset(real_train, fake_train, train_transform, MAX_SAMPLES)

    # Val set : dossier dédié ou split du train
    if val_dir.exists():
        real_val = [val_dir / "REAL"]
        fake_val = _discover_fake_dirs(val_dir / "FAKE")
        val_dataset  = BinaryImageDataset(real_val, fake_val, val_transform, MAX_SAMPLES)
        train_dataset = full_train
    else:
        val_size   = int(len(full_train) * VAL_SPLIT)
        train_size = len(full_train) - val_size
        train_dataset, val_dataset = random_split(
            full_train, [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )

    # Test set : val si pas de dossier test séparé
    test_dir = data_dir / "test"
    if test_dir.exists():
        test_dataset = BinaryImageDataset(
            [test_dir / "REAL"], _discover_fake_dirs(test_dir / "FAKE"), val_transform
        )
    else:
        test_dataset = val_dataset

    loader_kwargs = dict(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )
    train_loader = DataLoader(train_dataset, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_dataset,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_dataset,  shuffle=False, **loader_kwargs)

    print(f"Train : {len(train_dataset):,} | Val : {len(val_dataset):,} | Test : {len(test_dataset):,}")
    return train_loader, val_loader, test_loader


def _discover_fake_dirs(fake_root: Path) -> list[Path]:
    """Retourne fake_root si plat, ou ses sous-dossiers si multi-générateurs."""
    if not fake_root.exists():
        raise FileNotFoundError(f"Dossier FAKE introuvable : {fake_root}")
    subdirs = [d for d in fake_root.iterdir() if d.is_dir()]
    return subdirs if subdirs else [fake_root]

# ---------------------------------------------------------------------------
# Modèle
# ---------------------------------------------------------------------------


class AIDetectorV2(nn.Module):
    """EfficientNet-B0 sans Sigmoid final — compatible BCEWithLogitsLoss."""

    def __init__(self) -> None:
        super().__init__()
        backbone = models.efficientnet_b0(weights="IMAGENET1K_V1")
        self.features   = backbone.features
        self.pool       = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            # Pas de Sigmoid → BCEWithLogitsLoss (stable en fp16)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

# ---------------------------------------------------------------------------
# Training / évaluation
# ---------------------------------------------------------------------------


def freeze_backbone(model: AIDetectorV2) -> None:
    for p in model.features.parameters():
        p.requires_grad = False


def unfreeze_last_layers(model: AIDetectorV2, n_blocks: int = 3) -> None:
    for block in list(model.features.children())[-n_blocks:]:
        for p in block.parameters():
            p.requires_grad = True


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
) -> float:
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, (images, labels) in enumerate(tqdm(loader, leave=False, desc="train")):
        images = images.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        with autocast():
            preds = model(images)
            loss  = criterion(preds, labels) / ACCUMULATION_STEPS

        scaler.scale(loss).backward()
        total_loss += loss.item() * ACCUMULATION_STEPS * images.size(0)

        if (step + 1) % ACCUMULATION_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

    # Flush residuel
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct    = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        with autocast():
            logits = model(images)
            loss   = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds       = (torch.sigmoid(logits) > 0.5).float()
        correct    += (preds == labels).sum().item()

    return total_loss / len(loader.dataset), correct / len(loader.dataset)


@torch.no_grad()
def full_evaluation(model: nn.Module, loader: DataLoader) -> None:
    model.eval()
    all_preds:  list[int] = []
    all_labels: list[int] = []

    for images, labels in tqdm(loader, desc="Test set"):
        images = images.to(device, non_blocking=True)
        with autocast():
            logits = model(images)
        preds = (torch.sigmoid(logits) > 0.5).long().squeeze(1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())

    print("\n--- Rapport de classification ---")
    print(classification_report(all_labels, all_preds, target_names=["FAKE", "REAL"]))

    cm = confusion_matrix(all_labels, all_preds)
    print("Matrice de confusion :")
    print(cm)
    _plot_confusion_matrix(cm)


def _plot_confusion_matrix(cm: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["FAKE", "REAL"])
    ax.set_yticklabels(["FAKE", "REAL"])
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.colorbar(im); plt.tight_layout()
    plt.savefig("confusion_matrix_v2.png", dpi=150)
    print("→ confusion_matrix_v2.png")
    plt.close()


def _plot_history(
    train_losses: list[float],
    val_losses:   list[float],
    val_accs:     list[float],
) -> None:
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, train_losses, label="Train loss")
    ax1.plot(epochs, val_losses,   label="Val loss")
    ax1.set_title("Courbe de loss"); ax1.set_xlabel("Epoch"); ax1.legend()
    ax2.plot(epochs, val_accs, color="green", label="Val accuracy")
    ax2.set_title("Accuracy val"); ax2.set_xlabel("Epoch"); ax2.legend()
    plt.tight_layout()
    plt.savefig("training_history_v2.png", dpi=150)
    print("→ training_history_v2.png")
    plt.close()

# ---------------------------------------------------------------------------
# Entraînement principal
# ---------------------------------------------------------------------------


def run_training() -> None:
    MODEL_DIR.mkdir(exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(DATA_DIR)

    model     = AIDetectorV2().to(device)
    criterion = nn.BCEWithLogitsLoss()
    scaler    = GradScaler(enabled=(device.type == "cuda"))

    train_losses: list[float] = []
    val_losses:   list[float] = []
    val_accs:     list[float] = []
    best_val_acc = 0.0

    # ------------------------------------------------------------------
    # Phase 1 — backbone gelé
    # ------------------------------------------------------------------
    print(f"\n=== Phase 1 : backbone gelé (batch effectif = {BATCH_SIZE * ACCUMULATION_STEPS}) ===")
    freeze_backbone(model)
    print(f"Paramètres entraînables : {count_trainable(model):,}")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR_PHASE1
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5
    )

    for epoch in range(1, PHASE1_EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_acc)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch:>2}/{PHASE1_EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | lr={lr:.2e} | {time.time()-t0:.0f}s"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  ✓ Checkpoint sauvegardé (val_acc={val_acc:.4f})")

    # ------------------------------------------------------------------
    # Phase 2 — fine-tuning
    # ------------------------------------------------------------------
    print("\n=== Phase 2 : fine-tuning backbone (derniers blocs) ===")
    unfreeze_last_layers(model, n_blocks=3)
    print(f"Paramètres entraînables : {count_trainable(model):,}")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR_PHASE2
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=3, factor=0.5
    )

    for epoch in range(1, PHASE2_EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_acc)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch:>2}/{PHASE2_EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | lr={lr:.2e} | {time.time()-t0:.0f}s"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  ✓ Checkpoint sauvegardé (val_acc={val_acc:.4f})")

    # ------------------------------------------------------------------
    # Évaluation finale
    # ------------------------------------------------------------------
    print(f"\n=== Évaluation finale (best val_acc={best_val_acc:.4f}) ===")
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    _plot_history(train_losses, val_losses, val_accs)
    full_evaluation(model, test_loader)


# ---------------------------------------------------------------------------
# Inférence
# ---------------------------------------------------------------------------


def predict_image(image_path: str, model_path: str = str(CHECKPOINT_PATH)) -> dict:
    """Prédit si une image est réelle ou générée par IA."""
    model = AIDetectorV2().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    image  = Image.open(image_path).convert("RGB")
    tensor = val_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(tensor).item()
    prob = torch.sigmoid(torch.tensor(logit)).item()

    label      = "REAL" if prob > 0.5 else "FAKE"
    confidence = prob if label == "REAL" else (1 - prob)
    return {"label": label, "confidence": round(confidence, 4), "raw_score": round(prob, 4)}


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_training()
