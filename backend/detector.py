"""
detector.py — Classifieur binaire image réelle vs image générée par IA.
Fine-tuning EfficientNet-B0 sur le dataset CIFAKE.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR = Path("data/cifake")
MODEL_DIR = Path("models")
CHECKPOINT_PATH = MODEL_DIR / "best_detector.pt"

BATCH_SIZE = 64
NUM_WORKERS = 0
PHASE1_EPOCHS = 5
PHASE2_EPOCHS = 12
LR_PHASE1 = 1e-3
LR_PHASE2 = 1e-4
VAL_SPLIT = 0.1

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}")

# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

train_transform = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class AIDetector(nn.Module):
    """EfficientNet-B0 fine-tuné en classifieur binaire réel/IA."""

    def __init__(self) -> None:
        super().__init__()
        backbone = models.efficientnet_b0(weights="IMAGENET1K_V1")
        self.features = backbone.features
        self.pool = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------


def get_dataloaders(
    data_dir: Path,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Charge CIFAKE et retourne train/val/test DataLoaders."""
    full_train = ImageFolder(data_dir / "train", transform=train_transform)
    test_dataset = ImageFolder(data_dir / "test", transform=val_transform)

    val_size = int(len(full_train) * VAL_SPLIT)
    train_size = len(full_train) - val_size
    train_dataset, val_dataset = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    # val utilise val_transform (pas d'augmentation)
    val_dataset.dataset = ImageFolder(data_dir / "train", transform=val_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False
    )

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    print(f"Classes: {full_train.classes}")  # ['FAKE', 'REAL'] or ['REAL', 'FAKE']
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    for images, labels in tqdm(loader, leave=False, desc="train"):
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        preds = model(images)
        loss = criterion(preds, labels)
        total_loss += loss.item() * images.size(0)
        correct += ((preds > 0.5).float() == labels).sum().item()

    avg_loss = total_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)
    return avg_loss, accuracy


# ---------------------------------------------------------------------------
# Full evaluation with sklearn metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def full_evaluation(model: nn.Module, loader: DataLoader) -> None:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in tqdm(loader, desc="Evaluating test set"):
        images = images.to(device)
        preds = model(images)
        binary_preds = (preds > 0.5).long().squeeze(1).cpu().tolist()
        all_preds.extend(binary_preds)
        all_labels.extend(labels.tolist())

    print("\n--- Rapport de classification ---")
    # CIFAKE: ImageFolder trie alphabétiquement → FAKE=0, REAL=1
    print(classification_report(all_labels, all_preds, target_names=["FAKE", "REAL"]))

    cm = confusion_matrix(all_labels, all_preds)
    print("Matrice de confusion:")
    print(cm)

    plot_confusion_matrix(cm)


def plot_confusion_matrix(cm: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["FAKE", "REAL"])
    ax.set_yticklabels(["FAKE", "REAL"])
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Matrice de confusion sauvegardée dans confusion_matrix.png")
    plt.show()


def plot_history(
    train_losses: list[float],
    val_losses: list[float],
    val_accs: list[float],
) -> None:
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_losses, label="Train loss")
    ax1.plot(epochs, val_losses, label="Val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Courbe de loss")
    ax1.legend()

    ax2.plot(epochs, val_accs, label="Val accuracy", color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy validation")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    print("Courbes sauvegardées dans training_history.png")
    plt.show()


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def freeze_backbone(model: AIDetector) -> None:
    for param in model.features.parameters():
        param.requires_grad = False


def unfreeze_last_layers(model: AIDetector, n_blocks: int = 3) -> None:
    """Dégèle les n derniers blocs MBConv du backbone EfficientNet."""
    blocks = list(model.features.children())
    for block in blocks[-n_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_training() -> None:
    MODEL_DIR.mkdir(exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(DATA_DIR)

    model = AIDetector().to(device)
    criterion = nn.BCELoss()

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_accs: list[float] = []
    best_val_acc = 0.0

    # ------------------------------------------------------------------
    # Phase 1 — backbone gelé
    # ------------------------------------------------------------------
    print("\n=== Phase 1 : backbone gelé ===")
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
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_acc)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch:>2}/{PHASE1_EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | lr={lr:.2e} | {time.time()-t0:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  ✓ Checkpoint sauvegardé (val_acc={val_acc:.4f})")

    # ------------------------------------------------------------------
    # Phase 2 — fine-tuning dernières couches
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
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_acc)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch:>2}/{PHASE2_EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | lr={lr:.2e} | {time.time()-t0:.1f}s"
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
    plot_history(train_losses, val_losses, val_accs)
    full_evaluation(model, test_loader)


# ---------------------------------------------------------------------------
# Inference utilitaire
# ---------------------------------------------------------------------------


def predict_image(image_path: str, model_path: str = str(CHECKPOINT_PATH)) -> dict:
    """Prédit si une image est réelle ou générée par IA."""
    from PIL import Image

    model = AIDetector().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    image = Image.open(image_path).convert("RGB")
    tensor = val_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = model(tensor).item()

    label = "REAL" if prob > 0.5 else "FAKE"
    confidence = prob if label == "REAL" else (1 - prob)
    return {"label": label, "confidence": confidence, "raw_score": prob}


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_training()
