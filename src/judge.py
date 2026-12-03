import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path("data/processed")
CHECKPOINT_PATH = Path("checkpoints/judge.pt")
SEED = 42
BATCH_SIZE = 64
EPOCHS = 25
LR = 1e-3


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class JudgeCNN(nn.Module):
    """Classifieur CNN léger (32x32 RGB -> 8 classes) utilisé comme juge unique."""

    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.features = nn.Sequential(
            # Bloc 1 : 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Bloc 2 : 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Bloc 3 : 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Bloc 4 : 4x4 -> 2x2
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Prend x dans [0, 1] de forme [B, 3, 32, 32] et retourne un vecteur [B, 256]."""
        x_norm = (x - 0.5) / 0.5
        feat = self.features(x_norm)
        return feat.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Prend x dans [0, 1] de forme [B, 3, 32, 32] et retourne les logits [B, 8]."""
        x_norm = (x - 0.5) / 0.5
        feat = self.features(x_norm)
        return self.classifier(feat)


def load_split(split_name: str) -> TensorDataset:
    data = torch.load(DATA_DIR / f"{split_name}.pt", weights_only=True)
    images = data["images"].float() / 255.0
    labels = data["labels"].long()
    return TensorDataset(images, labels)


def load_judge(checkpoint_path: str | Path = CHECKPOINT_PATH, device: str = "cpu") -> JudgeCNN:
    """Charge le classifieur juge figé en mode évaluation (utilisé par eval.py)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = JudgeCNN(num_classes=ckpt.get("num_classes", 8)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * 8
    class_total = [0] * 8

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        for c in range(8):
            mask = y == c
            class_correct[c] += (preds[mask] == y[mask]).sum().item()
            class_total[c] += mask.sum().item()

    acc = 100.0 * correct / max(total, 1)
    per_class = {
        c: round(100.0 * class_correct[c] / max(class_total[c], 1), 2) for c in range(8)
    }
    return acc, per_class


def train_judge():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement du classifieur juge sur : {device}")

    with open(DATA_DIR / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    class_names = metadata["class_names"]

    train_loader = DataLoader(load_split("train"), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(load_split("val"), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(load_split("test"), batch_size=BATCH_SIZE, shuffle=False)

    model = JudgeCNN(num_classes=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            # Augmentation horizontale (préserve la couleur des cheveux et les lunettes)
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        scheduler.step()
        val_acc, _ = evaluate(model, val_loader, device)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            avg_loss = running_loss / len(train_loader.dataset)
            print(f"Époque {epoch:02d}/{EPOCHS:02d} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2f}%")

    elapsed = time.time() - start_time
    model.load_state_dict(best_state)
    test_acc, per_class_acc = evaluate(model, test_loader, device)

    print(f"\nEntraînement terminé en {elapsed:.1f} s.")
    print(f"Meilleure Val Acc : {best_val_acc:.2f}% | Test Acc finale : {test_acc:.2f}%")
    print("Précision par classe sur le jeu de test réel :")
    for c in range(8):
        print(f"  - Classe {c} ({class_names[str(c)]}) : {per_class_acc[c]:.2f}%")

    if test_acc < 95.0:
        print("\nATTENTION : Précision inférieure à 95%. Vérifiez les données avant de figer.")
    else:
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "num_classes": 8,
                "image_size": 32,
                "seed": SEED,
                "val_acc": round(best_val_acc, 2),
                "test_acc": round(test_acc, 2),
                "per_class_acc": per_class_acc,
                "class_names": class_names,
            },
            CHECKPOINT_PATH,
        )
        print(f"\nClassifieur juge figé et sauvegardé dans : {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train_judge()