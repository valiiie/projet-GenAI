"""Niveau 1 : GAN conditionnel pour les huit classes de visages cartoon 32×32.

Lancer depuis la racine du dépôt : python -m src.models.gan
Les sorties d'entraînement sont enregistrées dans outputs/ et le poids dans
checkpoints/gan.pt. Ne pas modifier les 1000 cas de configs/seeds.json.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import save_image

from src.metrics import diversity

DATA_PATH = Path("data/processed/train.pt")
SEEDS_PATH = Path("configs/seeds.json")
CHECKPOINT_PATH = Path("checkpoints/gan.pt")
OUTPUT_DIR = Path("outputs")
SEED = 42
LATENT_DIM = 128
NUM_CLASSES = 8
BATCH_SIZE = 64
EPOCHS = 60
LR = 2e-4
MAX_TRAIN_SECONDS = 28 * 60  # garder une marge pour le jalon de 30 min


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Generator(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.condition = nn.Embedding(num_classes, 32)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 32, 256 * 4 * 4),
            nn.Unflatten(1, (256, 4, 4)),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, z: Tensor, labels: Tensor) -> Tensor:
        return self.net(torch.cat([z, self.condition(labels)], dim=1))


class Discriminator(nn.Module):
    """Discriminateur à projection conditionnelle avec normalisation spectrale."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(3, 64, 4, stride=2, padding=1)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(64, 128, 4, stride=2, padding=1)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(128, 256, 4, stride=2, padding=1)), nn.LeakyReLU(0.2),
            nn.Flatten(), spectral_norm(nn.Linear(256 * 4 * 4, 256)), nn.LeakyReLU(0.2),
        )
        self.unconditional = spectral_norm(nn.Linear(256, 1))
        self.condition = nn.Embedding(num_classes, 256)

    def forward(self, images: Tensor, labels: Tensor) -> Tensor:
        features = self.net(images)
        return self.unconditional(features).flatten() + (
            features * self.condition(labels)
        ).sum(dim=1) / (features.shape[1] ** 0.5)


def _noise(seeds: Tensor, latent_dim: int, device: torch.device) -> Tensor:
    # Générateur CPU par image : les graines restent stables quel que soit le batch.
    return torch.stack([
        torch.randn(latent_dim, generator=torch.Generator(device="cpu").manual_seed(int(seed)))
        for seed in seeds.tolist()
    ]).to(device)


def load_gan(checkpoint_path: str | Path = CHECKPOINT_PATH, device: str = "cpu") -> Generator:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = Generator(ckpt["num_classes"], ckpt["latent_dim"]).to(device)
    model.load_state_dict(ckpt["generator_state_dict"])
    return model.eval()


@torch.no_grad()
def generate_batch(labels: Tensor, seeds: Tensor, *, model: Generator) -> Tensor:
    """Interface eval.py : mêmes (labels, graines) → mêmes images [0,1]."""
    device = next(model.parameters()).device
    labels = labels.to(device=device, dtype=torch.long).flatten()
    seeds = seeds.long().cpu().flatten()
    if len(labels) != len(seeds):
        raise ValueError("Il faut une graine par étiquette")
    return model(_noise(seeds, model.latent_dim, device), labels)


@torch.no_grad()
def generate_from_seeds(
    seeds_list: list[dict], checkpoint_path: str | Path = CHECKPOINT_PATH,
    device: str = "cpu",
) -> Tensor:
    """Même interface de commodité que src.models.vae.generate_from_seeds."""
    model = load_gan(checkpoint_path, device)
    output = []
    for i in range(0, len(seeds_list), BATCH_SIZE):
        cases = seeds_list[i:i + BATCH_SIZE]
        labels = torch.tensor([case["class_id"] for case in cases])
        seeds = torch.tensor([case["seed"] for case in cases])
        output.append(generate_batch(labels, seeds, model=model).cpu())
    return torch.cat(output)


def _fixed_cases() -> list[dict]:
    with SEEDS_PATH.open(encoding="utf-8") as source:
        return json.load(source)


@torch.no_grad()
def _monitor(model: Generator, cases: list[dict], epoch: int, output_dir: Path) -> float:
    model.eval()
    # 16 échantillons par classe : le suivi reste rapide sur CPU.
    selected = [
        case for c in range(NUM_CLASSES)
        for case in [x for x in cases if x["class_id"] == c][:16]
    ]
    images = []
    for i in range(0, len(selected), BATCH_SIZE):
        part = selected[i:i + BATCH_SIZE]
        labels = torch.tensor([x["class_id"] for x in part])
        seeds = torch.tensor([x["seed"] for x in part])
        images.append(generate_batch(labels, seeds, model=model).cpu())
    images = torch.cat(images)
    labels = torch.tensor([x["class_id"] for x in selected])
    score = float(diversity(images, labels)["diversity_macro"])
    # Une grille identique à chaque époque de suivi permet d'inspecter l'effondrement.
    save_image(images[::4], output_dir / f"gan_epoch_{epoch:03d}.png", nrow=8)
    return score


def train_gan() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = torch.load(DATA_PATH, map_location="cpu", weights_only=True)
    images = dataset["images"].float() / 255
    labels = dataset["labels"].long()
    loader = DataLoader(TensorDataset(images, labels), batch_size=BATCH_SIZE, shuffle=True)
    cases = _fixed_cases()
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    optim_g = torch.optim.Adam(generator.parameters(), lr=LR, betas=(0.0, 0.9))
    optim_d = torch.optim.Adam(discriminator.parameters(), lr=LR, betas=(0.0, 0.9))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    history = []
    for epoch in range(1, EPOCHS + 1):
        generator.train()
        discriminator.train()
        loss_d_total = loss_g_total = 0.0
        for real, y in loader:
            real, y = real.to(device), y.to(device)
            z = torch.randn(len(y), LATENT_DIM, device=device)
            fake = generator(z, y)
            optim_d.zero_grad(set_to_none=True)
            d_loss = F.relu(1 - discriminator(real, y)).mean() + F.relu(
                1 + discriminator(fake.detach(), y)
            ).mean()
            d_loss.backward()
            optim_d.step()

            # Bloquer les poids du juge pendant la mise à jour du générateur.
            for p in discriminator.parameters():
                p.requires_grad_(False)
            optim_g.zero_grad(set_to_none=True)
            g_loss = -discriminator(generator(torch.randn(len(y), LATENT_DIM, device=device), y), y).mean()
            g_loss.backward()
            optim_g.step()
            for p in discriminator.parameters():
                p.requires_grad_(True)
            loss_d_total += d_loss.item() * len(y)
            loss_g_total += g_loss.item() * len(y)

        record = {"epoch": epoch, "loss_d": loss_d_total / len(images),
                  "loss_g": loss_g_total / len(images), "diversity_macro": ""}
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            record["diversity_macro"] = _monitor(generator, cases, epoch, OUTPUT_DIR)
            print(f"Époque {epoch:03d} | D {record['loss_d']:.3f} | G {record['loss_g']:.3f} | diversité {record['diversity_macro']:.3f}")
        history.append(record)
        # Sauvegarder même si l'entraînement dépasse le temps alloué.
        if time.monotonic() - started > MAX_TRAIN_SECONDS:
            print("Limite de temps atteinte ; sauvegarde du modèle courant.")
            break

    with (OUTPUT_DIR / "gan_training.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=("epoch", "loss_d", "loss_g", "diversity_macro"))
        writer.writeheader()
        writer.writerows(history)
    torch.save({"generator_state_dict": generator.state_dict(), "num_classes": NUM_CLASSES,
                "latent_dim": LATENT_DIM, "epochs": len(history), "seed": SEED,
                "train_time_sec": round(time.monotonic() - started, 2)}, CHECKPOINT_PATH)
    print(f"Poids : {CHECKPOINT_PATH} | suivi : {OUTPUT_DIR / 'gan_training.csv'}")
    export_five_errors(generator, cases, device)
    make_progress_video(OUTPUT_DIR)


@torch.no_grad()
def export_five_errors(model: Generator, cases: list[dict], device: torch.device) -> None:
    """Exporte cinq contre-exemples reproductibles pour commentaire humain."""
    from src.judge import load_judge

    judge_path = Path("checkpoints/judge.pt")
    if not judge_path.exists():
        print("Juge absent : impossible de sélectionner les cinq erreurs.")
        return
    judge = load_judge(judge_path, device=str(device))
    model.eval()
    candidates = []
    for i in range(0, len(cases), BATCH_SIZE):
        part = cases[i:i + BATCH_SIZE]
        labels = torch.tensor([x["class_id"] for x in part], device=device)
        seeds = torch.tensor([x["seed"] for x in part])
        generated = generate_batch(labels, seeds, model=model)
        probabilities = judge(generated).softmax(dim=1)
        for j, case in enumerate(part):
            true_class = int(labels[j])
            predicted = int(probabilities[j].argmax())
            candidates.append((predicted == true_class, float(probabilities[j, true_class]),
                               case, generated[j].cpu()))
    # D'abord les classifications incorrectes, puis la probabilité la plus basse.
    candidates.sort(key=lambda x: (x[0], x[1]))
    rows = []
    for rank, (_, confidence, case, image) in enumerate(candidates[:5], start=1):
        filename = f"gan_error_{rank}_seed_{case['seed']}.png"
        save_image(image, OUTPUT_DIR / filename)
        rows.append({"rank": rank, "case_id": case["id"], "seed": case["seed"],
                     "class_id": case["class_id"], "target_probability": confidence,
                     "image": filename, "human_comment": "À commenter après inspection visuelle"})
    with (OUTPUT_DIR / "gan_five_errors.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Cinq images à commenter : {OUTPUT_DIR / 'gan_five_errors.csv'}")


def make_progress_video(output_dir: Path = OUTPUT_DIR) -> None:
    """Assemble les grilles successives en vidéo MP4 si ffmpeg est installé."""
    frames = sorted(output_dir.glob("gan_epoch_*.png"))
    if not frames:
        return
    if not shutil.which("ffmpeg"):
        print("Vidéo MP4 : installer ffmpeg puis relancer make_progress_video().")
        return
    # Fichier de liste pour concat demuxer ; aucun média extérieur au projet.
    listing = output_dir / "gan_frames.txt"
    listing.write_text("".join(f"file '{frame.name}'\nduration 0.6\n" for frame in frames)
                       + f"file '{frames[-1].name}'\n", encoding="utf-8")
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
        "-i", listing.name, "-vf", "fps=5,format=yuv420p",
        "-c:v", "libx264", "gan_progress.mp4",
    ], cwd=output_dir, check=True)
    print(f"Clip : {output_dir / 'gan_progress.mp4'}")


if __name__ == "__main__":
    train_gan()
