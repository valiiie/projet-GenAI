"""Niveau 2 : diffusion conditionnelle 32×32 (DDPM, CFG et DDIM explicites).

Depuis la racine du dépôt : python -m src.models.diffusion
Poids, courbes, exemples et vidéo sont produits dans checkpoints/ et outputs/.
"""

from __future__ import annotations

import csv
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import save_image

DATA_PATH = Path("data/processed/train.pt")
SEEDS_PATH = Path("configs/seeds.json")
CHECKPOINT_PATH = Path("checkpoints/diffusion.pt")
OUTPUT_DIR = Path("outputs")
CLASSES = 8
STEPS = 100
EPOCHS = 50
BATCH_SIZE = 64
LR = 2e-4
DROP_CONDITION = 0.15
GUIDANCE = 2.0
SEED = 42
MAX_TRAIN_SECONDS = 26 * 60


def set_seed(value: int = SEED) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def timestep_embedding(t: Tensor, width: int = 64) -> Tensor:
    half = width // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
    phase = t.float()[:, None] * frequencies[None]
    return torch.cat((phase.sin(), phase.cos()), dim=1)


class Residual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, condition_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.condition = nn.Linear(condition_dim, out_channels)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = hidden + self.condition(condition)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return (hidden + self.skip(x)) / math.sqrt(2)


class NoisePredictor(nn.Module):
    """Petit U-Net ; classe 8 = condition nulle pour le CFG."""

    def __init__(self, classes: int = CLASSES):
        super().__init__()
        self.classes = classes
        self.null_class = classes
        self.class_emb = nn.Embedding(classes + 1, 128)
        self.time_mlp = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.input = nn.Conv2d(3, 32, 3, padding=1)
        self.enc32 = Residual(32, 32)
        self.down16 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.enc16 = Residual(64, 64)
        self.down8 = nn.Conv2d(64, 96, 3, stride=2, padding=1)
        self.middle = Residual(96, 96)
        self.dec16 = Residual(96 + 64, 64)
        self.dec32 = Residual(64 + 32, 32)
        self.output_norm = nn.GroupNorm(8, 32)
        self.output = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, image: Tensor, step: Tensor, label: Tensor) -> Tensor:
        condition = self.time_mlp(timestep_embedding(step)) + self.class_emb(label)
        x32 = self.enc32(self.input(image), condition)
        x16 = self.enc16(self.down16(x32), condition)
        x8 = self.middle(self.down8(x16), condition)
        up16 = self.dec16(torch.cat((F.interpolate(x8, scale_factor=2, mode="nearest"), x16), 1), condition)
        up32 = self.dec32(torch.cat((F.interpolate(up16, scale_factor=2, mode="nearest"), x32), 1), condition)
        return self.output(F.silu(self.output_norm(up32)))


class Diffusion:
    def __init__(self, steps: int = STEPS, device: str | torch.device = "cpu", beta_end: float = 0.1):
        if steps < 2:
            raise ValueError("Il faut au moins 2 pas de diffusion")
        self.device = torch.device(device)
        self.steps = steps
        # 100 pas : alpha_bar final ~0.0056, assez proche d'un bruit pur.
        self.beta = torch.linspace(1e-4, beta_end, steps, device=self.device)
        self.alpha = 1 - self.beta
        self.alpha_bar = self.alpha.cumprod(dim=0)

    def noisy(self, clean: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        coefficient = self.alpha_bar[t].view(-1, 1, 1, 1)
        return coefficient.sqrt() * clean + (1 - coefficient).sqrt() * noise

    @torch.no_grad()
    def sample(
        self, model: NoisePredictor, labels: Tensor, seeds: Tensor, *,
        method: str = "ddim", ddim_steps: int = 20, guidance: float = GUIDANCE,
        snapshots: dict[int, Tensor] | None = None,
    ) -> Tensor:
        """DDPM ancestral ou DDIM déterministe (eta=0), avec CFG manuel."""
        if method not in ("ddpm", "ddim"):
            raise ValueError("method doit être 'ddpm' ou 'ddim'")
        if method == "ddim" and not 1 <= ddim_steps <= self.steps:
            raise ValueError("DDIM requiert 1 <= ddim_steps <= steps")
        if guidance < 0 or len(labels) != len(seeds) or not len(labels):
            raise ValueError("Étiquettes, graines ou CFG invalides")
        labels = labels.to(self.device, dtype=torch.long).flatten()
        generators = [torch.Generator(device="cpu").manual_seed(int(seed)) for seed in seeds.cpu().tolist()]

        def fixed_noise() -> Tensor:
            return torch.stack([torch.randn((3, 32, 32), generator=gen) for gen in generators]).to(self.device)

        image = fixed_noise()
        schedule = (list(range(self.steps - 1, -1, -1)) if method == "ddpm" else
                    torch.linspace(self.steps - 1, 0, ddim_steps).round().long().unique(sorted=True).flip(0).tolist())
        for index, step in enumerate(schedule):
            t = torch.full((len(labels),), step, device=self.device, dtype=torch.long)
            # Deux branches du même prédicteur : condition et classe nulle.
            prediction = model(
                torch.cat((image, image)), torch.cat((t, t)),
                torch.cat((labels, torch.full_like(labels, model.null_class))),
            )
            conditional, unconditional = prediction.chunk(2)
            estimated_noise = unconditional + guidance * (conditional - unconditional)
            ab = self.alpha_bar[step]
            if method == "ddpm":
                mean = (image - self.beta[step] / (1 - ab).sqrt() * estimated_noise) / self.alpha[step].sqrt()
                previous = self.alpha_bar[step - 1] if step > 0 else torch.ones_like(ab)
                posterior_variance = self.beta[step] * (1 - previous) / (1 - ab)
                image = mean + posterior_variance.sqrt() * fixed_noise() if step > 0 else mean
            else:
                clean_estimate = ((image - (1 - ab).sqrt() * estimated_noise) / ab.sqrt()).clamp(-1, 1)
                previous_step = schedule[index + 1] if index + 1 < len(schedule) else -1
                previous = self.alpha_bar[previous_step] if previous_step >= 0 else torch.ones_like(ab)
                image = previous.sqrt() * clean_estimate + (1 - previous).sqrt() * estimated_noise
            if snapshots is not None:
                snapshots[step] = ((image.clamp(-1, 1) + 1) / 2).cpu()
        return (image.clamp(-1, 1) + 1) / 2


def load_diffusion(checkpoint_path: str | Path = CHECKPOINT_PATH, device: str = "cpu") -> tuple[NoisePredictor, Diffusion]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = NoisePredictor(checkpoint["classes"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    # Les anciens poids, sans beta_end, conservent leur planning initial (0.02).
    return model.eval(), Diffusion(checkpoint["steps"], device, beta_end=float(checkpoint.get("beta_end", 0.02)))


@torch.no_grad()
def generate_batch(
    labels: Tensor, seeds: Tensor, *, model: NoisePredictor, process: Diffusion,
    method: str = "ddim", ddim_steps: int = 20, guidance: float = GUIDANCE,
) -> Tensor:
    """Interface eval.py : mêmes (labels, graines) → mêmes images [0,1]."""
    return process.sample(model, labels, seeds, method=method, ddim_steps=ddim_steps, guidance=guidance)


@torch.no_grad()
def generate_from_seeds(
    cases: list[dict], checkpoint_path: str | Path = CHECKPOINT_PATH,
    device: str = "cpu", method: str = "ddim", ddim_steps: int = 20,
) -> Tensor:
    model, process = load_diffusion(checkpoint_path, device)
    outputs = []
    for i in range(0, len(cases), 32):
        part = cases[i:i + 32]
        labels = torch.tensor([case["class_id"] for case in part])
        seeds = torch.tensor([case["seed"] for case in part])
        outputs.append(generate_batch(labels, seeds, model=model, process=process,
                                      method=method, ddim_steps=ddim_steps).cpu())
    return torch.cat(outputs)


def _cases() -> list[dict]:
    with SEEDS_PATH.open(encoding="utf-8") as source:
        return json.load(source)


def train_diffusion() -> None:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = torch.load(DATA_PATH, map_location="cpu", weights_only=True)
    images = dataset["images"].float() / 127.5 - 1
    labels = dataset["labels"].long()
    loader = DataLoader(TensorDataset(images, labels), batch_size=BATCH_SIZE, shuffle=True)
    model = NoisePredictor().to(device)
    process = Diffusion(device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    CHECKPOINT_PATH.parent.mkdir(exist_ok=True, parents=True)
    history = []
    started = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for clean, condition in loader:
            clean, condition = clean.to(device), condition.to(device)
            t = torch.randint(0, STEPS, (len(clean),), device=device)
            noise = torch.randn_like(clean)
            noisy = process.noisy(clean, noise, t)
            dropped = torch.rand(len(condition), device=device) < DROP_CONDITION
            train_labels = torch.where(dropped, model.null_class, condition)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(noisy, t, train_labels), noise)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(clean)
        history.append({"epoch": epoch, "noise_mse": loss_sum / len(images)})
        if epoch == 1 or epoch % 5 == 0:
            print(f"Époque {epoch:03d} | erreur de prédiction du bruit {history[-1]['noise_mse']:.4f}")
        if time.monotonic() - started > MAX_TRAIN_SECONDS:
            print("Durée maximale atteinte ; sauvegarde du modèle courant.")
            break
    elapsed = round(time.monotonic() - started, 2)
    with (OUTPUT_DIR / "diffusion_train_curve.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=("epoch", "noise_mse"))
        writer.writeheader()
        writer.writerows(history)
    torch.save({"model_state_dict": model.state_dict(), "classes": CLASSES,
                "steps": STEPS, "beta_end": float(process.beta[-1].item()),
                "epochs": len(history), "seed": SEED,
                "train_time_sec": elapsed}, CHECKPOINT_PATH)
    print(f"Poids : {CHECKPOINT_PATH} | entraînement : {elapsed} s")


@torch.no_grad()
def make_step_curve(
    checkpoint_path: str | Path = CHECKPOINT_PATH, device: str = "cpu",
    counts: tuple[int, ...] = (5, 10, 20, 40), samples_per_class: int = 2,
) -> None:
    """Courbe DDIM : précision du juge selon le nombre de pas, sur graines fixes."""
    from src.judge import load_judge

    model, process = load_diffusion(checkpoint_path, device)
    judge = load_judge(device=device)
    cases = [case for c in range(CLASSES) for case in
             [x for x in _cases() if x["class_id"] == c][:samples_per_class]]
    labels = torch.tensor([case["class_id"] for case in cases])
    seeds = torch.tensor([case["seed"] for case in cases])
    rows = []
    for steps in counts:
        generated = generate_batch(labels, seeds, model=model, process=process, ddim_steps=steps)
        predictions = judge(generated).argmax(1).cpu()
        rows.append({"ddim_steps": steps, "n": len(labels),
                     "judge_accuracy": float((predictions == labels).float().mean())})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "diffusion_steps_curve.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=("ddim_steps", "n", "judge_accuracy"))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots()
    axis.plot([row["ddim_steps"] for row in rows], [row["judge_accuracy"] for row in rows], "o-")
    axis.set(xlabel="Nombre de pas DDIM", ylabel="Précision du juge", ylim=(0, 1),
             title=f"Même jeu de {len(labels)} graines à chaque essai")
    fig.savefig(OUTPUT_DIR / "diffusion_steps_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def export_five_errors(checkpoint_path: str | Path = CHECKPOINT_PATH, device: str = "cpu") -> None:
    """Choisit cinq contre-exemples ; les explications sont à rédiger après inspection."""
    from src.judge import load_judge

    model, process = load_diffusion(checkpoint_path, device)
    judge = load_judge(device=device)
    cases = [case for c in range(CLASSES) for case in
             [x for x in _cases() if x["class_id"] == c][:8]]
    candidates = []
    for start in range(0, len(cases), 16):
        part = cases[start:start + 16]
        labels = torch.tensor([x["class_id"] for x in part])
        seeds = torch.tensor([x["seed"] for x in part])
        generated = generate_batch(labels, seeds, model=model, process=process)
        probabilities = judge(generated).softmax(1).cpu()
        for index, case in enumerate(part):
            target = case["class_id"]
            candidates.append((int(probabilities[index].argmax()) == target,
                               float(probabilities[index, target]), case, generated[index].cpu()))
    candidates.sort(key=lambda item: (item[0], item[1]))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank, (_, score, case, image) in enumerate(candidates[:5], start=1):
        filename = f"diffusion_error_{rank}_seed_{case['seed']}.png"
        save_image(image, OUTPUT_DIR / filename)
        rows.append({"rank": rank, "case_id": case["id"], "seed": case["seed"],
                     "class_id": case["class_id"], "target_probability": score,
                     "image": filename, "human_comment": "À commenter après inspection visuelle"})
    with (OUTPUT_DIR / "diffusion_five_errors.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def make_denoising_video(checkpoint_path: str | Path = CHECKPOINT_PATH, device: str = "cpu") -> None:
    """Trace les états intermédiaires et assemble le MP4 si ffmpeg est installé."""
    model, process = load_diffusion(checkpoint_path, device)
    cases = [case for c in range(CLASSES) for case in
             [x for x in _cases() if x["class_id"] == c][:1]]
    labels = torch.tensor([case["class_id"] for case in cases])
    seeds = torch.tensor([case["seed"] for case in cases])
    snapshots: dict[int, Tensor] = {}
    process.sample(model, labels, seeds, method="ddim", ddim_steps=20, snapshots=snapshots)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for index, (step, frames) in enumerate(snapshots.items()):
        # Les images intermédiaires sont classées du bruit initial au rendu final.
        save_image(frames, OUTPUT_DIR / f"diffusion_frame_{index:03d}.png", nrow=4)
    if not shutil.which("ffmpeg"):
        print("Images de débruitage disponibles ; installer ffmpeg pour le clip MP4.")
        return
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", "diffusion_frame_%03d.png",
        "-vf", "format=yuv420p", "-c:v", "libx264", "diffusion_denoising.mp4",
    ], cwd=OUTPUT_DIR, check=True)


if __name__ == "__main__":
    train_diffusion()
    print("Après entraînement : make_step_curve(), export_five_errors(), make_denoising_video().")
