"""Essai réversible pour améliorer la netteté du VAE du projet GenAI.

À exécuter depuis la racine du dépôt : python vae_sharp_experiment.py
Conserve checkpoints/vae.pt et checkpoints/ldm.pt intacts.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

from src.models.vae import load_split, load_vae


EPOCHS = 30
BATCH_SIZE = 32
LR = 2e-4
KL_WEIGHT = 0.002
EDGE_WEIGHT = 0.35
CHECKPOINT = Path("checkpoints/vae_sharp.pt")
OUTPUT = Path("outputs/diagnostic_vae_sharp.png")


def edge_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    horizontal = F.l1_loss(pred[:, :, :, 1:] - pred[:, :, :, :-1],
                           target[:, :, :, 1:] - target[:, :, :, :-1])
    vertical = F.l1_loss(pred[:, :, 1:, :] - pred[:, :, :-1, :],
                         target[:, :, 1:, :] - target[:, :, :-1, :])
    return (horizontal + vertical) / 2


def loss_fn(x: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor,
            logvar: torch.Tensor) -> torch.Tensor:
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
    return (0.6 * F.l1_loss(recon, x) + 0.4 * F.mse_loss(recon, x)
            + EDGE_WEIGHT * edge_distance(recon, x) + KL_WEIGHT * kl)


@torch.no_grad()
def validation_loss(model: torch.nn.Module, loader: DataLoader,
                    device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        mu, logvar = model.encode(x, y)
        recon = model.decode_from_latent(mu, y)
        total += float(loss_fn(x, recon, mu, logvar)) * len(x)
        count += len(x)
    return total / count


@torch.no_grad()
def write_comparison(original: torch.nn.Module, improved: torch.nn.Module,
                     device: torch.device) -> None:
    data = torch.load("data/processed/test.pt", map_location="cpu", weights_only=True)
    indexes = [int((data["labels"] == c).nonzero(as_tuple=True)[0][0]) for c in range(8)]
    real = data["images"][indexes].float().to(device) / 255.0
    labels = data["labels"][indexes].to(device)
    original.eval()
    improved.eval()
    old = original.decode_from_latent(original.encode_to_latent(real, labels), labels)
    new = improved.decode_from_latent(improved.encode_to_latent(real, labels), labels)
    grid = make_grid(torch.cat([real.cpu(), old.cpu(), new.cpu()]), nrow=8, padding=2)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, OUTPUT)
    with Image.open(OUTPUT) as image:
        image.resize((image.width * 4, image.height * 4),
                     Image.Resampling.NEAREST).save(OUTPUT.with_name("diagnostic_vae_sharp_agrandi.png"))


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Appareil :", device, flush=True)

    original = load_vae(device=str(device))
    model = load_vae(device=str(device))
    train = DataLoader(load_split("train"), batch_size=BATCH_SIZE, shuffle=True)
    val = DataLoader(load_split("val"), batch_size=BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_loss = float("inf")
    best_state = None
    started = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train:
            x, y = x.to(device), y.to(device)
            if torch.rand(()) < 0.5:
                x = x.flip(-1)
            optimizer.zero_grad(set_to_none=True)
            recon, mu, logvar = model(x, y)
            loss = loss_fn(x, recon, mu, logvar)
            loss.backward()
            optimizer.step()

        val_loss = validation_loss(model, val, device)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy({name: tensor.cpu() for name, tensor in model.state_dict().items()})
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(f"Époque {epoch:02d}/{EPOCHS} | validation : {val_loss:.5f} | "
                  f"meilleure : {best_loss:.5f}", flush=True)

    model.load_state_dict(best_state)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "num_classes": 8,
                "latent_channels": 4, "experiment": "l1_mse_edges_weak_kl",
                "epochs": EPOCHS, "best_validation_loss": best_loss}, CHECKPOINT)
    write_comparison(original, model, device)
    print(f"Terminé en {(time.monotonic() - started) / 60:.1f} min", flush=True)
    print(f"Poids expérimentaux : {CHECKPOINT}", flush=True)
    print("Image : outputs/diagnostic_vae_sharp_agrandi.png", flush=True)
    print("LDM actuel inchangé ; évaluer les reconstructions avant de réentraîner le LDM.")


if __name__ == "__main__":
    main()
