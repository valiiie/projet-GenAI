import json
import math
import random
import sys
import time
from pathlib import Path

# Permet d'importer src.models.vae que le script soit lancé directement ou via eval.py
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import save_image

from src.models.vae import load_vae

DATA_DIR = Path("data/processed")
SEEDS_PATH = Path("configs/seeds.json")
VAE_CHECKPOINT_PATH = Path("checkpoints/vae.pt")
CHECKPOINT_PATH = Path("checkpoints/ldm.pt")
OUTPUT_DIR = Path("outputs")

SEED = 42
BATCH_SIZE = 64
EPOCHS = 120
LR = 1e-3
TIMESTEPS = 500
DDIM_STEPS = 50
GUIDANCE_SCALE = 3.0
CFG_DROPOUT_PROB = 0.1


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class LatentResBlock(nn.Module):
    """Bloc résiduel sur grille latente (8x8 ou 4x4) modulé par le temps et la classe."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond_proj(F.silu(cond)).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class LatentUNet(nn.Module):
    """
    Débruiteur U-Net léger opérant dans l'espace latent 4x8x8 du VAE du Niveau 0.
    Supporte le conditionnement par classe et le token nul (num_classes) pour la CFG.
    """

    def __init__(self, latent_channels: int = 4, num_classes: int = 8, base_ch: int = 64):
        super().__init__()
        self.latent_channels = latent_channels
        self.num_classes = num_classes
        cond_dim = base_ch * 2

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_ch),
            nn.Linear(base_ch, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        # Index num_classes réservé au conditionnement vide (Classifier-Free Guidance)
        self.class_emb = nn.Embedding(num_classes + 1, cond_dim)

        # Descente : 8x8 -> 4x4
        self.in_conv = nn.Conv2d(latent_channels, base_ch, kernel_size=3, padding=1)
        self.down1 = LatentResBlock(base_ch, base_ch, cond_dim)
        self.downsample = nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1)
        self.down2 = LatentResBlock(base_ch * 2, base_ch * 2, cond_dim)

        # Goulot : 4x4
        self.mid = LatentResBlock(base_ch * 2, base_ch * 2, cond_dim)

        # Remontée : 4x4 -> 8x8
        self.up1 = LatentResBlock(base_ch * 3, base_ch, cond_dim)
        self.out_norm = nn.GroupNorm(8, base_ch)
        self.out_conv = nn.Conv2d(base_ch, latent_channels, kernel_size=3, padding=1)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(t) + self.class_emb(y)

        h0 = self.in_conv(z_t)
        h1 = self.down1(h0, cond)                            # [B, 64, 8, 8]
        h2 = self.down2(self.downsample(h1), cond)           # [B, 128, 4, 4]
        h_mid = self.mid(h2, cond)                           # [B, 128, 4, 4]

        h_up = F.interpolate(h_mid, scale_factor=2, mode="nearest")  # [B, 128, 8, 8]
        h_out = self.up1(torch.cat([h_up, h1], dim=1), cond)         # [B, 64, 8, 8]
        return self.out_conv(F.silu(self.out_norm(h_out)))


def make_noise_schedule(timesteps: int = TIMESTEPS, device: torch.device = torch.device("cpu")):
    betas = torch.linspace(1e-4, 0.02, timesteps, dtype=torch.float32, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


@torch.no_grad()
def ddim_sample_latents(
    unet: LatentUNet,
    z_init: torch.Tensor,
    y: torch.Tensor,
    alphas_cumprod: torch.Tensor,
    ddim_steps: int = DDIM_STEPS,
    guidance_scale: float = GUIDANCE_SCALE,
) -> torch.Tensor:
    """Boucle d'échantillonnage DDIM déterministe (eta=0) avec Classifier-Free Guidance."""
    device = z_init.device
    batch_size = z_init.size(0)
    total_steps = alphas_cumprod.size(0)

    step_indices = torch.linspace(0, total_steps - 1, ddim_steps, dtype=torch.long, device=device).flip(0)
    y_uncond = torch.full_like(y, fill_value=unet.num_classes)

    z = z_init
    for i in range(ddim_steps):
        t_cur = step_indices[i]
        t_batch = torch.full((batch_size,), t_cur.item(), dtype=torch.long, device=device)

        alpha_bar_t = alphas_cumprod[t_cur]
        if i < ddim_steps - 1:
            t_prev = step_indices[i + 1]
            alpha_bar_prev = alphas_cumprod[t_prev]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=device)

        # Prédiction conditionnelle et inconditionnelle (CFG)
        eps_cond = unet(z, t_batch, y)
        if guidance_scale != 1.0:
            eps_uncond = unet(z, t_batch, y_uncond)
            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
        else:
            eps = eps_cond

        # Équation DDIM (eta = 0)
        pred_z0 = (z - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
        z = torch.sqrt(alpha_bar_prev) * pred_z0 + torch.sqrt(1.0 - alpha_bar_prev) * eps

    return z


def load_ldm(checkpoint_path: str | Path = CHECKPOINT_PATH, device: str = "cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    vae_path = ckpt.get("vae_checkpoint_path", str(VAE_CHECKPOINT_PATH))
    vae = load_vae(vae_path, device=device)
    vae.eval()

    unet = LatentUNet(
        latent_channels=ckpt.get("latent_channels", 4),
        num_classes=ckpt.get("num_classes", 8),
        base_ch=ckpt.get("base_ch", 64),
    ).to(device)
    unet.load_state_dict(ckpt["unet_state_dict"])
    unet.eval()
    return vae, unet, ckpt


@torch.no_grad()
def generate_from_seeds(
    seeds_list: list[dict],
    checkpoint_path: str | Path = CHECKPOINT_PATH,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Interface standardisée appelée par eval.py.
    Génère exactement 1 image [3, 32, 32] dans [0, 1] par entrée de seeds_list.
    """
    dev = torch.device(device)
    vae, unet, ckpt = load_ldm(checkpoint_path, device=device)

    scale_factor = float(ckpt["latent_scale_factor"])
    timesteps = int(ckpt.get("timesteps", TIMESTEPS))
    ddim_steps = int(ckpt.get("ddim_steps", DDIM_STEPS))
    guidance_scale = float(ckpt.get("guidance_scale", GUIDANCE_SCALE))
    _, _, alphas_cumprod = make_noise_schedule(timesteps=timesteps, device=dev)

    n = len(seeds_list)
    z_init_all = torch.empty((n, unet.latent_channels, 8, 8), dtype=torch.float32)
    y_all = torch.empty((n,), dtype=torch.long)

    for i, item in enumerate(seeds_list):
        gen = torch.Generator(device="cpu").manual_seed(int(item["seed"]))
        z_init_all[i] = torch.randn((unet.latent_channels, 8, 8), generator=gen)
        y_all[i] = int(item["class_id"])

    outputs = []
    batch_size = 128
    for start in range(0, n, batch_size):
        z_batch = z_init_all[start : start + batch_size].to(dev)
        y_batch = y_all[start : start + batch_size].to(dev)

        z_sampled_scaled = ddim_sample_latents(
            unet=unet,
            z_init=z_batch,
            y=y_batch,
            alphas_cumprod=alphas_cumprod,
            ddim_steps=ddim_steps,
            guidance_scale=guidance_scale,
        )
        # Dénormalisation latente puis décodage pixel via le VAE figé du Niveau 0
        z_latent = z_sampled_scaled / scale_factor
        imgs = vae.decode_from_latent(z_latent, y_batch).clamp(0.0, 1.0)
        outputs.append(imgs.cpu())

    return torch.cat(outputs, dim=0)


@torch.no_grad()
def encode_dataset_to_latents(vae, split_name: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.load(DATA_DIR / f"{split_name}.pt", weights_only=True)
    images = data["images"].float() / 255.0
    labels = data["labels"].long()

    latents = []
    for start in range(0, len(images), 128):
        x_b = images[start : start + 128].to(device)
        y_b = labels[start : start + 128].to(device)
        z_b = vae.encode_to_latent(x_b, y_b)
        latents.append(z_b.cpu())
    return torch.cat(latents, dim=0), labels


def train_ldm():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement du Niveau 3 (Diffusion Latente sur VAE Niv. 0) sur : {device}")

    if not VAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Le checkpoint {VAE_CHECKPOINT_PATH} est introuvable. Entraînez d'abord le Niveau 0 (vae.py)."
        )

    start_time = time.time()

    # 1. Chargement du VAE figé du Niveau 0 et extraction des représentations latentes 4x8x8
    vae = load_vae(VAE_CHECKPOINT_PATH, device=str(device))
    for param in vae.parameters():
        param.requires_grad = False
    vae.eval()

    z_train, y_train = encode_dataset_to_latents(vae, "train", device)
    z_val, y_val = encode_dataset_to_latents(vae, "val", device)

    # Normalisation latente (indispensable pour aligner les latents du VAE avec le bruit N(0, I))
    latent_std = float(z_train.std().item())
    scale_factor = 1.0 / max(latent_std, 1e-6)
    print(f"Espace latent extrait : {z_train.shape} | std={latent_std:.4f} -> scale_factor={scale_factor:.4f}")

    train_loader = DataLoader(TensorDataset(z_train * scale_factor, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(z_val * scale_factor, y_val), batch_size=BATCH_SIZE, shuffle=False)

    # 2. Entraînement du débruiteur U-Net dans l'espace latent
    unet = LatentUNet(latent_channels=4, num_classes=8, base_ch=64).to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    _, _, alphas_cumprod = make_noise_schedule(timesteps=TIMESTEPS, device=device)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        unet.train()
        tr_loss = 0.0
        for z0, y in train_loader:
            z0, y = z0.to(device), y.to(device)
            if torch.rand(1).item() < 0.5:
                z0 = torch.flip(z0, dims=[3])

            # Dropout de condition pour Classifier-Free Guidance (10% -> classe nulle = 8)
            drop_mask = torch.rand(y.size(0), device=device) < CFG_DROPOUT_PROB
            y_cond = torch.where(drop_mask, torch.full_like(y, 8), y)

            t = torch.randint(0, TIMESTEPS, (z0.size(0),), device=device)
            noise = torch.randn_like(z0)
            alpha_bar = alphas_cumprod[t].view(-1, 1, 1, 1)
            z_t = torch.sqrt(alpha_bar) * z0 + torch.sqrt(1.0 - alpha_bar) * noise

            optimizer.zero_grad()
            noise_pred = unet(z_t, t, y_cond)
            loss = F.mse_loss(noise_pred, noise)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * z0.size(0)

        scheduler.step()

        # Validation déterministe
        unet.eval()
        val_loss = 0.0
        val_gen = torch.Generator(device="cpu").manual_seed(SEED)
        with torch.no_grad():
            for z0, y in val_loader:
                z0, y = z0.to(device), y.to(device)
                t = torch.randint(0, TIMESTEPS, (z0.size(0),), generator=val_gen).to(device)
                noise = torch.randn(z0.shape, generator=val_gen).to(device)
                alpha_bar = alphas_cumprod[t].view(-1, 1, 1, 1)
                z_t = torch.sqrt(alpha_bar) * z0 + torch.sqrt(1.0 - alpha_bar) * noise
                noise_pred = unet(z_t, t, y)
                val_loss += F.mse_loss(noise_pred, noise).item() * z0.size(0)

        val_loss /= len(z_val)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in unet.state_dict().items()}

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Époque {epoch:03d}/{EPOCHS:03d} | "
                f"Train MSE: {tr_loss / len(z_train):.4f} | Val MSE: {val_loss:.4f}"
            )

    train_time_sec = round(time.time() - start_time, 2)

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "unet_state_dict": best_state,
            "vae_checkpoint_path": str(VAE_CHECKPOINT_PATH),
            "latent_scale_factor": scale_factor,
            "num_classes": 8,
            "latent_channels": 4,
            "base_ch": 64,
            "timesteps": TIMESTEPS,
            "ddim_steps": DDIM_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "epochs": EPOCHS,
            "seed": SEED,
            "train_time_sec": train_time_sec,
            "best_val_mse": round(best_val_loss, 5),
        },
        CHECKPOINT_PATH,
    )
    print(f"\nNiveau 3 (LDM) entraîné en {train_time_sec} s et sauvegardé dans {CHECKPOINT_PATH}")

    # 3. Génération d'une grille de contrôle (mêmes 32 graines fixes que le Niveau 0)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SEEDS_PATH, "r", encoding="utf-8") as f:
        all_seeds = json.load(f)

    preview_seeds = []
    for c in range(8):
        preview_seeds.extend([s for s in all_seeds if s["class_id"] == c][:4])

    t0_inf = time.time()
    gen_preview = generate_from_seeds(preview_seeds, checkpoint_path=CHECKPOINT_PATH, device=str(device))
    inf_32_sec = time.time() - t0_inf
    save_image(gen_preview, OUTPUT_DIR / "ldm_sample_grid.png", nrow=4)

    print(f"- Temps d'inférence (32 images, {DDIM_STEPS} pas DDIM) : {inf_32_sec:.2f} s")
    print(f"- Grille générée (mêmes graines que le VAE) : {OUTPUT_DIR / 'ldm_sample_grid.png'}")


if __name__ == "__main__":
    train_ldm()