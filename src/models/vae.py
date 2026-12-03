import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import save_image

DATA_DIR = Path("data/processed")
SEEDS_PATH = Path("configs/seeds.json")
CHECKPOINT_PATH = Path("checkpoints/vae.pt")
OUTPUT_DIR = Path("outputs")

SEED = 42
BATCH_SIZE = 64
EPOCHS = 70
LR = 1e-3
BETA_MAX = 0.15       # Équilibre netteté des attributs / régularisation N(0, I)
KL_WARMUP_EPOCHS = 15 # Montée progressive de beta pour éviter le posterior collapse


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ConditionalVAE(nn.Module):
    """
    Niveau 0 : VAE conditionnel (32x32 RGB <-> latent spatial 4x8x8) conditionné par classe.
    L'encodeur et le décodeur seront réutilisés figés au Niveau 3 (Diffusion Latente).
    """

    def __init__(self, num_classes: int = 8, latent_channels: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.latent_channels = latent_channels

        # Embeddings de condition injectés dans l'encodeur et à deux échelles du décodeur
        self.enc_class_emb = nn.Embedding(num_classes, 16)
        self.dec_class_emb_8 = nn.Embedding(num_classes, 32)
        self.dec_class_emb_16 = nn.Embedding(num_classes, 16)

        # Encodeur : [B, 3 + 16, 32, 32] -> [B, 2 * latent_channels, 8, 8]
        self.encoder = nn.Sequential(
            nn.Conv2d(3 + 16, 64, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),     # 8x8
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            ResBlock(128),
            nn.Conv2d(128, latent_channels * 2, kernel_size=3, padding=1),
        )

        # Décodeur bloc 1 : [B, latent_channels + 32, 8, 8] -> [B, 64, 16, 16]
        self.dec_stage1 = nn.Sequential(
            nn.Conv2d(latent_channels + 32, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            ResBlock(128),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 16x16
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )

        # Décodeur bloc 2 : [B, 64 + 16, 16, 16] -> [B, 3, 32, 32]
        self.dec_stage2 = nn.Sequential(
            nn.Conv2d(64 + 16, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            ResBlock(64),
            nn.Upsample(scale_factor=2, mode="nearest"),  # 32x32
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape
        y_map = self.enc_class_emb(y).view(b, 16, 1, 1).expand(b, 16, h, w)
        stats = self.encoder(torch.cat([x, y_map], dim=1))
        mu, logvar = torch.chunk(stats, 2, dim=1)
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    @torch.no_grad()
    def encode_to_latent(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Retourne la moyenne latente déterministe [B, 4, 8, 8] (utilisé au Niveau 3 LDM)."""
        mu, _ = self.encode(x, y)
        return mu

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b = z.size(0)
        y_map_8 = self.dec_class_emb_8(y).view(b, 32, 1, 1).expand(b, 32, 8, 8)
        h16 = self.dec_stage1(torch.cat([z, y_map_8], dim=1))

        y_map_16 = self.dec_class_emb_16(y).view(b, 16, 1, 1).expand(b, 16, 16, 16)
        x_hat = self.dec_stage2(torch.cat([h16, y_map_16], dim=1))
        return x_hat

    @torch.no_grad()
    def decode_from_latent(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Décode un tenseur latent [B, 4, 8, 8] en image [B, 3, 32, 32] (utilisé au Niveau 3)."""
        return self.decode(z, y)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, y)
        return x_hat, mu, logvar


def compute_vae_elbo_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    COMPOSANT ÉCRIT SANS FRAMEWORK (règle du projet) :
    Calcul manuel de la perte ELBO négative du VAE :
      - Perte de reconstruction quadratique (sommée sur C, H, W et moyennée sur le batch B)
      - Divergence KL analytique entre q(z|x,y) = N(mu, exp(logvar)) et p(z) = N(0, I)
    """
    batch_size = x.shape[0]

    # 1. Erreur quadratique pixel à pixel : sum_{c,h,w} (x - x_hat)^2 / B
    diff = x - x_hat
    sq_error = diff * diff
    recon_loss = sq_error.reshape(batch_size, -1).sum(dim=1).mean()

    # 2. KL analytique : -0.5 * sum_{c,h,w} (1 + log(sigma^2) - mu^2 - sigma^2) / B
    var = torch.exp(logvar)
    kl_elementwise = -0.5 * (1.0 + logvar - (mu * mu) - var)
    kl_loss = kl_elementwise.reshape(batch_size, -1).sum(dim=1).mean()

    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss


def load_vae(checkpoint_path: str | Path = CHECKPOINT_PATH, device: str = "cpu") -> ConditionalVAE:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = ConditionalVAE(
        num_classes=ckpt.get("num_classes", 8),
        latent_channels=ckpt.get("latent_channels", 4),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def generate_from_seeds(
    seeds_list: list[dict],
    checkpoint_path: str | Path = CHECKPOINT_PATH,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Interface standardisée appelée par eval.py.
    Génère exactement 1 image [3, 32, 32] dans [0, 1] par entrée de seeds_list,
    avec un tirage gaussien déterministe piloté par item['seed'].
    """
    dev = torch.device(device)
    model = load_vae(checkpoint_path, device=device)

    n = len(seeds_list)
    z_all = torch.empty((n, model.latent_channels, 8, 8), dtype=torch.float32)
    y_all = torch.empty((n,), dtype=torch.long)

    for i, item in enumerate(seeds_list):
        gen = torch.Generator(device="cpu").manual_seed(int(item["seed"]))
        z_all[i] = torch.randn((model.latent_channels, 8, 8), generator=gen)
        y_all[i] = int(item["class_id"])

    outputs = []
    batch_size = 128
    for start in range(0, n, batch_size):
        z_batch = z_all[start : start + batch_size].to(dev)
        y_batch = y_all[start : start + batch_size].to(dev)
        imgs = model.decode(z_batch, y_batch).clamp(0.0, 1.0)
        outputs.append(imgs.cpu())

    return torch.cat(outputs, dim=0)


def load_split(split_name: str) -> TensorDataset:
    data = torch.load(DATA_DIR / f"{split_name}.pt", weights_only=True)
    images = data["images"].float() / 255.0
    labels = data["labels"].long()
    return TensorDataset(images, labels)


def train_vae():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement du Niveau 0 (cVAE) sur : {device}")

    train_loader = DataLoader(load_split("train"), batch_size=BATCH_SIZE, shuffle=True)
    val_ds = load_split("val")
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = ConditionalVAE(num_classes=8, latent_channels=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float("inf")
    best_state = None
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        beta = BETA_MAX * min(1.0, epoch / KL_WARMUP_EPOCHS)
        model.train()
        tr_loss = tr_rec = tr_kl = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])

            optimizer.zero_grad()
            x_hat, mu, logvar = model(x, y)
            loss, rec_l, kl_l = compute_vae_elbo_loss(x, x_hat, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            tr_loss += loss.item() * bs
            tr_rec += rec_l.item() * bs
            tr_kl += kl_l.item() * bs

        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                x_hat, mu, logvar = model(x, y)
                l, _, _ = compute_vae_elbo_loss(x, x_hat, mu, logvar, beta=BETA_MAX)
                val_loss += l.item() * x.size(0)
        val_loss /= len(val_ds)

        if epoch >= KL_WARMUP_EPOCHS and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            n_tr = len(train_loader.dataset)
            print(
                f"Époque {epoch:02d}/{EPOCHS:02d} (beta={beta:.3f}) | "
                f"Train ELBO: {tr_loss/n_tr:.2f} (Rec: {tr_rec/n_tr:.2f}, KL: {tr_kl/n_tr:.2f}) | "
                f"Val ELBO: {val_loss:.2f}"
            )

    train_time_sec = round(time.time() - start_time, 2)
    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "num_classes": 8,
            "latent_channels": 4,
            "latent_size": 8,
            "image_size": 32,
            "beta_max": BETA_MAX,
            "epochs": EPOCHS,
            "seed": SEED,
            "train_time_sec": train_time_sec,
            "best_val_elbo": round(best_val_loss, 4),
        },
        CHECKPOINT_PATH,
    )
    print(f"\nNiveau 0 (cVAE) entraîné en {train_time_sec} s et sauvegardé dans {CHECKPOINT_PATH}")

    # Génération des grilles visuelles de contrôle (pour analyse d'erreurs + vidéo)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SEEDS_PATH, "r", encoding="utf-8") as f:
        all_seeds = json.load(f)

    # 1. Grille de 32 images générées (4 graines fixes par classe sur les 8 classes)
    preview_seeds = []
    for c in range(8):
        c_seeds = [s for s in all_seeds if s["class_id"] == c][:4]
        preview_seeds.extend(c_seeds)

    gen_preview = generate_from_seeds(preview_seeds, checkpoint_path=CHECKPOINT_PATH, device=str(device))
    save_image(gen_preview, OUTPUT_DIR / "vae_sample_grid.png", nrow=4)

    # 2. Grille de reconstruction (ligne 1 : 8 vraies images val, ligne 2 : 8 reconstructions)
    model.load_state_dict(best_state)
    model.eval()
    val_imgs, val_lbls = val_ds.tensors[0][:8].to(device), val_ds.tensors[1][:8].to(device)
    with torch.no_grad():
        val_recons, _, _ = model(val_imgs, val_lbls)
    recon_grid = torch.cat([val_imgs.cpu(), val_recons.cpu().clamp(0.0, 1.0)], dim=0)
    save_image(recon_grid, OUTPUT_DIR / "vae_recon_grid.png", nrow=8)

    print(f"- Grille générée (4/classe) : {OUTPUT_DIR / 'vae_sample_grid.png'}")
    print(f"- Grille reconstruction : {OUTPUT_DIR / 'vae_recon_grid.png'}")


if __name__ == "__main__":
    train_vae()