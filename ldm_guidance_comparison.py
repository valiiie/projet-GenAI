"""Compare quatre intensités de guidage du LDM sur les mêmes huit graines.

Exécution depuis la racine du dépôt : python ldm_guidance_comparison.py
Lignes de l'image produite, de haut en bas : 1.0, 2.0, 3.0, 4.0.
Ne modifie aucun checkpoint.
"""

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.utils import make_grid, save_image

from src.models.ldm import ddim_sample_latents, load_ldm, make_noise_schedule


CHECKPOINT = Path("checkpoints/ldm_sharp.pt")
OUTPUT = Path("outputs/ldm_sharp/comparaison_guidage.png")
GUIDANCE_VALUES = (1.0, 2.0, 3.0, 4.0)


@torch.no_grad()
def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae, unet, ckpt = load_ldm(CHECKPOINT, device=device)
    with Path("configs/seeds.json").open(encoding="utf-8") as source:
        cases = json.load(source)
    selected = [next(case for case in cases if case["class_id"] == label)
                for label in range(8)]

    initial_noise = torch.stack([
        torch.randn((unet.latent_channels, 8, 8),
                    generator=torch.Generator(device="cpu").manual_seed(int(case["seed"])))
        for case in selected
    ]).to(device)
    labels = torch.tensor([case["class_id"] for case in selected], device=device)
    _, _, alphas_cumprod = make_noise_schedule(
        timesteps=int(ckpt["timesteps"]), device=torch.device(device))

    rows = []
    for guidance in GUIDANCE_VALUES:
        latent = ddim_sample_latents(
            unet, initial_noise.clone(), labels, alphas_cumprod,
            ddim_steps=int(ckpt["ddim_steps"]), guidance_scale=guidance)
        images = vae.decode_from_latent(
            latent / float(ckpt["latent_scale_factor"]), labels).clamp(0, 1)
        rows.append(images.cpu())
        print(f"Guidage {guidance:.1f} : 8 images générées", flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save_image(make_grid(torch.cat(rows), nrow=8, padding=2), OUTPUT)
    with Image.open(OUTPUT) as image:
        enlarged = image.resize((image.width * 4, image.height * 4),
                                Image.Resampling.NEAREST)
        enlarged.save(OUTPUT.with_name("comparaison_guidage_agrandie.png"))
    print("Image : outputs/ldm_sharp/comparaison_guidage_agrandie.png")
    print("Lignes : guidage 1.0 / 2.0 / 3.0 (actuel) / 4.0")


if __name__ == "__main__":
    main()
