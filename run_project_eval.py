"""Évalue les quatre niveaux et les variantes VAE/LDM sur le protocole figé.

Lancer depuis la racine du dépôt : python run_project_eval.py
Ajoute une ligne par essai à results.csv ; ne modifie aucun checkpoint.
"""

import time
from pathlib import Path

import torch

from eval import evaluate_run, load_project_generator, load_project_inputs


def sharp_vae_generator(device: str):
    from src.models.vae import load_vae

    model = load_vae("checkpoints/vae_sharp.pt", device=device)

    @torch.no_grad()
    def generate(labels: torch.Tensor, seeds: torch.Tensor) -> torch.Tensor:
        z = torch.stack([
            torch.randn((model.latent_channels, 8, 8),
                        generator=torch.Generator(device="cpu").manual_seed(int(seed)))
            for seed in seeds.cpu().tolist()
        ]).to(device)
        return model.decode(z, labels.to(device))

    return generate


def ldm_generator(checkpoint: str, device: str):
    from src.models.ldm import ddim_sample_latents, load_ldm, make_noise_schedule

    vae, unet, info = load_ldm(checkpoint, device=device)
    _, _, alphas = make_noise_schedule(timesteps=int(info["timesteps"]),
                                      device=torch.device(device))
    scale = float(info["latent_scale_factor"])

    @torch.no_grad()
    def generate(labels: torch.Tensor, seeds: torch.Tensor) -> torch.Tensor:
        z = torch.stack([
            torch.randn((unet.latent_channels, 8, 8),
                        generator=torch.Generator(device="cpu").manual_seed(int(seed)))
            for seed in seeds.cpu().tolist()
        ]).to(device)
        y = labels.to(device)
        latents = ddim_sample_latents(
            unet, z, y, alphas, ddim_steps=int(info["ddim_steps"]),
            guidance_scale=float(info["guidance_scale"]))
        return vae.decode_from_latent(latents / scale, y).clamp(0, 1)

    return generate


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    required = ("checkpoints/vae.pt", "checkpoints/gan.pt",
                "checkpoints/diffusion.pt", "checkpoints/ldm.pt",
                "checkpoints/vae_sharp.pt", "checkpoints/ldm_sharp.pt",
                "checkpoints/judge.pt", "data/processed/test.pt")
    missing = [item for item in required if not Path(item).exists()]
    if missing:
        raise FileNotFoundError("Fichiers manquants : " + ", ".join(missing))

    inputs = load_project_inputs(device=device)
    labels, seeds = inputs["labels"], inputs["seeds"]
    assert len(labels) == len(seeds) == 1000
    print(f"Appareil : {device} | vraies : {len(inputs['real_images'])} | "
          f"cas fixés : {len(labels)}", flush=True)

    variants = [
        ("cVAE", lambda: load_project_generator("cVAE", device)),
        ("cGAN", lambda: load_project_generator("cGAN", device)),
        ("DDPM", lambda: load_project_generator("DDPM", device)),
        ("DDIM", lambda: load_project_generator("DDIM", device)),
        ("LDM", lambda: ldm_generator("checkpoints/ldm.pt", device)),
        ("cVAE_sharp", lambda: sharp_vae_generator(device)),
        ("LDM_sharp", lambda: ldm_generator("checkpoints/ldm_sharp.pt", device)),
    ]
    baseline = None
    baseline_scores = None
    for name, setup in variants:
        print(f"\nÉvaluation : {name}", flush=True)
        started = time.monotonic()
        result = evaluate_run(
            model_name=name, generate_batch=setup(), judge=inputs["judge"],
            real_images=inputs["real_images"], labels=labels, seeds=seeds,
            device=device, batch_size=16, subset_size=50,
            baseline=baseline, baseline_case_scores=baseline_scores,
            output_csv="results.csv")
        row = result["row"]
        print(f"FID {row['fid']:.2f} | KID {row['kid_mean']:.4f} | "
              f"juge {row['judge_accuracy']:.1%} | diversité {row['diversity_macro']:.3f} | "
              f"{time.monotonic() - started:.1f} s", flush=True)
        if name == "cVAE":
            baseline = row
            baseline_scores = result["case_scores"]
    print("\nTerminé : results.csv (7 essais avec les mêmes graines)")


if __name__ == "__main__":
    main()
