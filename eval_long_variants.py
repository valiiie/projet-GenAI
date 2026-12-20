"""Compare les variantes entraînées longtemps avec les mêmes 1000 graines.

Depuis la racine du dépôt : python eval_long_variants.py
Ajoute cinq essais à results.csv ; conserve tous les anciens résultats.
"""

import csv
from pathlib import Path

import torch

from eval import evaluate_run, load_project_generator, load_project_inputs
from src.models.diffusion import generate_batch as diffuse, load_diffusion
from src.models.gan import generate_batch as gan_batch, load_gan
from src.models.vae import load_vae


def vae_generator(checkpoint, device):
    model = load_vae(checkpoint, device=device)

    @torch.no_grad()
    def generate(labels, seeds):
        z = torch.stack([
            torch.randn((model.latent_channels, 8, 8),
                        generator=torch.Generator(device="cpu").manual_seed(int(seed)))
            for seed in seeds.cpu().tolist()
        ]).to(device)
        return model.decode(z, labels.to(device))

    return generate


def gan_generator(checkpoint, device):
    model = load_gan(checkpoint, device=device)
    return lambda labels, seeds: gan_batch(labels, seeds, model=model)


def diffusion_generator(checkpoint, method, device):
    model, process = load_diffusion(checkpoint, device=device)
    return lambda labels, seeds: diffuse(labels, seeds, model=model, process=process,
                                         method=method, ddim_steps=20)


def baseline_scores(inputs, device):
    generate = load_project_generator("cVAE", device)
    labels, seeds, judge = inputs["labels"], inputs["seeds"], inputs["judge"]
    scores = []
    with torch.no_grad():
        for i in range(0, len(labels), 16):
            y, s = labels[i:i + 16].to(device), seeds[i:i + 16].to(device)
            probs = judge(generate(y, s)).softmax(dim=1)
            scores.append(probs.gather(1, y[:, None]).flatten().cpu())
    return torch.cat(scores)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoints = {
        "cVAE_200": "checkpoints/vae_200.pt",
        "cVAE_sharp_100": "checkpoints/vae_sharp_100.pt",
        "cGAN_300": "checkpoints/gan_300.pt",
        "DDPM_v4": "checkpoints/diffusion_v4.pt",
        "DDIM_v4": "checkpoints/diffusion_v4.pt",
    }
    missing = [p for p in checkpoints.values() if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Poids manquants : " + ", ".join(sorted(set(missing))))
    path = Path("results.csv")
    with path.open(newline="", encoding="utf-8") as source:
        baseline = next((row for row in csv.DictReader(source) if row["model"] == "cVAE"), None)
    if baseline is None:
        raise ValueError("Il faut une ligne cVAE dans results.csv")
    inputs = load_project_inputs(device=device)
    cases = baseline_scores(inputs, device)
    for name, checkpoint in checkpoints.items():
        print("Évaluation :", name, flush=True)
        if name.startswith("cVAE"):
            generator = vae_generator(checkpoint, device)
        elif name.startswith("cGAN"):
            generator = gan_generator(checkpoint, device)
        else:
            generator = diffusion_generator(checkpoint, name.split("_")[0].lower(), device)
        result = evaluate_run(
            model_name=name, generate_batch=generator, judge=inputs["judge"],
            real_images=inputs["real_images"], labels=inputs["labels"],
            seeds=inputs["seeds"], device=device, batch_size=16, subset_size=50,
            baseline=baseline, baseline_case_scores=cases, output_csv=path)
        row = result["row"]
        print(f"{name} | FID {row['fid']:.2f} | KID {row['kid_mean']:.4f} | "
              f"juge {row['judge_accuracy']:.1%} | diversité {row['diversity_macro']:.3f} | "
              f"améliorés {row['cases_improved']} / dégradés {row['cases_degraded']}", flush=True)


if __name__ == "__main__":
    main()
