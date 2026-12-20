"""Évalue les LDM à 400 époques sur le protocole de 1000 graines.

Lancer depuis la racine du dépôt : python eval_ldm_variants.py
Nécessite run_project_eval.py, eval_diffusion_v3.py et results.csv.
"""

import csv
from pathlib import Path

import torch

from eval import evaluate_run, load_project_inputs
from eval_diffusion_v3 import reference_scores
from run_project_eval import ldm_generator


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = {
        "LDM_400": "checkpoints/ldm_400.pt",
        "LDM_vae200_400": "checkpoints/ldm_vae200_400.pt",
    }
    missing = [path for path in paths.values() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Poids manquants : " + ", ".join(missing))
    results = Path("results.csv")
    with results.open(newline="", encoding="utf-8") as source:
        baseline = next((row for row in csv.DictReader(source) if row["model"] == "cVAE"), None)
    if baseline is None:
        raise ValueError("Aucune ligne cVAE dans results.csv")
    inputs = load_project_inputs(device=device)
    scores = reference_scores(inputs, device)
    for name, checkpoint in paths.items():
        print("Évaluation :", name, flush=True)
        outcome = evaluate_run(
            model_name=name, generate_batch=ldm_generator(checkpoint, device),
            judge=inputs["judge"], real_images=inputs["real_images"],
            labels=inputs["labels"], seeds=inputs["seeds"],
            device=device, batch_size=16, subset_size=50,
            baseline=baseline, baseline_case_scores=scores, output_csv=results)
        row = outcome["row"]
        print(f"{name} | FID {row['fid']:.2f} | KID {row['kid_mean']:.4f} | "
              f"juge {row['judge_accuracy']:.1%} | diversité {row['diversity_macro']:.3f} | "
              f"temps/100 {row['seconds_per_100']:.2f} s | "
              f"améliorés {row['cases_improved']} / dégradés {row['cases_degraded']}", flush=True)


if __name__ == "__main__":
    main()
