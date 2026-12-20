"""Évalue DDPM/DDIM v3 sur les 1000 cas figés, comparés au VAE initial.

Lancer depuis la racine du dépôt : python eval_diffusion_v3.py
Nécessite une ligne cVAE dans results.csv. Ajoute deux essais au même fichier.
"""

import csv
from pathlib import Path

import torch

from eval import evaluate_run, load_project_generator, load_project_inputs
from src.models.diffusion import generate_batch, load_diffusion


def reference_scores(inputs: dict, device: str) -> torch.Tensor:
    """Recalcule les probabilités par cas du VAE sans répéter FID/KID."""
    generator = load_project_generator("cVAE", device)
    labels, seeds, judge = inputs["labels"], inputs["seeds"], inputs["judge"]
    chunks = []
    with torch.no_grad():
        for start in range(0, len(labels), 16):
            y = labels[start:start + 16].to(device)
            s = seeds[start:start + 16].to(device)
            scores = judge(generator(y, s)).softmax(dim=1)
            chunks.append(scores.gather(1, y[:, None]).flatten().cpu())
    return torch.cat(chunks)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = Path("results.csv")
    if not results.exists():
        raise FileNotFoundError("results.csv absent : lancer d'abord run_project_eval.py")
    with results.open(newline="", encoding="utf-8") as source:
        baseline = next((row for row in csv.DictReader(source) if row["model"] == "cVAE"), None)
    if baseline is None:
        raise ValueError("Aucune ligne cVAE dans results.csv")
    inputs = load_project_inputs(device=device)
    case_scores = reference_scores(inputs, device)
    model, process = load_diffusion("checkpoints/diffusion_v3.pt", device)
    for method in ("ddpm", "ddim"):
        def generate(y, s, selected=method):
            return generate_batch(y, s, model=model, process=process,
                                  method=selected, ddim_steps=20)

        print(f"Évaluation de {method.upper()}_v3...", flush=True)
        result = evaluate_run(
            model_name=method.upper() + "_v3", generate_batch=generate,
            judge=inputs["judge"], real_images=inputs["real_images"],
            labels=inputs["labels"], seeds=inputs["seeds"], device=device,
            batch_size=16, subset_size=50, baseline=baseline,
            baseline_case_scores=case_scores, output_csv=results)
        row = result["row"]
        print(f"{method.upper()}_v3 | FID {row['fid']:.2f} | KID {row['kid_mean']:.4f} | "
              f"juge {row['judge_accuracy']:.1%} | diversité {row['diversity_macro']:.3f} | "
              f"améliorés {row['cases_improved']} / dégradés {row['cases_degraded']}", flush=True)


if __name__ == "__main__":
    main()
