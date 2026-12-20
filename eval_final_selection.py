"""Final comparison: same 1000 seeds, with cVAE_200 as the common baseline.

Run from the repository root: python eval_final_selection.py
Appends five rows to results.csv, including DDIM as a level-2 variant.
"""

import torch

from eval import evaluate_run, load_project_inputs
from eval_long_variants import vae_generator, gan_generator, diffusion_generator
from run_project_eval import ldm_generator


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    inputs = load_project_inputs(device=device)
    options = [
        ("cVAE_200", lambda: vae_generator("checkpoints/vae_200.pt", device)),
        ("cGAN_300", lambda: gan_generator("checkpoints/gan_300.pt", device)),
        ("DDPM_v4", lambda: diffusion_generator("checkpoints/diffusion_v4.pt", "ddpm", device)),
        ("DDIM_v4", lambda: diffusion_generator("checkpoints/diffusion_v4.pt", "ddim", device)),
        ("LDM_vae200_400", lambda: ldm_generator("checkpoints/ldm_vae200_400.pt", device)),
    ]
    baseline = None
    case_scores = None
    print(f"Images réelles : {len(inputs['real_images'])} | graines : {len(inputs['seeds'])} | "
          f"appareil : {device}", flush=True)
    for name, setup in options:
        print("Évaluation :", name, flush=True)
        outcome = evaluate_run(
            model_name=name, generate_batch=setup(), judge=inputs["judge"],
            real_images=inputs["real_images"], labels=inputs["labels"],
            seeds=inputs["seeds"], device=device, batch_size=16, subset_size=50,
            baseline=baseline, baseline_case_scores=case_scores,
            output_csv="results.csv")
        row = outcome["row"]
        print(f"{name} | FID {row['fid']:.2f} | KID {row['kid_mean']:.4f} | "
              f"juge {row['judge_accuracy']:.1%} | diversité {row['diversity_macro']:.3f} | "
              f"temps/100 {row['seconds_per_100']:.2f} s | "
              f"cas + {row['cases_improved']} / - {row['cases_degraded']}", flush=True)
        if baseline is None:
            baseline = row
            case_scores = outcome["case_scores"]
    print("Terminé : 5 essais ajoutés à results.csv")


if __name__ == "__main__":
    main()
