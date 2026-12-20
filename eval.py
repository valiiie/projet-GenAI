"""Évaluation commune des générateurs conditionnels.

À appeler depuis le script qui charge les checkpoints et le classifieur juge.
Le générateur reçoit (labels, seeds) et renvoie des images (N, 3, H, W).
Le juge reçoit des images [0, 1] et renvoie les logits (N, n_classes).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from src.metrics import diversity, fid_kid


FIELDS = (
    "date_utc", "model", "seed", "protocol_sha256", "n_generated", "n_real", "batch_size",
    "fid", "kid_mean", "kid_std", "diversity_macro", "judge_accuracy",
    "seconds_per_100", "baseline", "delta_fid", "delta_kid",
    "delta_judge_accuracy", "delta_seconds_per_100", "metrics_improved",
    "metrics_degraded", "cases_improved", "cases_degraded", "cases_unchanged",
)


def fixed_protocol(n_classes: int = 8, per_class: int = 125, seed: int = 10000) -> tuple[Tensor, Tensor]:
    """Protocole par défaut ; préférer load_project_inputs() au projet réel."""
    if n_classes < 2 or per_class < 2 or seed < 0:
        raise ValueError("n_classes et per_class >= 2 ; seed >= 0")
    labels = torch.arange(n_classes).repeat_interleave(per_class)
    seeds = torch.arange(seed, seed + len(labels), dtype=torch.long)
    return labels, seeds


def load_project_inputs(
    *,
    seeds_path: str | Path = "configs/seeds.json",
    test_path: str | Path = "data/processed/test.pt",
    judge_path: str | Path = "checkpoints/judge.pt",
    device: str | torch.device = "cpu",
) -> dict:
    """Charge exactement les 1000 cas figés, le test réel et le juge du dépôt."""
    from src.judge import load_judge

    with Path(seeds_path).open(encoding="utf-8") as source:
        cases = json.load(source)
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("La liste des cas est vide ou comporte des ID en double")
    labels = torch.tensor([case["class_id"] for case in cases], dtype=torch.long)
    seeds = torch.tensor([case["seed"] for case in cases], dtype=torch.long)
    test = torch.load(test_path, map_location="cpu", weights_only=True)
    return {
        "real_images": test["images"].float() / 255.0,
        "labels": labels,
        "seeds": seeds,
        "judge": load_judge(judge_path, device=str(device)),
    }


def load_project_generator(model_name: str, device: str | torch.device = "cpu") -> Callable[[Tensor, Tensor], Tensor]:
    """Adapte les modèles cVAE et cGAN à evaluate_run(labels, seeds)."""
    device = torch.device(device)
    if model_name == "cVAE":
        from src.models.vae import load_vae

        model = load_vae(device=str(device))

        def vae_batch(labels: Tensor, seeds: Tensor) -> Tensor:
            noise = torch.stack([
                torch.randn((model.latent_channels, 8, 8),
                            generator=torch.Generator(device="cpu").manual_seed(int(seed)))
                for seed in seeds.cpu().tolist()
            ]).to(device)
            return model.decode(noise, labels.to(device))

        return vae_batch
    if model_name == "cGAN":
        from src.models.gan import generate_batch, load_gan

        model = load_gan(device=str(device))

        def gan_batch(labels: Tensor, seeds: Tensor) -> Tensor:
            return generate_batch(labels, seeds, model=model)

        return gan_batch
    if model_name in ("DDPM", "DDIM"):
        from src.models.diffusion import generate_batch, load_diffusion

        model, process = load_diffusion(device=str(device))

        def diffusion_batch(labels: Tensor, seeds: Tensor) -> Tensor:
            return generate_batch(labels, seeds, model=model, process=process,
                                  method=model_name.lower())

        return diffusion_batch
    raise ValueError(f"Modèle inconnu : {model_name!r}")


def _zero_one(images: Tensor, input_range: str) -> Tensor:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Images attendues : (N, 3, H, W)")
    if input_range == "neg_one_one":
        return (images + 1) / 2
    if input_range == "uint8":
        return images.float() / 255
    if input_range == "zero_one":
        return images
    raise ValueError("input_range invalide")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _append_row(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as source:
            if tuple(next(csv.reader(source))) != FIELDS:
                raise ValueError(f"En-tête incompatible dans {path} ; sauvegarder l'ancien CSV avant de continuer")
    else:
        with path.open("w", newline="", encoding="utf-8") as target:
            csv.writer(target).writerow(FIELDS)
    with path.open("a", newline="", encoding="utf-8") as target:
        csv.DictWriter(target, fieldnames=FIELDS).writerow(row)


@torch.no_grad()
def evaluate_run(
    *,
    model_name: str,
    generate_batch: Callable[[Tensor, Tensor], Tensor],
    judge: Callable[[Tensor], Tensor],
    real_images: Tensor,
    labels: Tensor,
    seeds: Tensor,
    real_range: str = "zero_one",
    fake_range: str = "zero_one",
    device: str | torch.device = "cpu",
    batch_size: int = 32,
    subset_size: int = 50,
    baseline: dict | None = None,
    baseline_case_scores: Tensor | None = None,
    output_csv: str | Path = "results.csv",
) -> dict:
    """Évalue un essai et ajoute une ligne à results.csv.

    ``baseline`` est la ligne renvoyée par l'essai cVAE. Pour les compteurs
    image par image, passer aussi son ``case_scores`` avec les mêmes labels et
    seeds. Les deltas de métriques sont ``modèle - cVAE``.
    """
    device = torch.device(device)
    labels = torch.as_tensor(labels, dtype=torch.long).flatten().cpu()
    seeds = torch.as_tensor(seeds, dtype=torch.long).flatten().cpu()
    if not model_name.strip() or batch_size <= 0 or len(labels) < 2 or len(labels) != len(seeds):
        raise ValueError("Modèle, tailles, labels ou graines invalides")
    if len(set(seeds.tolist())) != len(seeds):
        raise ValueError("Une graine distincte est requise pour chaque image")
    protocol_sha256 = hashlib.sha256(
        (str(labels.tolist()) + "|" + str(seeds.tolist())).encode("ascii")
    ).hexdigest()
    if baseline_case_scores is not None and baseline is None:
        raise ValueError("Fournir baseline avec baseline_case_scores")
    if baseline is not None:
        if baseline.get("protocol_sha256") != protocol_sha256:
            raise ValueError("La référence cVAE doit utiliser les mêmes graines et effectifs")
        if baseline.get("model") == model_name:
            raise ValueError("La référence doit provenir d'un autre modèle")

    fake_batches = []
    scores = []
    correct = 0
    _sync(device)
    elapsed = 0.0
    for i in range(0, len(labels), batch_size):
        batch_labels = labels[i:i + batch_size]
        batch_seeds = seeds[i:i + batch_size]
        # Le générateur est responsable d'utiliser ces graines, sans modifier
        # l'ordre des images. Cela permet la comparaison cas par cas.
        _sync(device)
        before = time.perf_counter()
        generated = generate_batch(batch_labels.to(device), batch_seeds.to(device))
        _sync(device)
        elapsed += time.perf_counter() - before
        if not isinstance(generated, Tensor) or generated.ndim != 4 or len(generated) != len(batch_labels):
            raise ValueError("generate_batch(labels, seeds) doit renvoyer N images")
        generated = _zero_one(generated, fake_range)
        if not torch.isfinite(generated).all() or generated.min() < -1e-5 or generated.max() > 1 + 1e-5:
            raise ValueError("Images générées hors de [0, 1]")
        fake_batches.append(generated.detach().cpu().clamp(0, 1))
        logits = judge(generated)
        if not isinstance(logits, Tensor) or logits.ndim != 2 or len(logits) != len(batch_labels):
            raise ValueError("judge(images) doit retourner des logits (N, n_classes)")
        if batch_labels.min() < 0 or batch_labels.max() >= logits.shape[1]:
            raise ValueError("Classe hors de l'intervalle des sorties du juge")
        target = batch_labels.to(logits.device)
        probabilities = logits.softmax(dim=1)
        scores.append(probabilities.gather(1, target[:, None]).flatten().cpu())
        correct += int((logits.argmax(dim=1) == target).sum().item())

    fake = torch.cat(fake_batches)
    real = _zero_one(real_images, real_range)
    if real.ndim != 4 or real.shape[0] < subset_size:
        raise ValueError("Pas assez de vraies images pour KID")
    distribution = fid_kid(real, fake, device=device, subset_size=subset_size)
    diverse = diversity(fake, labels)
    case_scores = torch.cat(scores)
    row = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_name,
        "seed": int(seeds[0]),
        "protocol_sha256": protocol_sha256,
        "n_generated": len(labels),
        "n_real": int(real.shape[0]),
        "batch_size": batch_size,
        "fid": distribution["fid"],
        "kid_mean": distribution["kid_mean"],
        "kid_std": distribution["kid_std"],
        "diversity_macro": diverse["diversity_macro"],
        "judge_accuracy": correct / len(labels),
        "seconds_per_100": elapsed * 100 / len(labels),
        "baseline": baseline["model"] if baseline else "",
        "delta_fid": "", "delta_kid": "", "delta_judge_accuracy": "",
        "delta_seconds_per_100": "", "metrics_improved": "", "metrics_degraded": "",
        "cases_improved": "", "cases_degraded": "", "cases_unchanged": "",
    }
    if baseline is not None:
        directions = {"fid": -1, "kid_mean": -1, "judge_accuracy": 1, "seconds_per_100": -1}
        better = worse = 0
        for key, direction in directions.items():
            delta = float(row[key]) - float(baseline[key])
            if not math.isfinite(delta):
                raise ValueError(f"Score non fini : {key}")
            row[{"fid": "delta_fid", "kid_mean": "delta_kid",
                 "judge_accuracy": "delta_judge_accuracy",
                 "seconds_per_100": "delta_seconds_per_100"}[key]] = delta
            better += direction * delta > 1e-9
            worse += direction * delta < -1e-9
        row["metrics_improved"] = better
        row["metrics_degraded"] = worse
        if baseline_case_scores is not None:
            reference = torch.as_tensor(baseline_case_scores).flatten().cpu()
            if len(reference) != len(case_scores):
                raise ValueError("La référence image par image n'a pas le bon effectif")
            diff = case_scores - reference
            row["cases_improved"] = int((diff > 1e-6).sum())
            row["cases_degraded"] = int((diff < -1e-6).sum())
            row["cases_unchanged"] = int((diff.abs() <= 1e-6).sum())
    _append_row(output_csv, row)
    return {"row": row, "case_scores": case_scores}


if __name__ == "__main__":
    # Lance la sélection finale avec le même protocole que les variantes.
    from eval_final_selection import main

    main()
