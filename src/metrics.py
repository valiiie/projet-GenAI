"""Mesures communes aux modèles cVAE, cGAN et diffusion.

Les images attendues sont des tenseurs RGB (N, 3, H, W). Passer
``input_range='neg_one_one'`` si la sortie du générateur est dans [-1, 1].
Les mesures FID/KID utilisent les caractéristiques Inception de torch-fidelity.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

import torch
from torch import Tensor


def _batches(images: Tensor | Iterable[Tensor]) -> Iterable[Tensor]:
    if isinstance(images, Tensor):
        yield from images.split(8)
    else:
        yield from images


def _uint8_rgb(images: Tensor, input_range: str) -> Tensor:
    if images.ndim != 4 or images.shape[1] != 3 or images.shape[0] == 0:
        raise ValueError("Images attendues : (N, 3, H, W), avec N > 0")
    if input_range == "uint8":
        if images.dtype != torch.uint8:
            raise ValueError("input_range='uint8' requiert un tenseur torch.uint8")
        return images
    if input_range not in ("zero_one", "neg_one_one"):
        raise ValueError("input_range doit être 'uint8', 'zero_one' ou 'neg_one_one'")
    if not torch.is_floating_point(images) or not torch.isfinite(images).all():
        raise ValueError("Images flottantes finies attendues")
    low, high = (0.0, 1.0) if input_range == "zero_one" else (-1.0, 1.0)
    if images.min() < low - 1e-5 or images.max() > high + 1e-5:
        raise ValueError(f"Images hors de l'intervalle [{low}, {high}]")
    scaled = images if input_range == "zero_one" else (images + 1) / 2
    return (scaled.clamp(0, 1) * 255).round().to(torch.uint8)


@torch.no_grad()
def fid_kid(
    real_images: Tensor | Iterable[Tensor],
    fake_images: Tensor | Iterable[Tensor],
    *,
    input_range: str = "zero_one",
    device: str | torch.device = "cpu",
    subset_size: int = 50,
    subsets: int = 100,
) -> dict[str, float | int]:
    """Calcule FID et KID globalement sur les mêmes images pour chaque modèle.

    Les itérables sont consommés une fois. Au moins deux images de chaque type
    sont nécessaires ; ``subset_size`` ne peut dépasser le plus petit effectif.
    Utiliser les mêmes vraies images et les mêmes graines pour tous les modèles.
    """
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    if subset_size < 2 or subsets < 2:
        raise ValueError("subset_size et subsets doivent être >= 2")
    device = torch.device(device)
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    kid = KernelInceptionDistance(
        feature=2048, normalize=False, subset_size=subset_size, subsets=subsets
    ).to(device)
    counts = {"real": 0, "fake": 0}
    for source, is_real in ((real_images, True), (fake_images, False)):
        for batch in _batches(source):
            batch = _uint8_rgb(batch, input_range).to(device)
            counts["real" if is_real else "fake"] += batch.shape[0]
            fid.update(batch, real=is_real)
            kid.update(batch, real=is_real)
    if min(counts.values()) < max(2, subset_size):
        raise ValueError(
            f"FID/KID requièrent au moins {max(2, subset_size)} images réelles "
            f"et générées ; effectifs : {counts}"
        )
    fid_score = fid.compute()
    kid_mean, kid_std = kid.compute()
    return {
        "fid": float(fid_score.item()),
        "kid_mean": float(kid_mean.item()),
        "kid_std": float(kid_std.item()),
        "n_real": counts["real"],
        "n_fake": counts["fake"],
    }


@torch.no_grad()
def diversity(
    fake_images: Tensor,
    labels: Tensor | None = None,
    *,
    input_range: str = "zero_one",
) -> dict[str, float | dict[int, float]]:
    """Distance RMS moyenne entre paires d'images de chaque classe, dans [0, 1].

    Plus le score est haut, plus les pixels diffèrent. Ce proxy ne mesure ni la
    qualité perceptuelle ni, à lui seul, l'absence d'effondrement de mode.
    Sans labels, toutes les images sont considérées comme une seule classe.
    """
    images = _uint8_rgb(fake_images, input_range).float().cpu() / 255
    n = images.shape[0]
    if labels is None:
        labels = torch.zeros(n, dtype=torch.long)
    labels = torch.as_tensor(labels).reshape(-1).cpu()
    if len(labels) != n:
        raise ValueError("Il faut une étiquette par image générée")
    flattened = images.reshape(n, -1)
    by_class: dict[int, float] = {}
    for label in torch.unique(labels).tolist():
        group = flattened[labels == label]
        if len(group) < 2:
            raise ValueError(f"Au moins 2 images nécessaires pour la classe {label}")
        distances = torch.pdist(group, p=2) / (group.shape[1] ** 0.5)
        by_class[int(label)] = float(distances.mean().item())
    return {
        "diversity_macro": sum(by_class.values()) / len(by_class),
        "diversity_by_class": by_class,
    }


@torch.no_grad()
def generation_time_per_100(
    generate_batch: Callable[[int], Tensor],
    *,
    n_images: int = 100,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> float:
    """Chronomètre n_images générations et extrapole à 100 images.

    ``generate_batch(n)`` doit retourner exactement n images. Conserver le même
    matériel, batch_size et nombre de pas de diffusion entre comparaisons.
    """
    if n_images <= 0 or batch_size <= 0:
        raise ValueError("n_images et batch_size doivent être positifs")
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for offset in range(0, n_images, batch_size):
        expected = min(batch_size, n_images - offset)
        result = generate_batch(expected)
        if not isinstance(result, Tensor) or result.ndim != 4 or len(result) != expected:
            raise ValueError("generate_batch(n) doit renvoyer n images (N, C, H, W)")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 100 / n_images
