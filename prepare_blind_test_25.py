"""Crée 25 images pour le test humain : 13 références et 12 générées.

Lancer depuis la racine du dépôt : python prepare_blind_test_25.py
Ne jamais envoyer private_key.csv aux participants.
"""

import csv
import json
import random
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torchvision.transforms.functional import to_pil_image
from PIL import Image

from src.models.vae import generate_from_seeds as vae_generate
from src.models.gan import generate_from_seeds as gan_generate
from src.models.diffusion import generate_from_seeds as ddpm_generate
from src.models.ldm import generate_from_seeds as ldm_generate


ROOT = Path("outputs/blind_test_25")
IMAGES = ROOT / "images"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    dataset = torch.load("data/processed/test.pt", map_location="cpu", weights_only=True)
    with Path("configs/seeds.json").open(encoding="utf-8") as source:
        cases = json.load(source)

    rng = random.Random(20261219)
    entries = []
    # 13 images réservées au test ; deux par classe 0..4, une par classe 5..7.
    for label, amount in enumerate((2, 2, 2, 2, 2, 1, 1, 1)):
        indices = (dataset["labels"] == label).nonzero(as_tuple=True)[0].tolist()
        for index in rng.sample(indices, amount):
            image = dataset["images"][index].float() / 255.0
            entries.append(("dataset", image, label, f"test_index_{index}"))

    # 3 images pour chacun des quatre niveaux, couvrant toutes les classes.
    plans = (
        ("VAE_200", (0, 1, 2), vae_generate,
         {"checkpoint_path": "checkpoints/vae_200.pt"}),
        ("GAN_300", (3, 4, 5), gan_generate,
         {"checkpoint_path": "checkpoints/gan_300.pt"}),
        ("DDPM_v4", (6, 7, 0), ddpm_generate,
         {"checkpoint_path": "checkpoints/diffusion_v4.pt", "method": "ddpm"}),
        ("LDM_vae200_400", (1, 3, 5), ldm_generate,
         {"checkpoint_path": "checkpoints/ldm_vae200_400.pt"}),
    )
    for source, labels, generate, kwargs in plans:
        chosen = [next(case for case in cases if case["class_id"] == label
                       and case["id"] % 125 == 20 + i)
                  for i, label in enumerate(labels)]
        created = generate(chosen, device=DEVICE, **kwargs)
        for case, image in zip(chosen, created):
            entries.append((source, image, case["class_id"], f"seed_{case['seed']}"))

    assert len(entries) == 25
    rng.shuffle(entries)
    keys = []
    with ZipFile(ROOT / "images_pour_formulaire.zip", "w", ZIP_DEFLATED) as archive:
        for number, (source, image, label, case) in enumerate(entries, start=1):
            filename = f"image_{number:02d}.png"
            path = IMAGES / filename
            # Même redimensionnement de présentation pour références et générées.
            to_pil_image(image.clamp(0, 1)).resize(
                (256, 256), Image.Resampling.NEAREST).save(path)
            archive.write(path, arcname=filename)
            keys.append({"question": f"image_{number:02d}",
                         "correct_answer": "Image du jeu de données" if source == "dataset"
                         else "Image générée par un modèle",
                         "source": source, "class_id": label, "case": case})

    with (ROOT / "private_key.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=keys[0].keys())
        writer.writeheader()
        writer.writerows(keys)
    (ROOT / "texte_formulaire.txt").write_text(
        "Titre : Visages cartoon : image du jeu de données ou générée ?\n\n"
        "Consigne : Pour chaque image, indiquez si elle provient du jeu de données "
        "de référence ou si elle a été créée par l'un de nos modèles. "
        "Répondez selon votre impression, sans aide extérieure.\n\n"
        "Pour les 25 images, créer une question à choix unique obligatoire intitulée "
        "Image 01, Image 02, ..., Image 25 ; attacher le fichier image_XX.png correspondant.\n"
        "Réponses : Image du jeu de données / Image générée par un modèle.\n"
        "Ne pas partager private_key.csv avec les participants.\n"
        "Recueillir au moins 10 réponses et exporter les réponses en CSV.\n",
        encoding="utf-8")
    print(f"Prêt : {ROOT / 'images_pour_formulaire.zip'} (25 images numérotées)")
    print(f"Clé privée : {ROOT / 'private_key.csv'} (ne pas partager)")
    print(f"Texte du formulaire : {ROOT / 'texte_formulaire.txt'}")


if __name__ == "__main__":
    main()
