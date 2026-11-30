import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import kagglehub
import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image
from tqdm import tqdm

# Configuration fixe du protocole (ne plus modifier après le Niveau 0)
KAGGLE_DATASET = "brendanartley/cartoon-faces-googles-cartoon-set"
PROCESSED_DIR = Path("data/processed")
SEEDS_PATH = Path("configs/seeds.json")

IMAGE_SIZE = 32
MAX_PER_CLASS = 500 
NUM_TEST_SEEDS = 1000
GLOBAL_SEED = 42


def rgb_to_french_name(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    if max(r, g, b) < 75:
        return "noirs"
    if r > 180 and g > 140 and b < 110:
        return "blonds"
    if r > 140 and g < 105 and b < 85:
        return "roux"
    if r > g > b and r < 170:
        return "chatains"
    if b > r and b > g:
        return "bleus"
    if r > 150 and b > 120:
        return "roses"
    return f"rgb_{r}_{g}_{b}"


def extract_visual_attributes(img_path: Path):
    """Extrait (tenseur_32x32, couleur_cheveux, lunettes_foncees_visibles)."""
    with Image.open(img_path) as img:
        img_rgb = img.convert("RGB")
        w, h = img_rgb.size
        arr = np.asarray(img_rgb, dtype=np.float32)

        # 1. Couleur des cheveux (haut du crâne : y=16%..22%, x=44%..56%)
        hair_patch = arr[int(0.16 * h) : int(0.22 * h), int(0.44 * w) : int(0.56 * w)]
        hair_rgb = np.median(hair_patch.reshape(-1, 3), axis=0)
        if np.mean(hair_rgb) > 235:  # Ignorer les têtes chauves
            return None
        hair_bin = tuple((int(c) // 32) * 32 + 16 for c in hair_rgb)

        # 2. Couleur de peau de référence (front)
        skin_patch = arr[int(0.36 * h) : int(0.40 * h), int(0.46 * w) : int(0.54 * w)]
        skin_rgb = np.median(skin_patch.reshape(-1, 3), axis=0)

        # 3. Détection stricte : lunettes de soleil foncées vs yeux totalement nus
        left_eye = arr[int(0.48 * h) : int(0.53 * h), int(0.36 * w) : int(0.43 * w)]
        right_eye = arr[int(0.48 * h) : int(0.53 * h), int(0.57 * w) : int(0.64 * w)]
        eye_brightness = 0.5 * (float(np.median(left_eye)) + float(np.median(right_eye)))

        bridge_patch = arr[int(0.48 * h) : int(0.52 * h), int(0.48 * w) : int(0.52 * w)]
        bridge_diff = float(np.percentile(np.linalg.norm(bridge_patch - skin_rgb, axis=-1), 90))

        # Verres sombres couvrant les yeux -> très visibles même en 32x32
        if eye_brightness < 95.0 and bridge_diff > 45.0:
            has_glasses = 1
        # Aucune monture sur le nez et zone oculaire claire -> sans lunettes garanti
        elif bridge_diff < 18.0 and eye_brightness > 135.0:
            has_glasses = 0
        else:
            # Exclure les montures fines intermédiaires invisibles en 32x32
            return None

        # 4. Redimensionnement en 32x32 RGB uint8
        small = img_rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        tensor_32 = torch.from_numpy(np.asarray(small, dtype=np.uint8).transpose(2, 0, 1).copy())
        return tensor_32, hair_bin, has_glasses


def main():
    rng = random.Random(GLOBAL_SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SEEDS_PATH.parent.mkdir(parents=True, exist_ok=True)

    dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    jpg_root = dataset_path / "cartoonset100k_jpg"

    # Parcourir les dossiers 0 à 4 (50 000 images) pour avoir assez de lunettes foncées
    candidate_files = []
    for folder_idx in ["0", "1", "2", "3", "4"]:
        sub = jpg_root / folder_idx
        if sub.exists():
            candidate_files.extend(sorted(sub.glob("*.jpg")))

    print(f"Analyse de {len(candidate_files)} images depuis le cache local...")
    records = []
    hair_counter = Counter()

    for img_path in tqdm(candidate_files, desc="Extraction attributs & 32x32"):
        res = extract_visual_attributes(img_path)
        if res is not None:
            tensor_32, hair_bin, has_glasses = res
            records.append((tensor_32, hair_bin, has_glasses))
            hair_counter[hair_bin] += 1

    # Sélection des 4 couleurs de cheveux les plus fréquentes et visuellement distinctes
    selected_hairs = []
    for candidate_rgb, _ in hair_counter.most_common():
        if all(np.linalg.norm(np.array(candidate_rgb) - np.array(h)) > 55 for h in selected_hairs):
            selected_hairs.append(candidate_rgb)
        if len(selected_hairs) == 4:
            break

    hair_to_idx = {h: i for i, h in enumerate(selected_hairs)}
    grouped = defaultdict(list)
    for tensor_32, hair_bin, has_glasses in records:
        if hair_bin in hair_to_idx:
            class_id = hair_to_idx[hair_bin] * 2 + has_glasses
            grouped[class_id].append(tensor_32)

    # Équilibrage strict des 8 classes et split 80% train / 10% val / 10% test
    min_available = min(len(grouped[c]) for c in range(8))
    per_class = min(MAX_PER_CLASS, min_available)
    print(f"\nÉquilibrage à {per_class} images par classe ({per_class * 8} images au total).")

    n_train = int(0.8 * per_class)
    n_val = int(0.1 * per_class)

    splits = {"train": [], "val": [], "test": []}
    class_names = {}

    for class_id in range(8):
        hair_rgb = selected_hairs[class_id // 2]
        hair_label = rgb_to_french_name(hair_rgb)
        glasses_label = "avec_lunettes" if (class_id % 2 == 1) else "sans_lunettes"
        class_names[class_id] = f"cheveux_{hair_label}_{glasses_label}"

        pool = list(grouped[class_id])
        rng.shuffle(pool)
        selected = pool[:per_class]

        splits["train"].extend((t, class_id) for t in selected[:n_train])
        splits["val"].extend((t, class_id) for t in selected[n_train : n_train + n_val])
        splits["test"].extend((t, class_id) for t in selected[n_train + n_val :])

    # Sauvegarde
    for split_name, items in splits.items():
        rng.shuffle(items)
        imgs = torch.stack([t for t, _ in items], dim=0)
        labels = torch.tensor([c for _, c in items], dtype=torch.long)

        torch.save({"images": imgs, "labels": labels}, PROCESSED_DIR / f"{split_name}.pt")
        print(f"Sauvegardé {split_name}.pt : {imgs.shape}")

    # Grille de contrôle (2 images réelles par classe)
    train_data = torch.load(PROCESSED_DIR / "train.pt", weights_only=True)
    sample_imgs = []
    for c in range(8):
        c_indices = (train_data["labels"] == c).nonzero(as_tuple=True)[0][:2]
        sample_imgs.append(train_data["images"][c_indices].float() / 255.0)
    grid_tensor = torch.cat(sample_imgs, dim=0)
    save_image(grid_tensor, PROCESSED_DIR / "sample_real_grid.png", nrow=4)

    # Génération de la liste figée des 1 000 graines de test
    seeds_per_class = NUM_TEST_SEEDS // 8
    test_cases = []
    case_id = 0
    for class_id in range(8):
        for _ in range(seeds_per_class):
            test_cases.append({
                "id": case_id,
                "seed": 10000 + case_id,
                "class_id": class_id,
                "class_name": class_names[class_id],
            })
            case_id += 1

    with open(SEEDS_PATH, "w", encoding="utf-8") as f:
        json.dump(test_cases, f, indent=2, ensure_ascii=False)

    metadata = {
        "dataset": "Google Cartoon Set (cartoonset100k_jpg)",
        "license": "CC BY 4.0",
        "image_size": IMAGE_SIZE,
        "num_classes": 8,
        "class_names": class_names,
        "per_class_total": per_class,
        "splits": {
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        },
        "num_test_seeds": len(test_cases),
    }
    with open(PROCESSED_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\nTerminé avec succès !")
    print("Classes retenues :", class_names)
    print(f"- Tenseurs prêts dans : {PROCESSED_DIR}")
    print(f"- Grille de contrôle : {PROCESSED_DIR / 'sample_real_grid.png'}")
    print(f"- 1 000 graines figées : {SEEDS_PATH}")


if __name__ == "__main__":
    main()