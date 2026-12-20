# Génération conditionnelle de visages cartoon

Projet DATA & IA APP (parcours Image). Quatre niveaux entraînés sur les mêmes images
32 × 32 : VAE (niveau 0), GAN (niveau 1), diffusion DDPM/DDIM (niveau 2),
diffusion latente avec décodeur VAE (niveau 3).

## Livrables

- **Rapport écrit** : [rapport_GenAI-v6.pdf](./rapport_GenAI-v6.pdf) *(adapter le nom et le chemin exact après ajout au dépôt)*
- **Vidéo de présentation** (~3 min 30) : [video_presentation.mp4](./video_presentation.mp4) *(adapter le nom et le chemin exact après ajout au dépôt)*
- **Formulaire du test humain à l'aveugle** : [Test à l'aveugle — visages cartoon (Google Forms)](https://docs.google.com/forms/d/e/1FAIpQLSd75VcNoUlp5GvUPmsmE7EoxShVb_iXOzXIZOKvlOAPGRdHnw/viewform)

## Données et protocole

- Source : `brendanartley/cartoon-faces-googles-cartoon-set` (Cartoon Set,
  licence CC BY 4.0 ; télécharger avec `data/prepare_data.py`).
- 50 000 images examinées, 8 classes selon couleur de cheveux et présence de
  lunettes ; 116 images par classe, soit 928 au total.
- Train : 736, validation : 88, test : 104. Les fichiers
  `data/processed/train.pt`, `val.pt` et `test.pt` sont inclus dans le dépôt
  pour reproduire exactement la séparation utilisée lors de l'évaluation.
- Les 1 000 cas de `configs/seeds.json` sont fixés avant l'évaluation : mêmes
  classes, mêmes graines et même taille d'image pour tous les niveaux.
- Le juge `checkpoints/judge.pt` est entraîné sur les vraies images, puis gelé.
  Une classification correcte ne garantit pas la qualité visuelle.
- FID/KID sont calculés avec seulement 104 images réelles : interpréter les
  petites différences avec prudence. Les 1 000 images générées sont identiques
  d'un essai à l'autre pour une graine et un checkpoint donnés.

## Installation (PowerShell, depuis la racine du dépôt)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sur la machine de l'essai (RTX 4060, pilote 576.28), la version CPU de PyTorch
a été remplacée par une version CUDA 12.6 :

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.14.1 torchvision==0.29.1 --index-url [https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

Adapter la variante CUDA au pilote/GPU utilisé. Un GPU accélère les essais,
mais les scripts peuvent aussi tourner sur CPU.

## Préparation et entraînement des variantes retenues

Lancer les commandes séparément dans l'ordre. Les trois splits sont inclus ; le
script de préparation permet de les recréer à partir du jeu de données d'origine.
Contrôler que `git diff -- configs/seeds.json` reste vide avant toute comparaison.

```powershell
.\.venv\Scripts\python.exe data\prepare_data.py
.\.venv\Scripts\python.exe -m src.judge
.\.venv\Scripts\python.exe -c "from pathlib import Path; import src.models.vae as v; v.EPOCHS=200; v.CHECKPOINT_PATH=Path('checkpoints/vae_200.pt'); v.OUTPUT_DIR=Path('outputs/vae_200'); v.train_vae()"
.\.venv\Scripts\python.exe -c "from pathlib import Path; import src.models.gan as g; g.EPOCHS=300; g.CHECKPOINT_PATH=Path('checkpoints/gan_300.pt'); g.OUTPUT_DIR=Path('outputs/gan_300'); g.train_gan()"
.\.venv\Scripts\python.exe -c "from pathlib import Path; import src.models.diffusion as d; d.EPOCHS=600; d.CHECKPOINT_PATH=Path('checkpoints/diffusion_v4.pt'); d.OUTPUT_DIR=Path('outputs/diffusion_v4'); d.train_diffusion()"
.\.venv\Scripts\python.exe -c "from pathlib import Path; import src.models.ldm as l; l.EPOCHS=400; l.VAE_CHECKPOINT_PATH=Path('checkpoints/vae_200.pt'); l.CHECKPOINT_PATH=Path('checkpoints/ldm_vae200_400.pt'); l.OUTPUT_DIR=Path('outputs/ldm_vae200_400'); l.train_ldm()"
```

Le niveau 2 utilise un planning de bruit corrigé (`beta_end=0.1` avec 100 pas).
Le checkpoint original `diffusion.pt`, sans métadonnée `beta_end`, conserve
l'ancien planning (`beta_end=0.02`) pour les comparaisons historiques.
L'échantillonnage DDIM et la perte ELBO du VAE sont implémentés dans le projet.

Chaque entraînement a duré moins de 30 minutes sur la machine testée. Les
checkpoints des variantes finales sont inclus dans le dépôt. Les commandes
ci-dessus permettent de les réentraîner si nécessaire.

## Évaluation et résultats

`eval.py` définit le protocole et les métriques, puis lance la sélection
finale avec les checkpoints retenus :

```powershell
.\.venv\Scripts\python.exe eval.py
```

Ce lanceur ajoute les essais à `results.csv` avec la référence `cVAE_200`,
le même juge, les mêmes 1 000 cas et la comparaison de la probabilité de la
classe cible pour chacun. Les autres lanceurs `run_project_eval.py`,
`eval_diffusion_v3.py`, `eval_long_variants.py` et `eval_ldm_variants.py`
reproduisent les expériences intermédiaires.

| Essai final | FID ↓ | KID ↓ | Juge ↑ | Diversité | Génération / 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| VAE 200 | 103,05 | 0,0553 | 98,8 % | 0,076 | 0,03 s |
| GAN 300 | **88,81** | **0,0252** | 98,2 % | 0,112 | 0,01 s |
| DDPM 600 | 146,76 | 0,0744 | 94,2 % | 0,147 | 2,17 s |
| DDIM 600 (20 pas) | 266,87 | 0,2112 | 64,3 % | 0,139 | 0,38 s |
| LDM + VAE 200 (400 époques) | 96,88 | 0,0459 | **100,0 %** | 0,081 | 1,51 s |

Le GAN a le meilleur FID/KID ; le LDM obtient la plus forte précision de
conditionnement. DDIM à 20 pas perd beaucoup de qualité malgré un temps
d'inférence plus court. Les différences de KID d'une exécution à l'autre
proviennent des sous-ensembles échantillonnés pour cette métrique.
Temps d'entraînement enregistrés : VAE 200 = 33,62 s ; DDPM 600 = 121,59 s ;
LDM + VAE 200 = 58,79 s. Les autres temps sont stockés dans les checkpoints
correspondants (`train_time_sec`) ; DDIM réutilise le checkpoint DDPM.

## Test humain et limites

`prepare_blind_test_25.py` prépare 25 questions : 13 images du jeu de test
(jamais vues à l'entraînement), et 3 images pour chacun des quatre niveaux.
Les 25 PNG numérotés et le ZIP sont dans `outputs/blind_test_25/` ; la clé
`private_key.csv` est séparée et ne doit pas être montrée aux participants.
Le test demande de distinguer « image du jeu de données » et « image créée
par nos modèles », avec au moins 10 répondants.

- **Formulaire en ligne** : [Test à l'aveugle — visages cartoon](https://docs.google.com/forms/d/e/1FAIpQLSd75VcNoUlp5GvUPmsmE7EoxShVb_iXOzXIZOKvlOAPGRdHnw/viewform)
  (généré via `creer_formulaire_test_aveugle.gs` après import des PNG dans Google Drive).
- **Résultats recueillis (`N = 21` répondants)** : sur l'ensemble des images
  générées, **35,3 %** ont été jugées réelles (cible de 30 % atteinte), avec la
  répartition suivante par modèle :

| Modèle évalué (3 images) | Images jugées réelles |
| --- | ---: |
| GAN 300 | **50,8 %** |
| DDPM 600 | 34,9 % |
| VAE 200 | 28,6 % |
| LDM + VAE 200 | 27,0 % |

Le détail complet des réponses par image et de l'analyse humaine figure dans le
rapport joint au dépôt.

Les visages restent limités par la taille 32 × 32 et par 116 exemples par
classe ; les lunettes et les détails du visage sont souvent confondus. La
diversité de pixels ne prouve ni le réalisme ni l'absence de mode collapse.
Les variantes et leurs erreurs sont décrites dans `notes_erreurs.md` et dans
les fichiers produits sous `outputs/`.

## Déclaration d'usage des assistants IA

ChatGPT a aidé à écrire et corriger des scripts d'essai, à diagnostiquer
les sorties et à structurer l'évaluation et les documents. Les entraînements,
images et mesures indiqués ci-dessus ont été exécutés sur la machine du projet.
