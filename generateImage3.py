"""
Jeu de données de RÉGRESSION — distance entre deux points (images 32x32)

Chaque image est blanche avec exactement deux pixels noirs (points de 1 pixel),
séparés d'au moins D_MIN pixels. La cible est la distance euclidienne entre eux.

Diversité :
  - distance répartie ~uniformément dans [D_MIN, D_MAX]
    (si on tirait les deux positions au hasard, les grandes distances seraient rares)
  - direction quelconque
  - position aléatoire dans l'image

Comme les points sont sur des pixels entiers, la distance vaut sqrt(dx² + dy²)
avec dx, dy entiers : elle ne prend que certaines valeurs (15, 15.03, 15.13, ...).

Sortie :
  dataset3/
    train/  images/00000.png, ...   metadata.json
    val/    images/00000.png, ...   metadata.json
    test/   images/00000.png, ...   metadata.json
    apercu.png

Utilisation :
  python generer_distances.py
  python generer_distances.py --n 10000 --split 60 20 20 --dmin 15 --dmax 34
"""

import argparse
import bisect
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

# ---------------- Paramètres ----------------
TAILLE = 32
N_IMAGES = 6000
D_MIN, D_MAX = 15.0, 34.0     # distance entre les deux pixels
MARGE = 0                     # nb de pixels interdits au bord (0 = le bord est autorisé)
FOND, POINT = 255, 0          # fond blanc, points noirs

SPLITS = ["train", "val", "test"]
PROPORTIONS = [70, 10, 20]
DOSSIER = Path("dataset3")
GRAINE = 0


# ---------------- Décalages possibles ----------------
def decalages_par_distance(d_min, d_max):
    """Tous les décalages entiers (dx, dy) entre deux pixels de l'image dont la
    distance est dans [d_min, d_max], regroupés par distance.
    Renvoie (liste triée des distances, {distance: [(dx, dy), ...]})."""
    utile = TAILLE - 1 - 2 * MARGE
    groupes = defaultdict(list)
    for dx in range(-utile, utile + 1):
        for dy in range(-utile, utile + 1):
            d = math.hypot(dx, dy)
            if d_min <= d <= d_max:
                groupes[d].append((dx, dy))
    if not groupes:
        raise ValueError(f"Aucune paire de pixels à une distance dans [{d_min}, {d_max}]")
    return sorted(groupes), groupes


# ---------------- Tirage d'un exemple ----------------
def tirer_points(rng, distances, groupes, d_min, d_max):
    """1) tire une distance cible uniforme, 2) prend la distance réalisable la plus proche,
    3) tire un décalage (dx, dy) ayant cette distance, 4) tire une position valide."""
    cible = rng.uniform(d_min, d_max)
    k = bisect.bisect_left(distances, cible)
    voisins = [distances[i] for i in (k - 1, k) if 0 <= i < len(distances)]
    d = min(voisins, key=lambda v: abs(v - cible))
    dx, dy = rng.choice(groupes[d])

    lo, hi = MARGE, TAILLE - 1 - MARGE
    # p1 dans [lo, hi] et p2 = p1 + (dx, dy) aussi dans [lo, hi]
    x1 = rng.randint(max(lo, lo - dx), min(hi, hi - dx))
    y1 = rng.randint(max(lo, lo - dy), min(hi, hi - dy))
    x2, y2 = x1 + dx, y1 + dy
    # Ordre fixe : p1 = le point le plus à gauche (puis le plus haut)
    if (x2, y2) < (x1, y1):
        x1, y1, x2, y2 = x2, y2, x1, y1
    return (x1, y1), (x2, y2)


def creer_exemple(rng, distances, groupes, d_min, d_max):
    p1, p2 = tirer_points(rng, distances, groupes, d_min, d_max)
    img = Image.new("L", (TAILLE, TAILLE), FOND)
    img.putpixel(p1, POINT)
    img.putpixel(p2, POINT)
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    infos = {
        "distance": round(math.hypot(dx, dy), 4),
        "dx": dx,
        "dy": dy,
        "p1": list(p1),
        "p2": list(p2),
    }
    return img, infos


# ---------------- Génération ----------------
def tailles_split(n, proportions):
    total = sum(proportions)
    tailles = [int(n * p / total) for p in proportions]
    tailles[0] += n - sum(tailles)
    return tailles


def generer(n, proportions, d_min, d_max):
    if len(proportions) != len(SPLITS):
        raise ValueError(f"Il faut {len(SPLITS)} proportions (train, val, test)")
    distances, groupes = decalages_par_distance(d_min, d_max)
    rng = random.Random(GRAINE)
    if DOSSIER.exists():
        shutil.rmtree(DOSSIER)

    for s, n_split in zip(SPLITS, tailles_split(n, proportions)):
        dossier_split = DOSSIER / s
        (dossier_split / "images").mkdir(parents=True)
        exemples = []
        for i in range(n_split):
            img, infos = creer_exemple(rng, distances, groupes, d_min, d_max)
            fichier = f"images/{i:05d}.png"
            img.save(dossier_split / fichier)
            exemples.append({"fichier": fichier, **infos})

        metadata = {
            "description": "Régression de la distance entre deux points de 1 pixel",
            "split": s,
            "convention": "coordonnées (x, y) entières en pixels, origine en haut à gauche, "
                          "distance euclidienne sqrt(dx² + dy²)",
            "taille": TAILLE,
            "n_images": n_split,
            "parametres": {
                "distance": [d_min, d_max],
                "marge": MARGE,
                "fond": FOND,
                "point": POINT,
                "graine": GRAINE,
            },
            "images": exemples,
        }
        with open(dossier_split / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"{s:>5} : {n_split:5d} images  ->  {dossier_split}/")


# ---------------- Aperçu ----------------
def apercu(d_min, d_max, n_col=8, n_lig=3, zoom=4, marge=4, graine=1):
    """Chaque colonne correspond à une tranche de distance croissante (de gauche à droite)."""
    rng = random.Random(graine)
    cote = TAILLE * zoom
    W = n_col * (cote + marge) + marge
    H = n_lig * (cote + marge) + marge
    mosaique = Image.new("L", (W, H), 128)
    pas = (d_max - d_min) / n_col
    for col in range(n_col):
        a, b = d_min + col * pas, d_min + (col + 1) * pas
        distances, groupes = decalages_par_distance(a, b)
        for lig in range(n_lig):
            img, _ = creer_exemple(rng, distances, groupes, a, b)
            img = img.resize((cote, cote), Image.NEAREST)
            mosaique.paste(img, (marge + col * (cote + marge), marge + lig * (cote + marge)))
    mosaique.save(DOSSIER / "apercu.png")
    print(f"Aperçu : {DOSSIER / 'apercu.png'}  (distance croissante de gauche à droite)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jeu de régression : distance entre deux points")
    parser.add_argument("--n", type=int, default=N_IMAGES, help="nombre total d'images")
    parser.add_argument("--split", type=float, nargs=3, default=PROPORTIONS,
                        metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--dmin", type=float, default=D_MIN, help="distance minimale (px)")
    parser.add_argument("--dmax", type=float, default=D_MAX, help="distance maximale (px)")
    args = parser.parse_args()
    generer(args.n, args.split, args.dmin, args.dmax)
    apercu(args.dmin, args.dmax)