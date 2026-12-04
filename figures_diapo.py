"""
Figures pour le diaporama SYS818 (sortie : figures/diapo/).

  fig_motifs_4classes.png        exemples des 4 classes (même générateur que le notebook)
  fig_angle_exemples.png         demi-droites de dataset2 avec leur angle
  fig_deux_points.png            une entrée de la tâche « propagation » (d = 6)
  fig_rencontre_mi_chemin.png    deux fronts qui avancent de c px/couche et se rencontrent
  fig_decomposition_filtre.png   un vrai filtre appris (model2) = isotrope + reste
  fig_propagation_pixel.png      un pixel à travers 8 couches : filtre symétrique vs antisymétrique
  fig_beta_init_vs_entraine.png  β moyen à l'initialisation vs après entraînement (2 tâches)

Utilisation : .venv312/bin/python figures_diapo.py
"""

import io
import json
import math
import zipfile
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import fft
from scipy.signal import correlate2d

SORTIE = Path("figures/diapo")
SORTIE.mkdir(parents=True, exist_ok=True)
ROUGE, BLEU, GRIS = "#d62728", "#1f77b4", "#555555"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})


def sauver(fig, nom):
    fig.savefig(SORTIE / nom)
    plt.close(fig)
    print("écrit :", SORTIE / nom)


# ---------------------------------------------------------------- A. motifs
def make_dataset(n=2000, size=32, seed=0, noise=0.1):
    """Copie exacte du générateur du notebook analyse_filtres_SYS818.ipynb."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    yy, xx = np.mgrid[:size, :size]
    for _ in range(n):
        c = rng.integers(0, 4); p = rng.integers(0, 6)
        if c == 0: img = ((yy + p) // 2 % 2)
        if c == 1: img = ((xx + p) // 2 % 2)
        if c == 2: img = (((yy + p) // 2 + (xx + p) // 2) % 2)
        if c == 3: img = (((yy + p) // 6 + (xx + p) // 6) % 2)
        X.append(img.astype("float32") + rng.normal(0, noise, (size, size))); y.append(c)
    return np.array(X), np.array(y)


def fig_motifs():
    classes = ["barres H", "barres V", "damier fin", "damier large"]
    X, y = make_dataset(200, seed=1)
    n_col = 3
    fig, ax = plt.subplots(n_col, 4, figsize=(8, 6.2))
    for c, nom in enumerate(classes):
        idx = np.where(y == c)[0][:n_col]
        for r, i in enumerate(idx):
            ax[r, c].imshow(X[i], cmap="gray", interpolation="nearest")
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[0, c].set_title(nom, fontweight="bold")
    fig.suptitle("Tâche « motifs » : 4 classes, images 32×32 + bruit gaussien", y=0.99)
    fig.tight_layout()
    sauver(fig, "fig_motifs_4classes.png")


# ---------------------------------------------------------------- B. angles
def fig_angles():
    m = json.load(open("dataset2/test/metadata.json", encoding="utf-8"))
    imgs = m["images"]
    # 6 images d'angles bien répartis
    cibles = [20, 80, 150, 210, 280, 330]
    choix = []
    for t in cibles:
        e = min(imgs, key=lambda e: abs((e.get("angle", math.degrees(math.atan2(e["sin"], e["cos"])) % 360) - t + 180) % 360 - 180))
        choix.append(e)
    fig, ax = plt.subplots(1, len(choix), figsize=(12, 2.6))
    for a, e in zip(ax, choix):
        a.imshow(Image.open(f"dataset2/test/{e['fichier']}"), cmap="gray", interpolation="nearest")
        ang = math.degrees(math.atan2(e["sin"], e["cos"])) % 360
        a.set_title(f"θ = {ang:.0f}°")
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Tâche « angle » : prédire (cos θ, sin θ) d'une demi-droite", y=1.04)
    sauver(fig, "fig_angle_exemples.png")


# ---------------------------------------------------------------- C. deux points
def fig_deux_points(d=6, ligne=15, x0=12, size=32):
    img = np.zeros((size, size)); img[ligne, x0] = img[ligne, x0 + d] = 1
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(img, cmap="gray", interpolation="nearest")
    ax.annotate("", xy=(x0 + d, ligne + 2.5), xytext=(x0, ligne + 2.5),
                arrowprops=dict(arrowstyle="<->", color=ROUGE, lw=2))
    ax.text(x0 + d / 2, ligne + 4.5, f"d = {d} px", color=ROUGE, ha="center", va="top", fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Tâche « propagation » : classer d ∈ {1, …, 10}")
    sauver(fig, "fig_deux_points.png")


# ---------------------------------------------------------------- D. rencontre à mi-chemin
def fig_rencontre(d=6, w=3, size=15):
    c = (w - 1) // 2
    L_star = math.ceil(d / (2 * c))
    Ls = list(range(0, L_star + 2))
    y0 = size // 2; xa = (size - d) // 2; xb = xa + d
    fig, ax = plt.subplots(1, len(Ls), figsize=(3.1 * len(Ls), 3.6))
    for a, L in zip(ax, Ls):
        r = L * c
        rgb = np.ones((size, size, 3))
        zone_a = np.zeros((size, size), bool); zone_b = np.zeros((size, size), bool)
        zone_a[max(0, y0 - r):y0 + r + 1, max(0, xa - r):xa + r + 1] = True
        zone_b[max(0, y0 - r):y0 + r + 1, max(0, xb - r):xb + r + 1] = True
        rgb[zone_a] = [0.70, 0.82, 0.95]
        rgb[zone_b] = [0.98, 0.75, 0.75]
        rgb[zone_a & zone_b] = [0.62, 0.40, 0.75]
        rgb[y0, xa] = rgb[y0, xb] = [0, 0, 0]
        a.imshow(rgb, interpolation="nearest")
        a.set_xticks(np.arange(-.5, size, 1), minor=True); a.set_yticks(np.arange(-.5, size, 1), minor=True)
        a.grid(which="minor", color="#dddddd", lw=0.5); a.tick_params(which="both", length=0)
        a.set_xticks([]); a.set_yticks([])
        rencontre = (zone_a & zone_b).any()
        titre = f"L = {L} couche{'s' if L > 1 else ''}"
        a.set_title(titre, color=ROUGE if rencontre and L == L_star else "black",
                    fontweight="bold" if L == L_star else "normal")
        if L == L_star:
            for s in a.spines.values():
                s.set_edgecolor(ROUGE); s.set_linewidth(3)
            a.text(size / 2 - .5, size - 0.8, "rencontre", color=ROUGE, ha="center", fontweight="bold")
    fig.suptitle(f"Chaque point étend sa zone d'influence de c = (w−1)/2 = {c} px par couche ; "
                 f"les zones se touchent après L* = ⌈d/(2c)⌉ = {L_star} couches  (d = {d}, w = {w})",
                 y=1.02, fontsize=12)
    sauver(fig, "fig_rencontre_mi_chemin.png")


# ---------------------------------------------------------------- E. décomposition d'un vrai filtre
def sym_antisym(F):
    """Même décomposition que getSymAntiSymTF (utils.py) : moyenne sur les 8 symétries
    du carré (miroirs + rotation 90°) = partie isotrope ; le reste = « anti »."""
    s = F + F[:, ::-1] + F[::-1, :] + F[::-1, ::-1]
    sym = (s + np.rot90(s)) / 8
    return sym, F - sym


def fig_decomposition():
    z = zipfile.ZipFile("model2.keras")
    W = np.array(h5py.File(io.BytesIO(z.read("model.weights.h5")))["layers/conv2d/vars/0"])[:, :, 0, :]
    betas = []
    for k in range(W.shape[-1]):
        _, a = sym_antisym(W[:, :, k])
        betas.append(np.linalg.norm(a) / np.linalg.norm(W[:, :, k]))
    betas = np.array(betas)
    # filtre dont β est le plus proche de la médiane : représentatif
    k = int(np.argmin(np.abs(betas - np.median(betas))))
    F = W[:, :, k]; S, A = sym_antisym(F)
    vmax = np.abs(F).max()
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.1), gridspec_kw=dict(wspace=0.45))
    titres = ["Filtre appris F", "Partie isotrope fₛ\n(diffuse)", "Reste fₐ = F − fₛ\n(déplace)"]
    for a, M, t in zip(ax, [F, S, A], titres):
        im = a.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for (i, j), v in np.ndenumerate(M):
            a.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=10,
                   color="white" if abs(v) > 0.6 * vmax else "black")
        a.set_title(t); a.set_xticks([]); a.set_yticks([])
    for a_g, a_d, sym in [(ax[0], ax[1], "="), (ax[1], ax[2], "+")]:
        x_g = a_g.get_position().x1; x_d = a_d.get_position().x0
        fig.text((x_g + x_d) / 2, 0.45, sym, fontsize=28, ha="center", va="center")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02); cb.set_label("poids (rouge > 0, bleu < 0)")
    fig.suptitle(f"Filtre n°{k} de la régression d'angle :  β = ‖fₐ‖ / ‖F‖ = {betas[k]:.2f}", y=1.03)
    sauver(fig, "fig_decomposition_filtre.png")
    print(f"   β des 8 filtres : {np.round(betas, 2)}  (moyenne {betas.mean():.2f})")


# ---------------------------------------------------------------- F. propagation d'un pixel
def fig_propagation(size=41, demi=10, couches=(0, 2, 4, 6, 8), w=3):
    """Même construction que measure_speed (propagation_sys818.py) : filtre défini dans la
    base DCT, t[0,0] = sqrt(1-β²) (somme), t[0,1] = β (gradient horizontal), conv + ReLU."""
    lignes = [(0.0, "β = 0\n(symétrique)"), (0.7, "β = 0,7\n(mixte)"), (1.0, "β = 1\n(antisymétrique)")]
    fig, ax = plt.subplots(len(lignes), len(couches), figsize=(2.3 * len(couches), 2.5 * len(lignes)))
    mid = size // 2
    for r, (beta, nom) in enumerate(lignes):
        t = np.zeros((w, w)); t[0, 0] = math.sqrt(1 - beta ** 2); t[0, 1] = beta
        f = fft.idctn(t, norm="ortho")
        x = np.zeros((size, size)); x[mid, mid] = 1.0
        etats = {0: x.copy()}
        for n in range(1, max(couches) + 1):
            x = np.maximum(correlate2d(x, f, mode="same"), 0)
            x = x / (x.max() + 1e-12)
            etats[n] = x.copy()
        for c_i, n in enumerate(couches):
            a = ax[r, c_i]; e = etats[n]
            xs = np.arange(size); cx = (e.sum(0) * xs).sum() / e.sum()
            e = e[mid - demi:mid + demi + 1, mid - demi:mid + demi + 1]; cx -= mid - demi; m0 = demi
            a.imshow(e, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            a.axvline(m0, color="white", lw=0.8, ls=":")
            if cx - m0 > 0.5:
                a.annotate("", xy=(cx, m0 + 6), xytext=(m0, m0 + 6),
                           arrowprops=dict(arrowstyle="->", color="cyan", lw=2))
                a.text((cx + m0) / 2, m0 + 8.3, f"+{cx - m0:.0f} px", color="cyan", ha="center", fontsize=10)
            a.plot(cx, m0, marker="x", color="cyan", ms=9, mew=2)
            a.set_xticks([]); a.set_yticks([])
            if r == 0: a.set_title(f"après {n} couche{'s' if n > 1 else ''}")
            if c_i == 0: a.set_ylabel(nom, fontsize=12)
    fig.suptitle("Un pixel traverse des convolutions 3×3 + ReLU  —  × = centre de masse, "
                 "pointillé = position de départ", y=1.0)
    fig.tight_layout()
    sauver(fig, "fig_propagation_pixel.png")


# ---------------------------------------------------------------- G. β init vs entraîné
def fig_beta():
    # valeurs : notebook analyse_filtres_SYS818.ipynb (cellule 10, graine 0)
    #           et figures/model2/beta_comparison.png (régression d'angle, 8 filtres)
    groupes = ["Motifs\ncouche 0", "Motifs\ncouche 1", "Motifs\ncouche 2", "Angle\ncouche 0"]
    init = [0.855, 0.824, 0.783, 0.78]
    entr = [0.863, 0.699, 0.617, 0.90]
    x = np.arange(len(groupes)); lw = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    b1 = ax.bar(x - lw / 2, init, lw, color="#c7c7c7", label="initialisation (non entraîné)")
    b2 = ax.bar(x + lw / 2, entr, lw, color=ROUGE, label="après entraînement")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}".replace(".", ","),
                ha="center", fontsize=10)
    ax.axvline(2.5, color=GRIS, lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(groupes)
    ax.set_ylim(0, 1.05); ax.set_ylabel("β moyen  (part antisymétrique)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax.set_title("La classification réduit β en profondeur ; la régression d'angle l'augmente")
    sauver(fig, "fig_beta_init_vs_entraine.png")


if __name__ == "__main__":
    fig_motifs()
    fig_angles()
    fig_deux_points()
    fig_rencontre()
    fig_decomposition()
    fig_propagation()
    fig_beta()
