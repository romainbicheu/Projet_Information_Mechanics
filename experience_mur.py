"""
Expérience du MUR — test causal de la « rencontre à mi-chemin » (slide 9)

Question : le réseau mesure-t-il la distance d entre deux points PARCE QUE leurs
informations se rejoignent quelque part dans les cartes d'activation ?

Réseau (identique à propagation_sys818.py, section 3) :
    image 32x32 (deux points sur une même ligne, distance d ∈ {1..10})
    -> L x [Conv2D(16, w x w, padding="same") + ReLU]
    -> GlobalMaxPooling2D  (efface les positions)
    -> Dense(11)           (classe = d)

Le réseau est entraîné NORMALEMENT (sans mur). Au test seulement, on applique un
« mur » : on met à zéro les activations d'une bande verticale de colonnes, après
CHAQUE couche de convolution. Rien ne peut traverser la bande.
  - largeur du mur = c = (w-1)/2 colonnes : un neurone voit au plus c colonnes de
    chaque côté, donc une bande de c colonnes nulles suffit à couper le passage.

Trois conditions évaluées sur les MÊMES images de test :
  sans mur      référence
  mur milieu    bande placée ENTRE les deux points -> coupe le chemin
  mur témoin    même bande, à la même distance du point le plus proche, mais à
                L'EXTÉRIEUR du segment -> même perturbation, chemin intact

Prédiction : mur milieu -> précision qui s'effondre ; mur témoin -> inchangée.
Seules les images où les deux murs tiennent dans l'image (et entre les points pour
le mur milieu) sont utilisées, pour comparer exactement les mêmes images.

Sorties dans resultats_mur/ :
  resultats.json            précision par d et par condition, prédiction dominante avec le mur
  precision_par_distance.png  précision vs d pour les 3 conditions (une courbe par condition)
  confusion_mur_milieu_w{w}.png  classe prédite vs vraie distance quand le chemin est coupé
  exemple_d{d}_w{w}.png         entrée + cartes d'activation couche par couche pour les 3 conditions

Utilisation :
  .venv312/bin/python experience_mur.py                     # w = 3, 1 graine
  .venv312/bin/python experience_mur.py --noyaux 3 5 7 --graines 3
  .venv312/bin/python experience_mur.py --epochs 2          # essai rapide
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------- Paramètres (mêmes valeurs que propagation_sys818.py) ----------------
SIZE, DMAX = 32, 10
D = np.arange(1, DMAX + 1)
N_TRAIN, N_TEST = 12000, 3000
CANAUX = 16
EPOCHS = 20
BATCH = 64
SORTIE = Path("resultats_mur")
CONDITIONS = ["sans mur", "mur témoin", "mur milieu"]
COULEURS = {"sans mur": "#555555", "mur témoin": "#1f77b4", "mur milieu": "#d62728"}


# ---------------- Données ----------------
def make_two_points(n, seed=0):
    """Copie de propagation_sys818.py, qui renvoie en plus la ligne et la colonne du point gauche."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, SIZE, SIZE, 1), np.float32)
    y = np.zeros(n, np.int64); r_ = np.zeros(n, np.int64); x0_ = np.zeros(n, np.int64)
    for i in range(n):
        d = int(rng.choice(D)); r = rng.integers(0, SIZE); x0 = rng.integers(0, SIZE - d)
        X[i, r, x0, 0] = 1.; X[i, r, x0 + d, 0] = 1.
        y[i], r_[i], x0_[i] = d, r, x0
    return X, y, r_, x0_


def colonnes_murs(x0, d, c):
    """Colonnes du mur milieu et du mur témoin (ou None si impossible).
    Mur milieu : c colonnes centrées strictement entre les deux points.
    Mur témoin : c colonnes à l'extérieur, à la même distance du point le plus proche."""
    libres = d - 1                       # colonnes strictement entre les points
    if libres < c:
        return None, None
    debut = x0 + 1 + (libres - c) // 2
    milieu = list(range(debut, debut + c))
    ecart = debut - x0                   # distance point gauche -> mur milieu
    droite = list(range(x0 + d + ecart, x0 + d + ecart + c))
    gauche = list(range(x0 - ecart - c + 1, x0 - ecart + 1))
    if droite[-1] < SIZE:
        temoin = droite
    elif gauche[0] >= 0:
        temoin = gauche
    else:
        temoin = None
    return milieu, temoin


def masques(y, x0, c):
    """Masques (N, 32, 32, 1) pour chaque condition + indices des images utilisables."""
    n = len(y)
    M = {k: np.ones((n, SIZE, SIZE, 1), np.float32) for k in CONDITIONS}
    ok = np.zeros(n, bool)
    for i in range(n):
        milieu, temoin = colonnes_murs(int(x0[i]), int(y[i]), c)
        if milieu is None or temoin is None:
            continue
        ok[i] = True
        M["mur milieu"][i, :, milieu, 0] = 0.
        M["mur témoin"][i, :, temoin, 0] = 0.
    return M, ok


# ---------------- Réseau ----------------
class Mur(layers.Layer):
    """Multiplie les activations par un masque 0/1 (même masque pour tous les canaux)."""
    def call(self, x, m):
        return x * m


def build_dist_net(L, w):
    img = keras.Input((SIZE, SIZE, 1), name="image")
    mur = keras.Input((SIZE, SIZE, 1), name="mur")
    x = img
    cartes = []
    for k in range(L):
        x = layers.Conv2D(CANAUX, w, padding="same", activation="relu", name=f"conv{k}")(x)
        x = Mur(name=f"mur{k}")(x, mur)
        cartes.append(x)
    x = layers.GlobalMaxPooling2D()(x)
    out = layers.Dense(DMAX + 1, name="logits")(x)
    return keras.Model([img, mur], out), keras.Model([img, mur], cartes)


def precision_par_d(pred, y):
    return {int(d): float((pred[y == d] == d).mean()) if (y == d).any() else None for d in D}


# ---------------- Figures ----------------
def fig_precision(res, chemin):
    ws = sorted(res, key=int)
    fig, axes = plt.subplots(1, len(ws), figsize=(5.5 * len(ws), 4), squeeze=False)
    for ax, w in zip(axes[0], ws):
        r = res[w]
        for cond in CONDITIONS:
            ds = [int(d) for d, v in r["precision"][cond].items() if v is not None]
            acc = [100 * r["precision"][cond][str(d)] for d in ds]
            ax.plot(ds, acc, "o-", color=COULEURS[cond], label=cond, lw=2)
        ax.axhline(100 / DMAX, color="k", ls=":", lw=1, label="hasard (10 %)")
        ax.set_ylim(-5, 105); ax.set_xticks(D)
        ax.set_xlabel("distance d (pixels)"); ax.set_ylabel("précision (%)")
        ax.set_title(f"w = {w}, L = {r['L']} couches, mur de {r['c']} colonne(s)")
        ax.grid(alpha=.3)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(chemin, dpi=200); plt.close(fig)


def fig_confusion(y, pred, w, chemin):
    ds = np.unique(y)
    C = np.zeros((len(ds), DMAX + 1))
    for a, d in enumerate(ds):
        p = pred[y == d]
        for k in range(DMAX + 1):
            C[a, k] = (p == k).mean()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(100 * C, cmap="Reds", vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(ds))); ax.set_yticklabels(ds)
    ax.set_xticks(range(DMAX + 1))
    ax.set_xlabel("distance prédite"); ax.set_ylabel("vraie distance d")
    ax.set_title(f"Mur au milieu (w = {w}) : que prédit le réseau ?")
    fig.colorbar(im, label="% des images")
    fig.tight_layout(); fig.savefig(chemin, dpi=200); plt.close(fig)


def fig_exemple(modele, cartes_m, X, y, x0, r, M, d_ex, w, chemin):
    idx = np.where((y == d_ex) & (np.abs(x0 + d_ex / 2 - SIZE / 2) <= 3))[0]
    if len(idx) == 0:
        return
    i = idx[0]
    lignes = []
    for cond in CONDITIONS:
        m = M[cond][i:i + 1]
        cartes = cartes_m.predict([X[i:i + 1], m], verbose=0)
        logits = modele.predict([X[i:i + 1], m], verbose=0)[0]
        p = tf.nn.softmax(logits).numpy()
        lignes.append((cond, m[0, :, :, 0], [c[0].max(-1) for c in cartes], int(p.argmax()), float(p.max())))
    L = len(lignes[0][2])
    # recadrage autour de la ligne des points
    r0 = int(np.clip(r[i] - 6, 0, SIZE - 13)); sl = slice(r0, r0 + 13)
    fig, ax = plt.subplots(len(CONDITIONS), L + 1, figsize=(2.2 * (L + 1), 1.6 * len(CONDITIONS) + 0.6))
    for a, (cond, m, cartes, pred, prob) in enumerate(lignes):
        rgb = np.stack([X[i, :, :, 0]] * 3, -1)
        rgb[m == 0] = [0.85, 0.2, 0.2] if cond == "mur milieu" else [0.3, 0.5, 0.9]
        ax[a, 0].imshow(rgb[sl], interpolation="nearest")
        ax[a, 0].set_ylabel(cond, color=COULEURS[cond], fontweight="bold")
        for k, carte in enumerate(cartes):
            ax[a, k + 1].imshow(carte[sl], cmap="magma", interpolation="nearest")
            if a == 0:
                ax[a, k + 1].set_title(f"couche {k + 1}", fontsize=9)
        ok = "✓" if pred == d_ex else "✗"
        ax[a, L].set_xlabel(f"prédit d = {pred} ({100 * prob:.0f} %) {ok}",
                            color="green" if pred == d_ex else "red", fontsize=9)
        for b in ax[a]:
            b.set_xticks([]); b.set_yticks([])
    ax[0, 0].set_title("entrée + mur", fontsize=9)
    fig.suptitle(f"d = {d_ex}, w = {w} : activation max sur les canaux, couche par couche", y=1.0)
    fig.tight_layout(); fig.savefig(chemin, dpi=200); plt.close(fig)


# ---------------- Programme principal ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noyaux", type=int, nargs="+", default=[3])
    ap.add_argument("--profondeur", type=int, default=None,
                    help="L ; par défaut ⌈DMAX/(2c)⌉ + 1, assez pour toutes les distances")
    ap.add_argument("--graines", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--exemple", type=int, default=6, help="d de la figure d'exemple")
    args = ap.parse_args()

    SORTIE.mkdir(exist_ok=True)
    Xtr, ytr, _, _ = make_two_points(N_TRAIN, seed=0)
    Xte, yte, rte, x0te = make_two_points(N_TEST, seed=1)
    ones_tr = np.ones_like(Xtr)

    res = {}
    for w in args.noyaux:
        c = (w - 1) // 2
        L = args.profondeur or math.ceil(DMAX / (2 * c)) + 1
        M, ok = masques(yte, x0te, c)
        Xo, yo, x0o, ro = Xte[ok], yte[ok], x0te[ok], rte[ok]
        Mo = {k: v[ok] for k, v in M.items()}
        print(f"\n=== w = {w} (c = {c}), L = {L} : {ok.sum()} images de test utilisables, "
              f"d ∈ {sorted(set(yo.tolist()))}")

        preds = {k: [] for k in CONDITIONS}
        for g in range(args.graines):
            tf.keras.utils.set_random_seed(g)
            modele, cartes_m = build_dist_net(L, w)
            modele.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True))
            modele.fit([Xtr, ones_tr], ytr, epochs=args.epochs, batch_size=BATCH, verbose=0)
            for cond in CONDITIONS:
                p = modele.predict([Xo, Mo[cond]], batch_size=256, verbose=0).argmax(1)
                preds[cond].append(p)
                print(f"  graine {g} | {cond:10s} : précision = {100 * (p == yo).mean():5.1f} %")
            if g == 0:
                fig_exemple(modele, cartes_m, Xo, yo, x0o, ro, Mo, args.exemple, w,
                            SORTIE / f"exemple_d{args.exemple}_w{w}.png")
                fig_confusion(yo, preds["mur milieu"][0], w, SORTIE / f"confusion_mur_milieu_w{w}.png")

        r = {"L": L, "c": c, "n_images": int(ok.sum()), "graines": args.graines,
             "epochs": args.epochs, "precision": {}, "precision_moyenne": {}, "ecart_type": {}}
        for cond in CONDITIONS:
            par_graine = [precision_par_d(p, yo) for p in preds[cond]]
            r["precision"][cond] = {str(d): (float(np.mean([pg[int(d)] for pg in par_graine]))
                                             if par_graine[0][int(d)] is not None else None) for d in D}
            moy = [(p == yo).mean() for p in preds[cond]]
            r["precision_moyenne"][cond] = float(np.mean(moy))
            r["ecart_type"][cond] = float(np.std(moy))
        p_mur = np.concatenate(preds["mur milieu"])
        valeurs, comptes = np.unique(p_mur, return_counts=True)
        r["prediction_dominante_mur_milieu"] = {"classe": int(valeurs[comptes.argmax()]),
                                               "part": float(comptes.max() / len(p_mur))}
        res[str(w)] = r
        print(f"  -> avec le mur au milieu, le réseau prédit surtout d = "
              f"{r['prediction_dominante_mur_milieu']['classe']} "
              f"({100 * r['prediction_dominante_mur_milieu']['part']:.0f} % des cas)")

    json.dump(res, open(SORTIE / "resultats.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    fig_precision(res, SORTIE / "precision_par_distance.png")
    print(f"\nRésultats écrits dans {SORTIE}/")


if __name__ == "__main__":
    main()
