"""
Expérience « distance de propagation » — dataset3 (distance entre deux points de 1 pixel)

Question : combien de couches faut-il pour qu'un CNN relie deux points séparés de d pixels,
et le réseau y arrive-t-il par DIFFUSION (filtres symétriques, mode Σ, rayon ∝ √L)
ou par TRANSLATION (filtres antisymétriques, mode gradient, rayon ∝ L) ?

Pour chaque profondeur L, largeur de noyau w, contrainte et initialisation, on entraîne
plusieurs fois (graines différentes) un CNN qui a UN SEUL filtre par couche :

    entrée 32x32x1 (points = 1, fond = 0)
    -> bordure de 0 autour de l'image (une seule fois)
    -> L x [Conv2D(1 filtre, w x w, "valid") + BatchNorm + LeakyReLU]   (pas de pooling)
    -> 2 convolutions 1x1 (traitement pixel par pixel, aucune propagation spatiale)
    -> moyenne globale + max global
    -> petit MLP -> distance

La tête ne voit jamais les positions : le réseau ne peut connaître la distance que si
l'information des deux points s'est rejointe dans les cartes.
Champ récepteur théorique (vitesse max c = (w-1)/2 px/couche) : il faut L >= d / (w-1).

Options :
  --init        aleatoire (défaut, He normal) | diffusion (moyenne + bruit)
  --contraintes libre (défaut) | symetrique (fa = 0 : diffusion seule)
                | antisymetrique (fs = 0 : gradient seul)
  --graines     nombre d'entraînements par configuration ; on RETIENT celui qui a la
                meilleure erreur de VALIDATION (le test ne sert jamais à choisir)

Sorties dans resultats_profondeur/ :
  modeles/              tous les modèles entraînés (.keras)
  historiques/          courbes loss / MAE de chaque entraînement
  filtres/, cartes/     pour le modèle retenu de chaque configuration
  demo/                 une figure par image de référence : une ligne par profondeur,
                        cartes couche par couche + prédiction ✓/✗
  bilan_mae.png         erreur sur le test vs profondeur (médiane des graines + min-max)
  bilan_heatmap_*.png   erreur par tranche de distance x profondeur + droite L = d/(w-1)
  bilan_seuil.png       L*(d) : profondeur nécessaire vs distance, ajustements L∝d et L∝d²
  bilan_champ_recepteur.png  rayon effectif (95 % de l'énergie) et déplacement du centre
                        de masse de la réponse à UN point, couche par couche
  bilan_beta.png        β = ||fa|| / ||F|| avant / après entraînement
  bilan_references.png  distance prédite pour chaque image de référence vs profondeur
  resultats.json        tous les chiffres

Utilisation :
  python experience_profondeur.py
  python experience_profondeur.py --profondeurs 2 6 10 14 18 --noyaux 3 --graines 2
  python experience_profondeur.py --contraintes libre symetrique      # expérience de contrôle
  python experience_profondeur.py --init diffusion                    # comparer les initialisations
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------- Paramètres ----------------
DOSSIER_DATA = "dataset3"
SORTIE = Path("resultats_profondeur")
PROFONDEURS = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
NOYAUX = [3, 5]              # largeur w des filtres ; vitesse max c = (w-1)/2 px par couche
CONTRAINTES = ["libre"]      # libre | symetrique | antisymetrique
INITS = ["aleatoire"]        # aleatoire | diffusion
N_GRAINES = 3                # entraînements par configuration
EPOCHS = 80                  # maximum ; l'early stopping arrête avant
PATIENCE = 15
BATCH_SIZE = 32
LR = 1e-3
CLIPNORM = 1.0               # écrêtage du gradient : évite les divergences des réseaux profonds
LEAKY = 0.1
TOLERANCE_PX = 1.0           # « précision » = % des prédictions à ±1 px
SEUIL_MAE_PX = 1.0           # une tranche de distance est « résolue » si son erreur moyenne < 1 px
PENTE_MIN = 0.8              # ... et si le modèle y distingue les distances (pente locale > 0,8)
DISTANCES_EXEMPLES = [8, 16, 28]       # images du test montrées dans les cartes
DISTANCES_REF = [8, 12, 26, 30]        # images de démo, loin de la distance moyenne (~19 px) :
                                       # un modèle qui prédit la moyenne ne les réussit pas par hasard
                                       # (31 px max : les deux points sont sur la même ligne)
GRAINE = 0


# ---------------- Données ----------------
def charger(split, dossier=DOSSIER_DATA):
    m = json.load(open(f"{dossier}/{split}/metadata.json", encoding="utf-8"))
    X = np.stack([np.array(Image.open(f"{dossier}/{split}/{e['fichier']}"))
                  for e in m["images"]])[..., None] / 255.0
    X = (1.0 - X).astype("float32")          # inversion : points = 1, fond = 0
    d = np.array([e["distance"] for e in m["images"]], dtype="float32")
    pts = np.array([e["p1"] + e["p2"] for e in m["images"]])   # x1, y1, x2, y2
    return X, d, pts, m["parametres"]["distance"]


def images_reference(distances, taille=32):
    """Deux points de 1 px sur la ligne du milieu, centrés, à distance exacte d."""
    X, pts = [], []
    for d in distances:
        d = int(d)
        if not 1 <= d <= taille - 1:
            raise ValueError(f"Référence d = {d} px impossible sur une ligne de {taille} px "
                             f"(maximum {taille - 1})")
        x1 = (taille - 1 - d) // 2
        y = taille // 2
        img = np.zeros((taille, taille, 1), dtype="float32")
        img[y, x1, 0] = img[y, x1 + d, 0] = 1.0
        X.append(img)
        pts.append([x1, y, x1 + d, y])
    return np.stack(X), np.array(pts), np.array(distances, dtype="float32")


# ---------------- Contraintes et initialisation des filtres ----------------
def projeter(w, contrainte):
    """Garde la partie symétrique (fs = (F + F tourné de 180°)/2), la partie
    antisymétrique (fa = (F - F tourné)/2), ou le filtre entier."""
    if contrainte == "libre":
        return w
    r = tf.reverse(w, axis=[0, 1])           # rotation de 180° du noyau
    return (w + r) / 2 if contrainte == "symetrique" else (w - r) / 2


@keras.utils.register_keras_serializable(package="experience")
class Symetrie(keras.constraints.Constraint):
    """Après chaque pas d'optimisation, le noyau est reprojeté sur sa partie
    symétrique ou antisymétrique : la contrainte est donc respectée à tout moment."""
    def __init__(self, contrainte="symetrique"):
        self.contrainte = contrainte

    def __call__(self, w):
        return projeter(w, self.contrainte)

    def get_config(self):
        return {"contrainte": self.contrainte}


@keras.utils.register_keras_serializable(package="experience")
class InitNoyau(keras.initializers.Initializer):
    """aleatoire : He normal (initialisation standard, aucune préférence de forme) ;
    diffusion : moyenne 1/w² + 10 % de bruit (mode Σ pur).
    Le résultat est projeté pour respecter la contrainte dès le départ."""
    def __init__(self, type_init="aleatoire", contrainte="libre"):
        self.type_init = type_init
        self.contrainte = contrainte

    def __call__(self, shape, dtype=None, **kwargs):
        kh, kw, cin = shape[0], shape[1], shape[2]
        if self.type_init == "diffusion":
            base = tf.ones(shape, dtype=dtype) / (kh * kw)
            w = base * (1.0 + 0.1 * tf.random.normal(shape, dtype=dtype))
        else:
            w = tf.random.normal(shape, stddev=math.sqrt(2.0 / (kh * kw * cin)), dtype=dtype)
        return projeter(w, self.contrainte)

    def get_config(self):
        return {"type_init": self.type_init, "contrainte": self.contrainte}


# ---------------- Modèle ----------------
def create_model(profondeur, noyau, pad, contrainte="libre", type_init="aleatoire"):
    inp = keras.Input(shape=(32, 32, 1), name="image")
    # Bordure de 0 (= le fond) ajoutée UNE fois ; ensuite convolutions "valid" :
    # aucun bord artificiel dans le réseau, donc aucun indice de position parasite.
    x = layers.ZeroPadding2D(pad, name="bordure")(inp)
    for i in range(profondeur):
        x = layers.Conv2D(
            1, (noyau, noyau), padding="valid", use_bias=False,
            kernel_initializer=InitNoyau(type_init, contrainte),
            kernel_constraint=None if contrainte == "libre" else Symetrie(contrainte),
            name=f"conv{i}")(x)
        # BatchNorm (1 canal) : garde la carte à une échelle utilisable à chaque couche
        # (sinon le signal des points s'éteint ou explose en profondeur) ; son décalage
        # appris sert de seuil. Opération pixel par pixel : ne propage rien.
        x = layers.BatchNormalization(momentum=0.9, name=f"bn{i}")(x)
        x = layers.LeakyReLU(negative_slope=LEAKY, name=f"act{i}")(x)
    # Tête de lecture : convolutions 1x1 = petit MLP appliqué à chaque pixel séparément
    h = layers.Conv2D(16, (1, 1), activation="relu", name="lecture1x1_a")(x)
    h = layers.Conv2D(16, (1, 1), activation="relu", name="lecture1x1_b")(h)
    moy = layers.GlobalAveragePooling2D(name="moyenne")(h)
    mx = layers.GlobalMaxPooling2D(name="max")(h)
    h = layers.Concatenate(name="stats")([moy, mx])
    h = layers.Dense(32, activation="relu", name="mlp")(h)
    out = layers.Dense(1, name="distance")(h)
    return keras.Model(inp, out)


def modele_cartes(model, profondeur):
    """Modèle auxiliaire (mêmes poids) qui renvoie la carte après chaque couche."""
    sorties = [model.get_layer(f"act{i}").output for i in range(profondeur)]
    return keras.Model(model.input, sorties)


# ---------------- Analyse des filtres ----------------
def noyaux(model, profondeur):
    return [model.get_layer(f"conv{i}").get_weights()[0][:, :, 0, 0] for i in range(profondeur)]


def beta(F):
    """β = ||fa|| / ||F|| avec fa = (F - F tourné de 180°) / 2."""
    fa = (F - np.rot90(F, 2)) / 2
    n = np.linalg.norm(F)
    return float(np.linalg.norm(fa) / n) if n > 0 else 0.0


# ---------------- Champ récepteur effectif ----------------
def reponse_impulsionnelle(model, profondeur, noyau):
    """Fait passer UN point au centre d'une grande image vide dans les couches de convolution
    du modèle entraîné (mêmes poids), et mesure à chaque couche :
      - r95 : demi-côté du carré centré sur le point qui contient 95 % de l'énergie de la
        carte (énergie = carte²)
      - deplacement : distance entre le centre de masse de cette énergie et le point
        (0 pour une diffusion pure ; > 0 si les filtres déplacent l'information)
    L'image est assez grande (4·L·c + 1 px) pour que la réponse ne soit jamais coupée."""
    c = (noyau - 1) // 2
    S = 4 * profondeur * c + 1
    inp = keras.Input(shape=(S, S, 1))
    x, sorties = inp, []
    for i in range(profondeur):
        x = model.get_layer(f"conv{i}")(x)
        x = model.get_layer(f"bn{i}")(x)
        x = model.get_layer(f"act{i}")(x)
        sorties.append(x)
    m = keras.Model(inp, sorties)
    img = np.zeros((1, S, S, 1), dtype="float32")
    img[0, S // 2, S // 2, 0] = 1.0
    rep = m.predict(img, verbose=0)
    fond = m.predict(np.zeros_like(img), verbose=0)
    if profondeur == 1:
        rep, fond = [rep], [fond]
    res = []
    for a, f in zip(rep, fond):
        e = ((a - f)[0, :, :, 0]) ** 2
        n = e.shape[0]
        centre = (n - 1) / 2                    # les convolutions "valid" rognent symétriquement
        yy, xx = np.mgrid[0:n, 0:n]
        # Distance de Tchebychev max(|dx|, |dy|) : la zone atteignable après l couches est
        # un CARRÉ de demi-côté c·l, donc ce rayon ne peut jamais dépasser c·l.
        dist = np.maximum(np.abs(xx - centre), np.abs(yy - centre)).ravel()
        total = e.sum()
        if total <= 0:
            res.append({"r95": float("nan"), "deplacement": float("nan")})
            continue
        ordre = np.argsort(dist)
        cumul = np.cumsum(e.ravel()[ordre]) / total
        r95 = float(dist[ordre][min(np.searchsorted(cumul, 0.95), len(cumul) - 1)])
        cx = (e * xx).sum() / total - centre
        cy = (e * yy).sum() / total - centre
        res.append({"r95": r95, "deplacement": float(np.hypot(cx, cy))})
    return res


# ---------------- Figures d'un modèle ----------------
def calc_cartes(model, profondeur, noyau, pad, X):
    """Pour chaque couche : {"cartes": (N, s, s), "offset": o}. La réponse au fond (image
    vide) est retirée : il ne reste que ce qui vient des points. `offset` = coordonnée,
    dans l'image 32x32 d'origine, du pixel (0, 0) de la carte."""
    m = modele_cartes(model, profondeur)
    cartes = m.predict(X, verbose=0)
    fond = m.predict(np.zeros((1,) + X.shape[1:], dtype="float32"), verbose=0)
    if profondeur == 1:
        cartes, fond = [cartes], [fond]
    return [{"cartes": c[:, :, :, 0] - f[:, :, :, 0],
             "offset": (l + 1) * (noyau - 1) / 2 - pad}
            for l, (c, f) in enumerate(zip(cartes, fond))]


def dessiner_carte(ax, img, pts, rayon=None, log=True, offset=0.0):
    """|carte| / max (échelle log de 1/1000 du max au max), replacée dans le repère 32x32.
    Cercles cyan = les points ; carrés pointillés = zone atteignable depuis chaque point."""
    a = np.abs(img)
    a = a / (a.max() or 1.0)
    s = a.shape[0]
    ext = [offset - 0.5, offset + s - 0.5, offset + s - 0.5, offset - 0.5]
    if log:
        ax.imshow(np.log10(a + 1e-3), cmap="inferno", vmin=-3, vmax=0, extent=ext)
    else:
        ax.imshow(a, cmap="inferno", vmin=0, vmax=1, extent=ext)
    x1, y1, x2, y2 = pts
    ax.scatter([x1, x2], [y1, y2], s=12, facecolors="none", edgecolors="cyan", lw=0.8)
    if rayon:
        for (x, y) in ((x1, y1), (x2, y2)):
            ax.add_patch(plt.Rectangle((x - rayon - 0.5, y - rayon - 0.5), 2 * rayon + 1,
                                       2 * rayon + 1, fill=False, ec="cyan", lw=0.5, ls=":"))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-0.5, 31.5); ax.set_ylim(31.5, -0.5)


def plot_filtres_modele(model, profondeur, noyau, titre, chemin):
    ks = noyaux(model, profondeur)
    n_col = min(profondeur, 10)
    n_lig = int(np.ceil(profondeur / n_col))
    fig, axes = plt.subplots(n_lig, n_col, figsize=(1.6 * n_col + 1, 1.8 * n_lig + 0.6),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, F in enumerate(ks):
        ax = axes[i // n_col, i % n_col]
        m = np.abs(F).max() or 1.0
        ax.imshow(F, cmap="RdBu", vmin=-m, vmax=m)
        if noyau <= 5:
            for (y, x), v in np.ndenumerate(F):
                ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=6 if noyau == 3 else 4,
                        color="white" if abs(v) > 0.6 * m else "black")
        ax.set_title(f"conv{i}  β={beta(F):.2f}", fontsize=8)
    fig.suptitle(f"Filtres — {titre}  (bleu > 0, rouge < 0 ; échelle propre à chaque filtre)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_cartes(cartes, profondeur, noyau, X, pts, d, titre, chemin):
    n_col = profondeur + 1
    fig, axes = plt.subplots(len(X), n_col, figsize=(1.25 * n_col + 0.4, 1.4 * len(X) + 0.6),
                             squeeze=False)
    for r in range(len(X)):
        images = [(X[r, :, :, 0], 0.0)] + [(c["cartes"][r], c["offset"]) for c in cartes]
        for c, (img, off) in enumerate(images):
            dessiner_carte(axes[r, c], img, pts[r], rayon=c * (noyau - 1) / 2, offset=off)
            if r == 0:
                axes[r, c].set_title("entrée" if c == 0 else f"conv{c-1}", fontsize=7)
        axes[r, 0].set_ylabel(f"d = {d[r]:.1f}", fontsize=8)
    fig.suptitle(f"Cartes de caractéristiques — {titre}  (|carte| / max, échelle log ; "
                 f"carré pointillé = zone atteinte depuis chaque point)", fontsize=9)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_historique(hist, nom, chemin):
    h = hist.history
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, cle in zip(ax, ("loss", "mae")):
        a.plot(h[cle], label="train")
        a.plot(h[f"val_{cle}"], label="val")
        a.set_title(f"{nom} — {cle}")
        a.set_xlabel("époque"); a.grid(True); a.legend()
    fig.tight_layout()
    fig.savefig(chemin, dpi=110)
    plt.close(fig)


# ---------------- Figures de démo ----------------
def plot_demo_reference(k, d, pts, X, demo, noyau, d_min, d_max, titre, chemin):
    """Pour UNE image de référence : une ligne par profondeur (modèle retenu),
    entrée puis carte après chaque couche, et la distance prédite (✓ si à ±TOLERANCE_PX)."""
    modeles = sorted(demo)
    n_col = max(modeles) + 1
    fig, axes = plt.subplots(len(modeles), n_col,
                             figsize=(0.95 * n_col + 1.6, 1.0 * len(modeles) + 1.0), squeeze=False)
    seuil = d / (noyau - 1)
    for r, L in enumerate(modeles):
        cartes, pred = demo[L]["cartes"], demo[L]["pred"][k]
        ok = abs(pred - d) <= TOLERANCE_PX
        for c in range(n_col):
            ax = axes[r, c]
            if c > L:
                ax.axis("off")
                continue
            if c == 0:
                img, off = X[k, :, :, 0], 0.0
            else:
                img, off = cartes[c - 1]["cartes"][k], cartes[c - 1]["offset"]
            dessiner_carte(ax, img, pts[k], rayon=c * (noyau - 1) / 2, offset=off)
            if c == L and c > 0:
                for s in ax.spines.values():
                    s.set_edgecolor("tab:green" if ok else "tab:red"); s.set_linewidth(2)
            if r == 0 or c > modeles[r - 1]:
                ax.set_title("entrée" if c == 0 else f"conv{c-1}", fontsize=6)
        axes[r, 0].set_ylabel(f"L = {L}\n{pred:.1f} px {'✓' if ok else '✗'}", fontsize=9,
                              rotation=0, ha="right", va="center", fontweight="bold",
                              color="tab:green" if ok else "tab:red")
    hors = "" if d_min <= d <= d_max else \
        f"   ⚠ hors de la plage d'entraînement ({d_min:g}–{d_max:g} px)"
    fig.suptitle(f"Image de référence : deux points à d = {d:g} px — {titre}\n"
                 f"théorie : les deux diffusions se rejoignent à partir de L = d/(w-1) = {seuil:.1f} couches"
                 f"   |   ✓ = prédiction à ±{TOLERANCE_PX:g} px{hors}", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.02, wspace=0.08, hspace=0.35)
    fig.savefig(chemin, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------- Utilitaires de bilan ----------------
def variantes(resultats):
    return sorted({r["variante"] for r in resultats},
                  key=lambda v: [r for r in resultats if r["variante"] == v][0]["ordre"])


def retenus(resultats, v):
    """Modèles retenus (meilleure validation) d'une variante, triés par profondeur."""
    return sorted([r for r in resultats if r["variante"] == v and r["retenu"]],
                  key=lambda r: r["profondeur"])


def pentes_locales(pred, d, bins, demi_fenetre=3.0):
    """Pour chaque tranche : pente de la régression « prédiction en fonction de la vraie
    distance » sur les images à ±demi_fenetre px du centre de la tranche.
    Pente ≈ 1 : le modèle distingue vraiment les distances à cet endroit.
    Pente ≈ 0 : il répond toujours la même chose (par exemple la moyenne), même si son
    erreur est faible parce que la tranche est proche de cette valeur."""
    centres = (bins[:-1] + bins[1:]) / 2
    pentes = []
    for c in centres:
        m = np.abs(d - c) <= demi_fenetre
        if m.sum() < 10 or np.ptp(d[m]) == 0:
            pentes.append(None)
            continue
        pentes.append(float(np.polyfit(d[m], pred[m], 1)[0]))
    return pentes


def seuil_par_distance(rs, centres):
    """L*(d) : pour chaque tranche de distance, la PREMIÈRE profondeur à laquelle la tranche
    est résolue, c'est-à-dire erreur moyenne < SEUIL_MAE_PX ET pente locale > PENTE_MIN.
    - pente : écarte les fausses réussites des tranches proches de la distance moyenne, où un
      modèle qui n'a rien appris a une faible erreur en répondant toujours la moyenne ;
    - première profondeur (et non « toutes les suivantes ») : les modèles plus profonds que le
      pic de performance se dégradent, ce qui empêchait sinon de mesurer le seuil."""
    Ls = np.array([r["profondeur"] for r in rs])
    M = np.array([r["mae_par_tranche"] for r in rs], dtype=float)
    P = np.array([r.get("pente_par_tranche", [1.0] * len(centres)) for r in rs], dtype=float)
    L_star = np.full(len(centres), np.nan)
    for b in range(len(centres)):
        ok = (M[:, b] < SEUIL_MAE_PX) & (P[:, b] > PENTE_MIN)
        if ok.any():
            L_star[b] = Ls[np.argmax(ok)]
    return L_star


def ajustements(dd, LL):
    """Ajuste L* = a·d (translation), L* = b·d² (diffusion) et L* = k·d^p (loi de puissance)."""
    m = ~np.isnan(LL) & (LL > 0)
    dd, LL = dd[m], LL[m]
    if len(dd) < 3:
        return None
    a = float((LL * dd).sum() / (dd ** 2).sum())
    b = float((LL * dd ** 2).sum() / (dd ** 4).sum())
    p, logk = np.polyfit(np.log(dd), np.log(LL), 1)
    rmse = lambda pred: float(np.sqrt(np.mean((LL - pred) ** 2)))
    return {"a": a, "rmse_lineaire": rmse(a * dd),
            "b": b, "rmse_quadratique": rmse(b * dd ** 2),
            "p": float(p), "k": float(np.exp(logk)),
            "rmse_puissance": rmse(np.exp(logk) * dd ** p), "n_points": int(len(dd))}


# ---------------- Figures de bilan ----------------
def plot_bilan(resultats, d_test, d_min, d_max, bins):
    baseline = float(np.mean(np.abs(d_test - d_test.mean())))   # prédire toujours la moyenne
    centres = (bins[:-1] + bins[1:]) / 2
    vs = variantes(resultats)
    couleurs = {v: f"C{i}" for i, v in enumerate(vs)}
    bilan = {}

    # 1) Erreur et précision vs profondeur : médiane des graines + bande min-max
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for v in vs:
        Ls = sorted({r["profondeur"] for r in resultats if r["variante"] == v})
        for a, cle, f in ((ax[0], "mae_px", 1), (ax[1], "precision", 100)):
            vals = [[f * r[cle] for r in resultats if r["variante"] == v and r["profondeur"] == L]
                    for L in Ls]
            a.plot(Ls, [np.median(x) for x in vals], "o-", color=couleurs[v], label=v)
            a.fill_between(Ls, [min(x) for x in vals], [max(x) for x in vals],
                           color=couleurs[v], alpha=0.15)
        w = [r for r in resultats if r["variante"] == v][0]["noyau"]
        for a in ax:
            a.axvspan(d_min / (w - 1), d_max / (w - 1), color=couleurs[v], alpha=0.05)
    ax[0].axhline(baseline, color="gray", ls="--", label="prédire la moyenne")
    ax[0].set_ylabel("erreur absolue moyenne sur le test (px)")
    ax[1].set_ylabel(f"% de prédictions à ±{TOLERANCE_PX:g} px")
    for a in ax:
        a.set_xlabel("profondeur L"); a.grid(True, alpha=0.3); a.legend(fontsize=8)
    fig.suptitle("Précision vs profondeur — ligne : médiane des graines, bande : min–max ; "
                 "zone colorée : L entre d_min/(w-1) et d_max/(w-1)", fontsize=10)
    fig.tight_layout()
    fig.savefig(SORTIE / "bilan_mae.png", dpi=150)
    plt.close(fig)

    # 2) Heatmap par variante (modèles retenus)
    for v in vs:
        rs = retenus(resultats, v)
        w = rs[0]["noyau"]
        M = np.array([r["mae_par_tranche"] for r in rs], dtype=float)
        fig, ax = plt.subplots(figsize=(9, 0.35 * len(rs) + 2))
        im = ax.imshow(M, aspect="auto", cmap="viridis_r", origin="lower", vmin=0,
                       extent=[bins[0], bins[-1], -0.5, len(rs) - 0.5])
        Ls = np.array([r["profondeur"] for r in rs])
        ax.set_yticks(range(len(rs)), Ls)
        dd = np.linspace(bins[0], bins[-1], 200)
        ax.plot(dd, np.interp(dd / (w - 1), Ls, np.arange(len(Ls))), "r--", lw=1.5,
                label="théorie (vitesse max) : L = d / (w-1)")
        L_star = seuil_par_distance(rs, centres)
        ax.plot(centres, np.interp(L_star, Ls, np.arange(len(Ls))), "w^", ms=6,
                label=f"mesuré : L*(d), 1re profondeur avec erreur < {SEUIL_MAE_PX:g} px et pente > {PENTE_MIN:g}")
        fig.colorbar(im, ax=ax, label="erreur absolue moyenne (px)")
        ax.set_xlabel("distance entre les points (px)"); ax.set_ylabel("profondeur L")
        ax.set_title(f"Erreur par distance et profondeur — {v} (modèle retenu)")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(SORTIE / f"bilan_heatmap_{v.replace(' ', '_')}.png", dpi=150)
        plt.close(fig)

    # 3) L*(d) et ajustements
    fig, ax = plt.subplots(figsize=(8, 5))
    for v in vs:
        rs = retenus(resultats, v)
        w = rs[0]["noyau"]
        L_star = seuil_par_distance(rs, centres)
        fit = ajustements(centres, L_star)
        bilan[v] = {"centres_distance": centres.tolist(),
                    "L_star": [None if np.isnan(x) else float(x) for x in L_star],
                    "ajustements": fit}
        col = couleurs[v]
        ax.plot(centres, L_star, "o", color=col, label=f"{v} : L* mesuré")
        dd = np.linspace(max(1, bins[0]), bins[-1], 200)
        ax.plot(dd, dd / (w - 1), ":", color=col, lw=1, label=f"{v} : théorie d/(w-1)")
        if fit:
            ax.plot(dd, fit["a"] * dd, "-", color=col, lw=1, alpha=0.6,
                    label=f"L = {fit['a']:.2f}·d  (rmse {fit['rmse_lineaire']:.1f})")
            ax.plot(dd, fit["b"] * dd ** 2, "--", color=col, lw=1, alpha=0.6,
                    label=f"L = {fit['b']:.3f}·d²  (rmse {fit['rmse_quadratique']:.1f})")
            print(f"  {v} : L* ∝ d^{fit['p']:.2f}   |   rmse  L∝d : {fit['rmse_lineaire']:.2f}"
                  f"   L∝d² : {fit['rmse_quadratique']:.2f}   ({fit['n_points']} tranches résolues)")
        else:
            print(f"  {v} : pas assez de tranches résolues pour ajuster L*(d)")
    Lmax = max(r["profondeur"] for r in resultats)
    ax.set_ylim(0, Lmax * 1.15)
    ax.set_xlabel("distance d (px)"); ax.set_ylabel("profondeur nécessaire L*")
    ax.set_title(f"Profondeur nécessaire pour résoudre une distance (erreur < {SEUIL_MAE_PX:g} px, pente > {PENTE_MIN:g})\n"
                 "L* ∝ d : translation (vitesse constante)   |   L* ∝ d² : diffusion", fontsize=10)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(SORTIE / "bilan_seuil.png", dpi=150)
    plt.close(fig)

    # 4) Champ récepteur effectif et déplacement du centre de masse
    fig, ax = plt.subplots(len(vs), 2, figsize=(12, 3.8 * len(vs)), squeeze=False)
    for i, v in enumerate(vs):
        rs = [r for r in retenus(resultats, v) if r.get("champ_effectif")]
        if not rs:
            continue
        w = rs[0]["noyau"]
        c = (w - 1) / 2
        cmap = plt.cm.viridis(np.linspace(0, 0.9, len(rs)))
        tous_l, tous_r = [], []
        for r, col in zip(rs, cmap):
            l = np.arange(1, r["profondeur"] + 1)
            r95 = np.array([x["r95"] for x in r["champ_effectif"]])
            dep = np.array([x["deplacement"] for x in r["champ_effectif"]])
            ax[i, 0].plot(l, r95, "-", color=col, lw=1.2, label=f"L = {r['profondeur']}")
            ax[i, 1].plot(l, dep, "-", color=col, lw=1.2, label=f"L = {r['profondeur']}")
            tous_l += list(l); tous_r += list(r95)
        lmax = max(r["profondeur"] for r in rs)
        ll = np.linspace(0, lmax, 100)
        ax[i, 0].plot(ll, c * ll, "k:", label="vitesse max : r = c·l")
        tl, tr = np.array(tous_l, float), np.array(tous_r, float)
        m = ~np.isnan(tr)
        if m.sum() > 2:
            k = float((tr[m] * np.sqrt(tl[m])).sum() / tl[m].sum())
            ax[i, 0].plot(ll, k * np.sqrt(ll), "k--", label=f"diffusion : r = {k:.2f}·√l")
            bilan.setdefault(v, {})["champ_effectif_k_racine"] = k
        ax[i, 0].set_title(f"{v} — demi-côté du carré contenant 95 % de l'énergie (réponse à un point)",
                           fontsize=9)
        ax[i, 1].set_title(f"{v} — déplacement du centre de masse (0 = diffusion pure)",
                           fontsize=9)
        for a in ax[i]:
            a.set_xlabel("couche l"); a.set_ylabel("pixels"); a.grid(True, alpha=0.3)
        ax[i, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(SORTIE / "bilan_champ_recepteur.png", dpi=150)
    plt.close(fig)

    # 5) β moyen vs profondeur (modèles retenus)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for v in vs:
        rs = retenus(resultats, v)
        Ls = [r["profondeur"] for r in rs]
        ax.plot(Ls, [np.mean(r["beta"]) for r in rs], "o-", color=couleurs[v],
                label=f"{v} — entraîné")
        ax.plot(Ls, [np.mean(r["beta_init"]) for r in rs], "x--", color=couleurs[v], alpha=0.5,
                label=f"{v} — initialisation")
    ax.set_xlabel("profondeur L"); ax.set_ylabel("β moyen = ||fa|| / ||F||")
    ax.set_ylim(0, 1); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
    ax.set_title("Part d'énergie antisymétrique (gradient) des filtres — modèles retenus")
    fig.tight_layout()
    fig.savefig(SORTIE / "bilan_beta.png", dpi=150)
    plt.close(fig)
    return bilan


def plot_bilan_references(demo_par_v, d_ref, d_min, d_max, chemin):
    vs = list(demo_par_v)
    fig, axes = plt.subplots(1, len(vs), figsize=(7 * len(vs), 4.5), squeeze=False)
    for ax, v in zip(axes[0], vs):
        demo, w = demo_par_v[v]["demo"], demo_par_v[v]["noyau"]
        Ls = sorted(demo)
        for k, d in enumerate(d_ref):
            ligne, = ax.plot(Ls, [demo[L]["pred"][k] for L in Ls], "o-",
                             label=f"d = {d:g} px" + ("" if d_min <= d <= d_max else " (hors plage)"))
            ax.axhline(d, color=ligne.get_color(), ls=":", lw=1)
            ax.axvline(d / (w - 1), color=ligne.get_color(), ls="--", lw=0.8, alpha=0.7)
        ax.set_xlabel("profondeur L"); ax.set_ylabel("distance prédite (px)")
        ax.set_title(f"{v} — pointillés : vraie distance ; tirets : seuil L = d/(w-1)", fontsize=9)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


# ---------------- Boucle principale ----------------
def sauver_json(resultats, bins, bilan=None):
    with open(SORTIE / "resultats.json", "w", encoding="utf-8") as f:
        json.dump({"bins_distance": bins.tolist(), "resultats": resultats,
                   "bilan": bilan or {}}, f, indent=2, ensure_ascii=False)


def main(profondeurs, noyaux_, contraintes, inits, n_graines, epochs):
    for sous in ("modeles", "filtres", "cartes", "historiques", "demo"):
        (SORTIE / sous).mkdir(parents=True, exist_ok=True)

    X_train, d_train, _, (d_min, d_max) = charger("train")
    X_val, d_val, _, _ = charger("val")
    X_test, d_test, pts_test, _ = charger("test")
    D_NORM = float(d_max)
    # Bordure assez large pour que la carte la plus profonde couvre encore toute l'image
    PAD = int(max(profondeurs) * (max(noyaux_) - 1) / 2)
    bins = np.arange(np.floor(d_min), np.ceil(d_max) + 2, 2.0)
    idx_ex = [int(np.argmin(np.abs(d_test - v))) for v in DISTANCES_EXEMPLES]
    X_ref, pts_ref, d_ref = images_reference(DISTANCES_REF)
    print(f"train {len(X_train)} | val {len(X_val)} | test {len(X_test)} | "
          f"distances {d_min}..{d_max} px | références {DISTANCES_REF}")
    for d in DISTANCES_REF:
        if not d_min <= d <= d_max:
            print(f"  ⚠ référence d = {d} px hors de la plage d'entraînement")

    configs = [(w, ct, it) for w in noyaux_ for ct in contraintes for it in inits]
    n_total = len(configs) * len(profondeurs) * n_graines
    resultats, demo_par_v, n = [], {}, 0

    for ordre, (w, contrainte, type_init) in enumerate(configs):
        v = f"w{w} {contrainte} {type_init}"
        demo_par_v[v] = {"noyau": w, "demo": {}}
        for L in profondeurs:
            meilleur, meilleur_val, groupe = None, np.inf, []
            for s in range(n_graines):
                n += 1
                nom = f"L{L:02d}_w{w}_{contrainte}_{type_init}_s{s}"
                print(f"\n[{n}/{n_total}] {nom} — champ récepteur {L*(w-1)+1} px, "
                      f"seuil théorique L >= {d_min/(w-1):.1f}..{d_max/(w-1):.1f}")
                tf.keras.utils.set_random_seed(GRAINE + 1000 * s + L)
                model = create_model(L, w, PAD, contrainte, type_init)
                k_init = [F.copy() for F in noyaux(model, L)]
                beta_init = [beta(F) for F in k_init]
                model.compile(optimizer=keras.optimizers.Adam(LR, clipnorm=CLIPNORM),
                              loss="mse", metrics=["mae"])
                hist = model.fit(
                    X_train, d_train / D_NORM, validation_data=(X_val, d_val / D_NORM),
                    epochs=epochs, batch_size=BATCH_SIZE, verbose=2,
                    callbacks=[keras.callbacks.EarlyStopping(patience=PATIENCE,
                                                             restore_best_weights=True),
                               keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5,
                                                                 min_lr=1e-5)])
                model.save(SORTIE / "modeles" / f"{nom}.keras")
                plot_historique(hist, nom, SORTIE / "historiques" / f"{nom}.png")

                mae_val = float(np.mean(np.abs(
                    model.predict(X_val, verbose=0)[:, 0] * D_NORM - d_val)))
                pred = model.predict(X_test, verbose=0)[:, 0] * D_NORM
                err = np.abs(pred - d_test)
                tranche = np.digitize(d_test, bins) - 1
                r = {
                    "nom": nom, "variante": v, "ordre": ordre, "profondeur": L, "noyau": w,
                    "contrainte": contrainte, "init": type_init, "graine": s,
                    "champ_recepteur_px": L * (w - 1) + 1,
                    "mae_val_px": mae_val,
                    "mae_px": float(err.mean()),
                    "precision": float((err <= TOLERANCE_PX).mean()),
                    "mae_par_tranche": [float(err[tranche == b].mean()) if np.any(tranche == b)
                                        else None for b in range(len(bins) - 1)],
                    "pente_par_tranche": pentes_locales(pred, d_test, bins),
                    "beta": [beta(F) for F in noyaux(model, L)],
                    "beta_init": beta_init,
                    # Changement de FORME des filtres pendant l'entraînement : la BatchNorm
                    # rend l'échelle du noyau sans effet, on compare donc les noyaux normalisés.
                    # 0 = forme inchangée ; ~1,4 = forme sans rapport avec le départ.
                    "variation_forme": [float(np.linalg.norm(F / np.linalg.norm(F)
                                                             - F0 / np.linalg.norm(F0)))
                                        for F, F0 in zip(noyaux(model, L), k_init)],
                    "epochs_effectives": len(hist.history["loss"]),
                    "retenu": False,
                }
                print(f"--> val {mae_val:.2f} px | test : MAE = {r['mae_px']:.2f} px | "
                      f"±{TOLERANCE_PX:g} px = {100*r['precision']:.1f} % | "
                      f"β : {np.mean(beta_init):.2f} -> {np.mean(r['beta']):.2f} | "
                      f"variation de forme des filtres : {np.mean(r['variation_forme']):.2f}")
                resultats.append(r)
                groupe.append(r)
                if mae_val < meilleur_val:
                    meilleur, meilleur_val, r_meilleur = model, mae_val, r
                sauver_json(resultats, bins)

            # --- Modèle retenu pour cette profondeur : meilleure validation ---
            r_meilleur["retenu"] = True
            print(f"    retenu : graine {r_meilleur['graine']} "
                  f"(test {r_meilleur['mae_px']:.2f} px ; toutes les graines : "
                  + ", ".join(f"{g['mae_px']:.2f}" for g in groupe) + ")")
            titre = f"profondeur {L}, {v}"
            base = f"L{L:02d}_w{w}_{contrainte}_{type_init}"
            pred_ref = meilleur.predict(X_ref, verbose=0)[:, 0] * D_NORM
            demo_par_v[v]["demo"][L] = {"cartes": calc_cartes(meilleur, L, w, PAD, X_ref),
                                        "pred": pred_ref}
            r_meilleur["references"] = {f"{d:g}": round(float(p), 2)
                                        for d, p in zip(d_ref, pred_ref)}
            r_meilleur["champ_effectif"] = reponse_impulsionnelle(meilleur, L, w)
            print("    références : " + "  ".join(
                f"d={d:g} -> {p:.1f}{' ✓' if abs(p - d) <= TOLERANCE_PX else ' ✗'}"
                for d, p in zip(d_ref, pred_ref)))
            plot_filtres_modele(meilleur, L, w, titre, SORTIE / "filtres" / f"{base}.png")
            X_c = np.concatenate([X_test[idx_ex], X_ref])
            plot_cartes(calc_cartes(meilleur, L, w, PAD, X_c), L, w, X_c,
                        np.concatenate([pts_test[idx_ex], pts_ref]),
                        np.concatenate([d_test[idx_ex], d_ref]), titre,
                        SORTIE / "cartes" / f"{base}.png")
            sauver_json(resultats, bins)
            del meilleur
            keras.backend.clear_session()

    print("\nAjustement de la profondeur nécessaire L*(d) :")
    bilan = plot_bilan(resultats, d_test, d_min, d_max, bins)
    sauver_json(resultats, bins, bilan)

    for v, dv in demo_par_v.items():
        for k, d in enumerate(d_ref):
            plot_demo_reference(k, float(d), pts_ref, X_ref, dv["demo"], dv["noyau"], d_min, d_max,
                                v, SORTIE / "demo" / f"reference_d{int(d):02d}_{v.replace(' ', '_')}.png")
    plot_bilan_references(demo_par_v, d_ref, d_min, d_max, SORTIE / "bilan_references.png")

    print("\nRésumé (test, modèle retenu = meilleure validation parmi les graines) :")
    print(f"{'variante':>24} | {'L':>3} | {'champ':>5} | {'MAE ret.':>8} | {'MAE méd.':>8} | "
          f"{'±1 px':>6} | β init -> β")
    for v in variantes(resultats):
        for r in retenus(resultats, v):
            med = np.median([x["mae_px"] for x in resultats
                             if x["variante"] == v and x["profondeur"] == r["profondeur"]])
            print(f"{v:>24} | {r['profondeur']:>3} | {r['champ_recepteur_px']:>5} | "
                  f"{r['mae_px']:8.2f} | {med:8.2f} | {100*r['precision']:5.1f}% | "
                  f"{np.mean(r['beta_init']):.2f} -> {np.mean(r['beta']):.2f}")
    print(f"\nFigures et résultats dans {SORTIE}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CNN à 1 filtre par couche : précision vs profondeur")
    p.add_argument("--profondeurs", type=int, nargs="+", default=PROFONDEURS)
    p.add_argument("--noyaux", type=int, nargs="+", default=NOYAUX)
    p.add_argument("--contraintes", nargs="+", default=CONTRAINTES,
                   choices=["libre", "symetrique", "antisymetrique"])
    p.add_argument("--init", nargs="+", default=INITS, choices=["aleatoire", "diffusion"],
                   help="une ou plusieurs initialisations à comparer")
    p.add_argument("--graines", type=int, default=N_GRAINES,
                   help="nombre d'entraînements par configuration")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    a = p.parse_args()
    main(a.profondeurs, a.noyaux, a.contraintes, a.init, a.graines, a.epochs)