"""
Expérience des CHEMINS — l'information suit-elle l'orientation des filtres ? (slide 7)

Reproduit, avec des définitions écrites noir sur blanc, les résultats de la slide 7.

PARTIE A — réseau des motifs (identique au notebook analyse_filtres_SYS818.ipynb)
    image 32x32, 4 classes (barres H, barres V, damier fin, damier large), bruit 0,1
    3 x [Conv2D(16, 3x3, padding="same") + ReLU] -> GAP -> Dense(4)
    3000 images d'entraînement (graine 0), 500 de test (graine 1), 15 époques, 5 graines

  Pour chaque canal j d'une couche :
    O (structure)  orientation lue dans les POIDS du filtre.
                   gx, gy = gradients du noyau 3x3 (mêmes définitions que le notebook),
                   Ex = Σ_entrées gx², Ey = Σ_entrées gy²,  O = (Ey − Ex) / (Ey + Ex)
                   +1 : le filtre dérive verticalement -> il détecte des barres HORIZONTALES
                   −1 : il dérive horizontalement     -> il détecte des barres VERTICALES
    S (fonction)   sélectivité mesurée sur les RÉPONSES.
                   A_H, A_V = activation moyenne du canal sur les images de test barres H / barres V
                   S = (A_H − A_V) / (A_H + A_V)      (+1 : barres H, −1 : barres V)
    r(O, S)        corrélation de Pearson entre O et S sur tous les canaux actifs.

  Attribution, pour la classe c (logit c), moyenne sur les images de test de la classe :
    nœud   A_kj  = Σ_positions (∂logit/∂a_kj) · a_kj            (gradient × activation)
    arête  Φ_ij  = Σ_positions (∂logit/∂z_kj) · (a_{k−1,i} * W_k[:, :, i, j])
                   = part de la pré-activation z_kj qui vient du canal i (décomposition exacte :
                   Σ_i Φ_ij + terme de biais = Σ (∂logit/∂z_kj) · z_kj)
    dernière couche -> logit : Φ_j = w_jc · moyenne spatiale de a_2j   (exact, car GAP + Dense)
  « Part de même orientation » : parmi l'attribution POSITIVE d'une couche, la part portée par les
  canaux dont S a le signe de la classe (S > 0 pour barres H, S < 0 pour barres V).

PARTIE B — modèle d'angle (model2.keras, 1 Conv2D 3x3 à 8 filtres -> maxpool -> Dense(2) tanh)
  - erreur d'angle de référence sur dataset2/test
  - courbe d'accord de chaque filtre : réponse (max spatial) en fonction de l'angle vrai, par pas
    de 10° ; on compare la réponse au pic θ et à θ + 180° (« chaque filtre couvre θ et θ + 180° »)
  - ablation : chaque filtre mis à zéro tour à tour -> erreur d'angle (« jusqu'à 26,6° »)
  - test du retournement : on tourne les cartes après maxpool de 180° avant la couche dense.
    Si la dense lit le SENS dans la position, la prédiction doit tourner d'environ 180°.

Sorties dans resultats_chemins/ :
  resultats.json             tous les chiffres
  graphe_chemins.png         figure type slide 7 (graine 0)
  O_vs_S.png                 nuage structure / fonction, une couleur par couche
  accord_angle.png           courbes d'accord des 8 filtres du modèle d'angle
  ablation_angle.png         erreur d'angle quand on retire chaque filtre

Utilisation :
  .venv312/bin/python experience_chemins.py
  .venv312/bin/python experience_chemins.py --graines 1 --epochs 3     # essai rapide
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

SORTIE = Path("resultats_chemins")
CLASSES = ["barres H", "barres V", "damier fin", "damier large"]
N_LAYERS, CANAUX = 3, 16
XX, YY = np.meshgrid([-1, 0, 1], [-1, 0, 1])     # XX : colonnes (x), YY : lignes (y), comme le notebook


# =====================================================================================
# PARTIE A — motifs
# =====================================================================================
def make_dataset(n=2000, size=32, seed=0, noise=0.1):
    """Copie exacte du notebook."""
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
    return np.array(X, dtype="float32")[..., None], np.array(y)


def build_cnn():
    """Copie exacte du notebook."""
    inp = keras.Input((32, 32, 1)); x = inp
    for _ in range(N_LAYERS):
        x = layers.Conv2D(CANAUX, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    return keras.Model(inp, layers.Dense(4)(x))


def poids(model):
    convs = [l for l in model.layers if isinstance(l, layers.Conv2D)]
    dense = [l for l in model.layers if isinstance(l, layers.Dense)][0]
    return [l.get_weights() for l in convs], dense.get_weights()


def orientation_structure(W):
    """O par canal de sortie, à partir des poids (3, 3, in, out)."""
    gx = (W * XX[:, :, None, None]).sum((0, 1))
    gy = (W * YY[:, :, None, None]).sum((0, 1))
    Ex, Ey = (gx ** 2).sum(0), (gy ** 2).sum(0)
    return (Ey - Ex) / (Ey + Ex + 1e-12)


def forward(X, convs):
    """Passe avant manuelle (même calcul que le modèle) : renvoie pré-activations et activations."""
    a, zs, acts = tf.convert_to_tensor(X), [], []
    for W, b in convs:
        z = tf.nn.conv2d(a, W, 1, "SAME") + b
        a = tf.nn.relu(z)
        zs.append(z); acts.append(a)
    return zs, acts


def attributions(X, convs, dense, c):
    """Attribution des nœuds (par couche) et des arêtes (entre couches) pour le logit c."""
    Wd, bd = dense
    X = tf.constant(X)
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(X)                                    # pour suivre toutes les couches intermédiaires
        zs, acts = forward(X, convs)
        logit = tf.reduce_mean(acts[-1], axis=(1, 2)) @ Wd[:, c:c + 1] + bd[c]
        cible = tf.reduce_sum(logit)
    g_a = [tape.gradient(cible, a) for a in acts]
    g_z = [tape.gradient(cible, z) for z in zs]
    del tape
    n = len(X)
    noeuds = [tf.reduce_sum(g * a, axis=(1, 2)).numpy().mean(0) for g, a in zip(g_a, acts)]
    aretes = []                                          # aretes[k] : (in, out) de la couche k à k+1
    for k in range(1, N_LAYERS):
        W = convs[k][0]
        a_prec = acts[k - 1]
        phi = np.zeros((W.shape[2], W.shape[3]))
        for i in range(W.shape[2]):
            contrib = tf.nn.conv2d(a_prec[..., i:i + 1], W[:, :, i:i + 1, :], 1, "SAME")
            phi[i] = tf.reduce_sum(g_z[k] * contrib, axis=(0, 1, 2)).numpy() / n
        aretes.append(phi)
    vers_logit = Wd[:, c] * tf.reduce_mean(acts[-1], axis=(1, 2)).numpy().mean(0)
    return noeuds, aretes, vers_logit


def part_meme_orientation(valeurs, S, signe):
    """Part de l'attribution positive portée par les canaux dont S a le signe voulu."""
    pos = np.clip(valeurs, 0, None)
    tot = pos.sum()
    return float(pos[np.sign(S) == signe].sum() / tot) if tot > 0 else None


def analyser_graine(g, Xtr, ytr, Xte, yte, epochs):
    tf.keras.utils.set_random_seed(g)
    model = build_cnn()
    model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    model.fit(Xtr, ytr, epochs=epochs, batch_size=64, verbose=0)
    acc = float(model.evaluate(Xte, yte, verbose=0)[1])
    convs, dense = poids(model)

    O = [orientation_structure(W) for W, _ in convs]
    _, acts_H = forward(Xte[yte == 0], convs)
    _, acts_V = forward(Xte[yte == 1], convs)
    S, actif = [], []
    for k in range(N_LAYERS):
        AH = acts_H[k].numpy().mean((0, 1, 2)); AV = acts_V[k].numpy().mean((0, 1, 2))
        S.append((AH - AV) / (AH + AV + 1e-12))
        actif.append((AH + AV) > 1e-4)

    o_all = np.concatenate([O[k][actif[k]] for k in range(N_LAYERS)])
    s_all = np.concatenate([S[k][actif[k]] for k in range(N_LAYERS)])
    r_tout = float(np.corrcoef(o_all, s_all)[0, 1])
    r_couche = [float(np.corrcoef(O[k][actif[k]], S[k][actif[k]])[0, 1]) if actif[k].sum() > 2 else None
                for k in range(N_LAYERS)]

    attr = {}
    for c, signe in [(0, +1), (1, -1)]:
        noeuds, aretes, vers_logit = attributions(Xte[yte == c], convs, dense, c)
        parts_noeuds = [part_meme_orientation(noeuds[k], S[k], signe) for k in range(N_LAYERS)]
        # arêtes : part de l'attribution positive dont les DEUX extrémités ont la bonne orientation
        parts_aretes = []
        for k, phi in enumerate(aretes):
            pos = np.clip(phi, 0, None)
            masque = np.outer(np.sign(S[k]) == signe, np.sign(S[k + 1]) == signe)
            parts_aretes.append(float(pos[masque].sum() / pos.sum()) if pos.sum() > 0 else None)
        attr[CLASSES[c]] = dict(noeuds=noeuds, aretes=aretes, vers_logit=vers_logit,
                                part_noeuds=parts_noeuds, part_aretes=parts_aretes,
                                part_logit=part_meme_orientation(vers_logit, S[-1], signe))
    return dict(acc=acc, O=O, S=S, actif=actif, r=r_tout, r_couche=r_couche, attr=attr,
                n_actifs=int(sum(a.sum() for a in actif)))


def fig_graphe(res, chemin):
    """Figure type slide 7 : nœuds = canaux (taille ∝ attribution, couleur = S), arêtes = Φ."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    cmap = plt.get_cmap("RdBu")
    for ax, (nom, coul) in zip(axes, [("barres H", "#1f77b4"), ("barres V", "#d62728")]):
        a = res["attr"][nom]
        echelle = max(np.clip(n, 0, None).max() for n in a["noeuds"]) + 1e-12
        phis = [np.clip(p, 0, None) for p in a["aretes"]] + [np.clip(a["vers_logit"], 0, None)]
        emax = max(p.max() for p in phis) + 1e-12
        seuil = 0.08 * emax
        for k, phi in enumerate(a["aretes"]):
            for i in range(phi.shape[0]):
                for j in range(phi.shape[1]):
                    if phi[i, j] > seuil:
                        ax.plot([k, k + 1], [i, j], color=coul, alpha=.7, lw=4 * phi[i, j] / emax, zorder=1)
        for j, v in enumerate(a["vers_logit"]):
            if v > seuil:
                ax.plot([N_LAYERS - 1, N_LAYERS], [j, (CANAUX - 1) / 2], color=coul, alpha=.7,
                        lw=4 * v / emax, zorder=1)
        for k in range(N_LAYERS):
            taille = 10 + 500 * np.clip(a["noeuds"][k], 0, None) / echelle
            sc = ax.scatter(np.full(CANAUX, k), np.arange(CANAUX), s=taille, c=res["S"][k], cmap=cmap,
                            vmin=-1, vmax=1, edgecolors="k", linewidths=.5, zorder=2)
        ax.scatter([N_LAYERS], [(CANAUX - 1) / 2], marker="s", s=200, color=coul, zorder=2)
        ax.set_xticks(range(N_LAYERS + 1)); ax.set_xticklabels([f"couche {k}" for k in range(N_LAYERS)] + ["logit"])
        ax.set_yticks([]); ax.set_title(f"Classe « {nom} »")
        ax.set_xlim(-.5, N_LAYERS + .5); ax.invert_yaxis()
    cb = fig.colorbar(sc, ax=axes, fraction=.025)
    cb.set_label("sélectivité S (+1 : barres H, −1 : barres V)")
    fig.savefig(chemin, dpi=200, bbox_inches="tight"); plt.close(fig)


def fig_O_vs_S(res, chemin):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for k in range(N_LAYERS):
        m = res["actif"][k]
        ax.scatter(res["O"][k][m], res["S"][k][m], label=f"couche {k}", s=30)
    ax.axhline(0, color="k", lw=.5); ax.axvline(0, color="k", lw=.5)
    ax.set_xlabel("O : orientation lue dans les poids"); ax.set_ylabel("S : sélectivité mesurée")
    ax.set_title(f"Structure vs fonction (graine 0) : r = {res['r']:.2f}")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(chemin, dpi=200); plt.close(fig)


def partie_A(n_graines, epochs):
    print("=== PARTIE A : motifs, 4 classes ===")
    Xtr, ytr = make_dataset(3000, seed=0)
    Xte, yte = make_dataset(500, seed=1)
    graines = []
    for g in range(n_graines):
        r = analyser_graine(g, Xtr, ytr, Xte, yte, epochs)
        graines.append(r)
        print(f" graine {g} | précision {100 * r['acc']:.1f} % | canaux actifs {r['n_actifs']}/48 | "
              f"r(O,S) = {r['r']:.2f} (par couche : {', '.join('—' if x is None else f'{x:.2f}' for x in r['r_couche'])})")
        for nom in ["barres H", "barres V"]:
            a = r["attr"][nom]
            f = lambda L: ", ".join("—" if x is None else f"{100 * x:.0f} %" for x in L)
            print(f"     {nom} : part de même orientation  nœuds [{f(a['part_noeuds'])}]  "
                  f"arêtes [{f(a['part_aretes'])}]  vers le logit {f([a['part_logit']])}")
        if g == 0:
            fig_graphe(r, SORTIE / "graphe_chemins.png")
            fig_O_vs_S(r, SORTIE / "O_vs_S.png")

    def stat(vals):
        vals = [v for v in vals if v is not None]
        return {"moyenne": float(np.mean(vals)), "ecart_type": float(np.std(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals))}

    out = {"graines": n_graines, "epochs": epochs,
           "precision": stat([r["acc"] for r in graines]),
           "r_O_S": stat([r["r"] for r in graines]),
           "r_O_S_par_couche": [stat([r["r_couche"][k] for r in graines]) for k in range(N_LAYERS)],
           "part_meme_orientation": {}}
    for nom in ["barres H", "barres V"]:
        out["part_meme_orientation"][nom] = {
            "noeuds_par_couche": [stat([r["attr"][nom]["part_noeuds"][k] for r in graines]) for k in range(N_LAYERS)],
            "aretes_par_couche": [stat([r["attr"][nom]["part_aretes"][k] for r in graines]) for k in range(N_LAYERS - 1)],
            "vers_logit": stat([r["attr"][nom]["part_logit"] for r in graines]),
        }
    toutes = [r["attr"][n]["part_noeuds"][k] for r in graines for n in ["barres H", "barres V"]
              for k in range(N_LAYERS)] + [r["attr"][n]["part_logit"] for r in graines for n in ["barres H", "barres V"]]
    toutes = [x for x in toutes if x is not None]
    out["fourchette_part_noeuds_et_logit"] = [float(min(toutes)), float(max(toutes))]
    print(f" -> r(O,S) moyen sur {n_graines} graines : {out['r_O_S']['moyenne']:.2f} ± {out['r_O_S']['ecart_type']:.2f}")
    print(f" -> part de même orientation (nœuds et logit, toutes couches et graines) : "
          f"{100 * min(toutes):.0f} à {100 * max(toutes):.0f} %")
    return out


# =====================================================================================
# PARTIE B — modèle d'angle
# =====================================================================================
def charger_angles(split="test", dossier="dataset2"):
    m = json.load(open(f"{dossier}/{split}/metadata.json", encoding="utf-8"))
    X = np.stack([np.array(Image.open(f"{dossier}/{split}/{e['fichier']}")) for e in m["images"]])
    return (X[..., None] / 255.0).astype("float32"), np.array([e["angle_deg"] for e in m["images"]])


def angle_pred(y):
    return np.degrees(np.arctan2(y[:, 1], y[:, 0])) % 360


def ecart(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def partie_B():
    print("\n=== PARTIE B : modèle d'angle (model2.keras) ===")
    model = keras.models.load_model("model2.keras")
    conv, dense = model.layers[0], model.layers[-1]
    W, b = conv.get_weights()
    Wd, bd = dense.get_weights()
    X, theta = charger_angles()

    def tete(cartes, retourner=False):
        p = tf.nn.max_pool2d(cartes, 2, 2, "VALID")
        if retourner:
            p = p[:, ::-1, ::-1, :]
        return np.tanh(tf.reshape(p, (len(p), -1)).numpy() @ Wd + bd)

    cartes = conv(X).numpy()
    pred = angle_pred(tete(cartes))
    err = ecart(pred, theta)
    print(f" erreur de référence : moyenne {err.mean():.2f}°, médiane {np.median(err):.2f}°, "
          f"erreurs de sens (> 150°) : {100 * (err > 150).mean():.1f} %")

    # --- courbes d'accord ---
    bins = np.arange(0, 360, 10)
    idx = (theta // 10).astype(int) % 36
    rep = cartes.max((1, 2))                                   # (N, 8)
    courbe = np.array([[rep[idx == k, f].mean() for k in range(36)] for f in range(W.shape[-1])])
    filtres = []
    for f in range(W.shape[-1]):
        k = int(courbe[f].argmax())
        oppose = courbe[f, (k + 18) % 36]
        base = courbe[f].min()
        gx = (W[:, :, 0, f] * XX).sum(); gy = (W[:, :, 0, f] * (-YY)).sum()   # y vers le haut
        trait = (np.degrees(np.arctan2(gy, gx)) + 90) % 180        # trait ⟂ gradient
        filtres.append(dict(filtre=f, pic=int(bins[k] + 5), rapport_oppose=float((oppose - base) / (courbe[f, k] - base + 1e-12)),
                            orientation_poids=float(trait)))
    print(" filtre | pic de réponse | réponse à pic+180° (0 = rien, 1 = autant) | orientation du trait selon les poids")
    for d in filtres:
        print(f"   {d['filtre']}    | {d['pic']:5d}°         | {d['rapport_oppose']:.2f}"
              f"                                     | {d['orientation_poids']:.0f}° (mod 180)")

    fig, ax = plt.subplots(figsize=(8, 4))
    for f in range(W.shape[-1]):
        ax.plot(bins + 5, courbe[f], label=f"filtre {f}")
    ax.set_xticks(range(0, 361, 45)); ax.set_xlabel("angle vrai de la demi-droite (°)")
    ax.set_ylabel("réponse max du filtre"); ax.set_title("Chaque filtre répond à θ et à θ + 180°")
    ax.legend(ncol=4, fontsize=7, frameon=False); fig.tight_layout()
    fig.savefig(SORTIE / "accord_angle.png", dpi=200); plt.close(fig)

    # --- ablation ---
    ablation = []
    for f in range(W.shape[-1]):
        c2 = cartes.copy(); c2[..., f] = 0.
        e = ecart(angle_pred(tete(c2)), theta)
        ablation.append(dict(filtre=f, erreur_moyenne=float(e.mean()), erreurs_de_sens=float((e > 150).mean())))
    print(" ablation (un filtre retiré) : " +
          ", ".join(f"f{d['filtre']} {d['erreur_moyenne']:.1f}°" for d in ablation))
    pire = max(ablation, key=lambda d: d["erreur_moyenne"])
    print(f" -> pire cas : filtre {pire['filtre']}, erreur moyenne {pire['erreur_moyenne']:.1f}°")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([f"f{d['filtre']}" for d in ablation], [d["erreur_moyenne"] for d in ablation], color="#d62728")
    ax.axhline(err.mean(), color="k", ls="--", label=f"tous les filtres ({err.mean():.1f}°)")
    ax.set_ylabel("erreur d'angle moyenne (°)"); ax.set_title("Erreur quand on retire un filtre")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(SORTIE / "ablation_angle.png", dpi=200); plt.close(fig)

    # --- retournement des cartes : la dense lit-elle le sens dans la position ? ---
    pred_ret = angle_pred(tete(cartes, retourner=True))
    decal = ecart(pred_ret, pred)
    print(f" cartes retournées de 180° avant la dense : décalage médian de la prédiction {np.median(decal):.0f}°, "
          f"{100 * (decal > 150).mean():.0f} % des prédictions changent de sens (> 150°)")

    return dict(erreur_moyenne=float(err.mean()), erreur_mediane=float(np.median(err)),
                erreurs_de_sens=float((err > 150).mean()), filtres=filtres, ablation=ablation,
                pire_ablation=pire, retournement={"decalage_median": float(np.median(decal)),
                                                  "part_changement_de_sens": float((decal > 150).mean())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graines", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    SORTIE.mkdir(exist_ok=True)
    res = {"motifs": partie_A(args.graines, args.epochs), "angle": partie_B()}
    json.dump(res, open(SORTIE / "resultats.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nRésultats écrits dans {SORTIE}/")


if __name__ == "__main__":
    main()
