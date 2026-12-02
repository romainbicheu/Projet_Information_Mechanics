"""
Ré-analyse SANS réentraînement des modèles produits par experience_profondeur.py.

Recharge tous les modèles de <dossier>/modeles/, puis recalcule avec la version actuelle
de experience_profondeur.py :
  - erreurs sur val / test, erreur et pente locale par tranche de distance,
  - nouveau critère L*(d) et ajustements,
  - images de référence (corrigées), figures de démo, cartes, filtres, champ récepteur,
  - variation de forme des filtres : les filtres de DÉPART sont recréés à l'identique
    en recréant chaque modèle avec la même graine qu'à l'entraînement (vérifié via β).
Seule de l'inférence est faite : quelques minutes au lieu de plusieurs heures.

À lancer dans le même dossier que experience_profondeur.py, avec le MÊME dataset3
que celui de l'entraînement.

Utilisation :
  python reanalyser.py                                  # dossier resultats_profondeur/
  python reanalyser.py --dossier resultats_controle     # un autre dossier de résultats
"""

import argparse
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

import experience_profondeur as E

MOTIF = re.compile(r"L(\d+)_w(\d+)_(libre|symetrique|antisymetrique)_(aleatoire|diffusion)_s(\d+)\.keras")


def main(dossier):
    E.SORTIE = Path(dossier)                    # les figures sont réécrites dans ce dossier
    for sous in ("filtres", "cartes", "demo"):
        (E.SORTIE / sous).mkdir(parents=True, exist_ok=True)

    fichiers = sorted((E.SORTIE / "modeles").glob("*.keras"))
    modeles = []
    for f in fichiers:
        m = MOTIF.fullmatch(f.name)
        if m:
            L, w, ct, it, s = m.groups()
            modeles.append({"fichier": f, "profondeur": int(L), "noyau": int(w),
                            "contrainte": ct, "init": it, "graine": int(s)})
    if not modeles:
        raise SystemExit(f"Aucun modèle trouvé dans {E.SORTIE / 'modeles'}")
    print(f"{len(modeles)} modèles trouvés dans {E.SORTIE / 'modeles'}")

    X_val, d_val, _, _ = E.charger("val")
    X_test, d_test, pts_test, (d_min, d_max) = E.charger("test")
    D_NORM = float(d_max)
    bins = np.arange(np.floor(d_min), np.ceil(d_max) + 2, 2.0)
    tranche = np.digitize(d_test, bins) - 1
    idx_ex = [int(np.argmin(np.abs(d_test - v))) for v in E.DISTANCES_EXEMPLES]
    X_ref, pts_ref, d_ref = E.images_reference(E.DISTANCES_REF)

    configs = sorted({(m["noyau"], m["contrainte"], m["init"]) for m in modeles},
                     key=lambda c: (c[0], ["libre", "symetrique", "antisymetrique"].index(c[1]),
                                    c[2]))
    ordre_de = {c: i for i, c in enumerate(configs)}

    # ---------- 1er passage : métriques de tous les modèles ----------
    resultats = []
    for i, m in enumerate(sorted(modeles, key=lambda m: (ordre_de[(m["noyau"], m["contrainte"],
                                                                     m["init"])],
                                                          m["profondeur"], m["graine"]))):
        L, w, ct, it, s = m["profondeur"], m["noyau"], m["contrainte"], m["init"], m["graine"]
        model = keras.models.load_model(m["fichier"])
        pad = model.get_layer("bordure").padding[0][0]

        # Filtres de départ recréés avec la même graine qu'à l'entraînement
        tf.keras.utils.set_random_seed(E.GRAINE + 1000 * s + L)
        k_init = E.noyaux(E.create_model(L, w, pad, ct, it), L)
        k = E.noyaux(model, L)

        pred_val = model.predict(X_val, verbose=0)[:, 0] * D_NORM
        pred = model.predict(X_test, verbose=0)[:, 0] * D_NORM
        err = np.abs(pred - d_test)
        r = {
            "nom": m["fichier"].stem, "variante": f"w{w} {ct} {it}", "ordre": ordre_de[(w, ct, it)],
            "profondeur": L, "noyau": w, "contrainte": ct, "init": it, "graine": s,
            "champ_recepteur_px": L * (w - 1) + 1,
            "mae_val_px": float(np.mean(np.abs(pred_val - d_val))),
            "mae_px": float(err.mean()),
            "precision": float((err <= E.TOLERANCE_PX).mean()),
            "mae_par_tranche": [float(err[tranche == b].mean()) if np.any(tranche == b) else None
                                for b in range(len(bins) - 1)],
            "pente_par_tranche": E.pentes_locales(pred, d_test, bins),
            "beta": [E.beta(F) for F in k],
            "beta_init": [E.beta(F) for F in k_init],
            "variation_forme": [float(np.linalg.norm(F / np.linalg.norm(F) - F0 / np.linalg.norm(F0)))
                                for F, F0 in zip(k, k_init)],
            "pad": int(pad),
            "fichier": str(m["fichier"]),
            "retenu": False,
        }
        resultats.append(r)
        print(f"[{i+1}/{len(modeles)}] {r['nom']} : test {r['mae_px']:.2f} px | "
              f"β {np.mean(r['beta_init']):.2f} -> {np.mean(r['beta']):.2f} | "
              f"variation de forme {np.mean(r['variation_forme']):.2f}")
        keras.backend.clear_session()

    # ---------- Modèle retenu par (variante, profondeur) : meilleure validation ----------
    for v in {r["variante"] for r in resultats}:
        for L in {r["profondeur"] for r in resultats if r["variante"] == v}:
            groupe = [r for r in resultats if r["variante"] == v and r["profondeur"] == L]
            min(groupe, key=lambda r: r["mae_val_px"])["retenu"] = True

    # ---------- 2e passage : figures des modèles retenus ----------
    demo_par_v = {}
    for r in sorted([r for r in resultats if r["retenu"]], key=lambda r: (r["ordre"], r["profondeur"])):
        L, w, v, pad = r["profondeur"], r["noyau"], r["variante"], r["pad"]
        model = keras.models.load_model(r["fichier"])
        pred_ref = model.predict(X_ref, verbose=0)[:, 0] * D_NORM
        demo_par_v.setdefault(v, {"noyau": w, "demo": {}})["demo"][L] = {
            "cartes": E.calc_cartes(model, L, w, pad, X_ref), "pred": pred_ref}
        r["references"] = {f"{d:g}": round(float(p), 2) for d, p in zip(d_ref, pred_ref)}
        r["champ_effectif"] = E.reponse_impulsionnelle(model, L, w)
        titre = f"profondeur {L}, {v}"
        base = f"L{L:02d}_w{w}_{r['contrainte']}_{r['init']}"
        E.plot_filtres_modele(model, L, w, titre, E.SORTIE / "filtres" / f"{base}.png")
        X_c = np.concatenate([X_test[idx_ex], X_ref])
        E.plot_cartes(E.calc_cartes(model, L, w, pad, X_c), L, w, X_c,
                      np.concatenate([pts_test[idx_ex], pts_ref]),
                      np.concatenate([d_test[idx_ex], d_ref]), titre,
                      E.SORTIE / "cartes" / f"{base}.png")
        print(f"figures : {base}  —  références : " + "  ".join(
            f"d={d:g} -> {p:.1f}{' ✓' if abs(p - d) <= E.TOLERANCE_PX else ' ✗'}"
            for d, p in zip(d_ref, pred_ref)))
        keras.backend.clear_session()

    # ---------- Bilans ----------
    print("\nAjustement de la profondeur nécessaire L*(d) :")
    bilan = E.plot_bilan(resultats, d_test, d_min, d_max, bins)
    for v, dv in demo_par_v.items():
        for k, d in enumerate(d_ref):
            E.plot_demo_reference(k, float(d), pts_ref, X_ref, dv["demo"], dv["noyau"], d_min, d_max,
                                  v, E.SORTIE / "demo" / f"reference_d{int(d):02d}_{v.replace(' ', '_')}.png")
    E.plot_bilan_references(demo_par_v, d_ref, d_min, d_max, E.SORTIE / "bilan_references.png")
    for r in resultats:
        r.pop("fichier", None)
    E.sauver_json(resultats, bins, bilan)

    print("\nRésumé (test, modèle retenu = meilleure validation parmi les graines) :")
    print(f"{'variante':>24} | {'L':>3} | {'MAE ret.':>8} | {'MAE méd.':>8} | {'±1 px':>6} | "
          f"β init -> β | variation forme")
    for v in E.variantes(resultats):
        for r in E.retenus(resultats, v):
            med = np.median([x["mae_px"] for x in resultats
                             if x["variante"] == v and x["profondeur"] == r["profondeur"]])
            print(f"{v:>24} | {r['profondeur']:>3} | {r['mae_px']:8.2f} | {med:8.2f} | "
                  f"{100*r['precision']:5.1f}% | {np.mean(r['beta_init']):.2f} -> "
                  f"{np.mean(r['beta']):.2f} | {np.mean(r['variation_forme']):.2f}")
    print(f"\nFigures et résultats réécrits dans {E.SORTIE}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Ré-analyse des modèles sans réentraînement")
    p.add_argument("--dossier", default="resultats_profondeur",
                   help="dossier de résultats contenant modeles/")
    main(p.parse_args().dossier)