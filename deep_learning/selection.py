"""Comparaisons à graine et dates fixes sur 2024."""

from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .apprentissage import choisir_epoques, prevoir_annee
from .donnees import ACTIFS
from .modeles import Config


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("Échantillons différents ou vides")
    if not (np.isfinite(p).all() and (p > 0).all() and np.isfinite(y).all() and (y > 0).all()):
        raise ValueError("Volatilités manquantes ou non positives")
    z = (y / p)**2
    return dict(MAE_points=100 * np.mean(np.abs(y - p)),
                RMSE_points=100 * np.sqrt(np.mean((y - p)**2)),
                QLIKE=np.mean(z - np.log(z) - 1))


def candidats():
    for nom in ("LSTM", "CNN_LSTM", "HAR_LSTM"):
        c = Config(modele=nom)
        yield "reference", c
        for poids in (0.25, 0.75, 1.):
            yield f"qlike_{poids:g}", replace(c, poids_qlike=poids)
        yield "petit", replace(c, unites=8)
        yield "capacite", replace(c, unites=24)
        yield "regularisation", replace(c, dropout=0.30)
        yield "taux", replace(c, taux=0.0015)
        yield "7_jours", replace(c, jours=7)
        yield "30_jours", replace(c, jours=30)
        yield "volumes", replace(c, variables="volume")
        if nom != "HAR_LSTM":
            yield "sans_calendrier", replace(c, calendrier=False)
            yield "base", replace(c, variables="base")
            yield "mono", replace(c, mono=True)
    for nom in ("Attention", "Transformer"):
        yield "reference", Config(modele=nom)


def selectionner(marche, har, dossier):
    bilan = []
    for essai, config in candidats():
        epoques = choisir_epoques(marche, har, config)
        p, _ = prevoir_annee(marche, har, config, 2024, epoques, [42])
        reel = marche.vol[marche.jours.get_indexer(p.index)]
        lignes = [scores(reel[:, i], p[a].to_numpy()) for i, a in enumerate(ACTIFS)]
        moyenne = np.mean([s["QLIKE"] for s in lignes])
        print(f"{config.modele:12} {essai:18} {epoques}  QLIKE {moyenne:.5f}", flush=True)
        for a, s in zip(ACTIFS, lignes):
            bilan.append(dict(essai=essai, **asdict(config), actif=a, **s,
                              moyenne_QLIKE=moyenne, epoques="/".join(map(str, epoques))))
    pd.DataFrame(bilan).to_csv(dossier / "selection_2024.csv", index=False)
    return pd.DataFrame(bilan)


def retenir(table):
    """Les modèles mono-actif, l'attention et le Transformer sont des témoins."""
    reglage = {}
    for nom in ("LSTM", "CNN_LSTM", "HAR_LSTM"):
        multi = table[(table.modele == nom) & ~table.mono]
        ligne = multi.loc[multi.moyenne_QLIKE.idxmin()]
        config = next(c for essai, c in candidats()
                      if c.modele == nom and essai == ligne.essai)
        reglage[nom] = dict(config=asdict(config), epoques=[int(ligne.epoques)])
    return dict(graines=[42, 17, 91], mois=12, modeles=reglage)
