"""Référence pour les résidus, adaptée de comparer_har.py (branche donnees-enrichies).

La variante deux_actifs_recents est reconstruite ici pour disposer aussi de
prévisions chronologiques pendant l'apprentissage, avant janvier 2024.
"""

import numpy as np
import pandas as pd

from .donnees import ACTIFS, VARIABLES, indices


def facteurs(marche, actif):
    jours = marche.jours
    a, b = [pd.DataFrame(marche.journalier[:, j], index=jours, columns=VARIABLES)
            for j in (actif, 1 - actif)]
    semaine = jours.dayofweek
    angle = 2 * np.pi * semaine / 7
    calendrier = np.column_stack([np.ones(len(jours)), semaine >= 5, semaine == 0,
                                  semaine == 5, np.sin(angle), np.cos(angle)])
    # Ces colonnes décrivent un jour observé. Un seul décalage à la fin.
    valeurs = [
        np.log(a.vol), np.log(a.vol.rolling(7).mean()), np.log(a.vol.rolling(30).mean()),
        np.log(a.vol_1h.clip(lower=1e-10)), np.log(a.vol_6h.clip(lower=1e-10)),
        np.log(a.moy_abs), np.log(a.amplitude), a.rendement / a.vol,
        a.part_baisse, a.part_pic, a.volume - a.volume.rolling(7).mean(),
        a.transactions - a.transactions.rolling(7).mean(), np.log(b.vol),
        np.log(b.vol.rolling(7).mean()), np.log(b.vol_6h.clip(lower=1e-10)),
        marche.comouvement,
    ]
    retard = pd.DataFrame(np.column_stack(valeurs)).shift(1)
    return np.column_stack([calendrier, retard])


def previsions_har(marche):
    """Prédit D avant d'intégrer sa réponse aux moindres carrés pondérés."""
    pos, _ = indices(marche, 30, cible_requise=False)
    previsions = np.full_like(marche.vol, np.nan)
    for j in range(len(ACTIFS)):
        x = facteurs(marche, j)
        gram = np.zeros((x.shape[1], x.shape[1]))
        xy = np.zeros(x.shape[1])
        yy = 0.
        nb = dernier = 0
        for i in pos:
            if nb >= 200:
                beta = np.linalg.solve(gram, xy)
                variance = max(0., (yy - xy @ beta) / gram[0, 0])
                previsions[i, j] = np.exp(x[i] @ beta + variance / 2)
            if not np.isfinite(marche.vol[i]).all():
                continue
            y = np.log(marche.vol[i, j])
            poids = 0.5 ** ((i - dernier) / 365)
            gram = poids * gram + np.outer(x[i], x[i])
            xy = poids * xy + x[i] * y
            yy = poids * yy + y**2
            dernier = i
            nb += 1
    return previsions
