"""Contrôle des 731 dates communes et comparaison appariée sur 2025."""

import numpy as np
import pandas as pd

from .donnees import ACTIFS, RACINE
from .selection import scores

MODELES = ["naif", "HAR", "HAR_enrichi", "LSTM", "CNN_LSTM", "HAR_LSTM"]


def lire(fichier):
    return pd.read_csv(fichier, index_col="jour_cible_utc", parse_dates=[0])


def assembler(dossier):
    ref = lire(RACINE / "modeles_reference/previsions_validation.csv")
    dates = pd.date_range("2024-01-01", "2025-12-31", tz="UTC")
    tableaux = [ref, lire(dossier / "previsions_validation.csv"),
                lire(dossier / "complements_validation.csv")]
    if not all(t.index.equals(dates) for t in tableaux):
        raise ValueError("Dates différentes du calendrier de validation")
    return pd.concat(tableaux, axis=1, verify_integrity=True)


def tableau_scores(df, modeles):
    lignes = []
    for actif in ACTIFS:
        for modele in modeles:
            mesures = scores(df[actif + "_cible"], df[actif + "_" + modele])
            lignes.append(dict(Actif=actif, Modele=modele, Jours=len(df), **mesures))
    return pd.DataFrame(lignes)


def incertitude(df):
    """Écart de QLIKE. Les deux actifs et les modèles sont rééchantillonnés ensemble."""
    def pertes(modele):
        y = df[[a + "_cible" for a in ACTIFS]].to_numpy()
        p = df[[a + "_" + modele for a in ACTIFS]].to_numpy()
        z = (y / p)**2
        return (z - np.log(z) - 1).mean(axis=1)

    n = len(df)
    rng = np.random.default_rng(42)
    lignes = []
    for taille in (7, 14):
        debuts = rng.integers(n, size=(5000, (n + taille - 1) // taille))
        blocs = (debuts[:, :, None] + np.arange(taille)) % n
        tirages = blocs.reshape(len(blocs), -1)[:, :n]
        for ref in ("HAR", "HAR_enrichi"):
            for modele in ("LSTM", "CNN_LSTM", "HAR_LSTM"):
                ecart = pertes(modele) - pertes(ref)
                bas, haut = np.quantile(ecart[tirages].mean(1), [0.025, 0.975])
                lignes.append(dict(modele=modele, reference=ref, bloc=taille,
                                   delta=ecart.mean(), borne_basse=bas, borne_haute=haut))
    return pd.DataFrame(lignes)


def evaluer(dossier):
    df = assembler(dossier)
    tableau_scores(df, ["LSTM", "CNN_LSTM"]).to_csv(dossier / "scores_validation.csv", index=False)
    annees = [tableau_scores(bloc, MODELES).assign(Annee=annee)
              for annee, bloc in df.groupby(df.index.year)]
    pd.concat(annees).to_csv(dossier / "scores_par_annee.csv", index=False)
    incertitude(df.loc["2025"]).to_csv(dossier / "incertitude_2025.csv", index=False)


def comparer_origine(dossier, fichier):
    """Facultatif. Utilise le CSV des réseaux d'origine, révision 19f02f7."""
    df = assembler(dossier).loc["2025"]
    ancien = lire(fichier).loc["2025"]
    if not df.index.equals(ancien.index):
        raise ValueError("Calendriers différents")
    lignes = []
    for actif in ACTIFS:
        y = df[actif + "_cible"]
        samedi = y.index.dayofweek == 5
        for nom in ("LSTM", "CNN_LSTM"):
            for version, table in [("initiale", ancien), ("retenue", df)]:
                p = table[actif + "_" + nom]
                biais = 100 * (p[samedi] - y[samedi]).mean()
                lignes.append(dict(actif=actif, modele=nom, version=version,
                                   biais_samedi_points=biais,
                                   samedis_surestimes=int((p[samedi] > y[samedi]).sum()),
                                   **scores(y, p)))
    pd.DataFrame(lignes).to_csv(dossier / "avant_apres_2025.csv", index=False)
