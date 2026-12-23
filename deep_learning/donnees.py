"""Préparation des séquences à partir des données communes du groupe."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


RACINE = Path(__file__).resolve().parents[1]
ACTIFS = ["BTC", "ETH"]
PAS_PAR_JOUR = 288


@dataclass
class Donnees:
    jours: pd.DatetimeIndex
    cibles: pd.DataFrame
    intrajournalier: np.ndarray
    journalier: np.ndarray
    volatilite: np.ndarray
    jours_valides: np.ndarray


@dataclass
class Sequences:
    dates: pd.DatetimeIndex
    X_5min: np.ndarray | None
    X_jour: np.ndarray
    veille: np.ndarray
    y: np.ndarray
    jours: int


def charger_donnees(fin="2026-01-01"):
    """Lit le calendrier continu jusqu'à fin (date UTC exclue)."""
    debut = pd.Timestamp("2018-01-01", tz="UTC")
    fin = pd.Timestamp(fin, tz="UTC")
    jours = pd.date_range(debut, fin, freq="D", inclusive="left")
    grille = pd.date_range(debut, fin, freq="5min", inclusive="left")

    fichier = RACINE / "volatilite_realisee" / "rendements_5min.csv"
    if not fichier.exists():
        fichier = RACINE / "donnees_partagees" / "rendements_5min.csv.gz"
    rendements = pd.read_csv(fichier, nrows=len(grille), index_col="ouverture_utc")
    rendements.index = pd.to_datetime(rendements.index, utc=True)
    if not rendements.index.equals(grille):
        raise ValueError("Le calendrier des rendements doit contenir tous les créneaux de cinq minutes.")
    r = rendements[ACTIFS].to_numpy(dtype=np.float64).reshape(-1, PAS_PAR_JOUR, 2)

    # Même définition que dans le notebook 05 : exactement 288 rendements.
    volatilite = np.sqrt(np.sum(r ** 2, axis=1))
    valides = np.isfinite(r).all(axis=(1, 2)) & (volatilite > 0).all(axis=1)

    cibles = pd.read_csv(RACINE / "volatilite_realisee" / "cibles_communes.csv",
                        index_col="jour_cible_utc")
    cibles.index = pd.to_datetime(cibles.index, utc=True)
    cibles = cibles.loc[cibles.index < fin].copy()
    if not cibles.index.is_unique or not cibles.index.is_monotonic_increasing:
        raise ValueError("Les dates des cibles doivent être uniques et triées.")
    positions = jours.get_indexer(cibles.index)
    if (positions < 0).any():
        raise ValueError("Une cible est hors du calendrier des rendements.")
    np.testing.assert_allclose(volatilite[positions],
                               cibles[["BTC_cible", "ETH_cible"]].to_numpy(),
                               rtol=1e-8, atol=1e-12)

    # Deux variables par actif, dans le même ordre aux deux fréquences.
    # A cinq minutes : rendement signé et amplitude absolue.
    # A la journée : rendement total et log de la volatilité réalisée.
    intrajournalier = np.stack([r[:, :, 0], np.abs(r[:, :, 0]),
                               r[:, :, 1], np.abs(r[:, :, 1])], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        journalier = np.stack([r[:, :, 0].sum(axis=1), np.log(volatilite[:, 0]),
                              r[:, :, 1].sum(axis=1), np.log(volatilite[:, 1])], axis=-1)

    return Donnees(jours, cibles, intrajournalier.astype(np.float32),
                   journalier.astype(np.float32), volatilite, valides)


def construire_sequences(donnees, jours=7, inclure_5min=True):
    """Pour une cible D, conserve strictement la fenêtre [D-jours, D)."""
    if jours < 1:
        raise ValueError("La fenêtre doit comporter au moins un jour.")
    positions = donnees.jours.get_indexer(donnees.cibles.index)
    positions = np.array([p for p in positions if p >= jours
                          and donnees.jours_valides[p-jours:p].all()], dtype=int)
    if not len(positions):
        raise ValueError("Aucune fenêtre complète pour cette durée.")
    dates = donnees.jours[positions].rename("jour_cible_utc")
    X_jour = np.stack([donnees.journalier[p-jours:p] for p in positions])
    X_5min = None
    if inclure_5min:
        X_5min = np.stack([donnees.intrajournalier[p-jours:p].reshape(-1, 4)
                           for p in positions])
        assert X_5min.shape[1] == jours * PAS_PAR_JOUR
        assert np.isfinite(X_5min).all()
    y = donnees.cibles.loc[dates, ["BTC_cible", "ETH_cible"]].to_numpy(dtype=np.float32)
    veille = donnees.volatilite[positions - 1].astype(np.float32)
    assert np.isfinite(X_jour).all()
    assert np.isfinite(y).all() and (y > 0).all()
    assert (veille > 0).all()
    return Sequences(dates, X_5min, X_jour, veille, y, jours)


def bilan_sequences(sequences):
    partitions = pd.Series("train", index=sequences.dates)
    partitions.loc[sequences.dates.year >= 2024] = "validation"
    partitions.loc[sequences.dates.year >= 2026] = "test"
    return partitions.value_counts(sort=False).rename("Jours utilisables")


def ajouter_volumes(donnees, sequences):
    """Ajoute les volumes USDT des deux actifs pour l'expérience complémentaire."""
    grille = pd.date_range(donnees.jours[0], periods=len(donnees.jours) * PAS_PAR_JOUR, freq="5min")
    volumes = []
    for actif in ACTIFS:
        fichier = RACINE / "donnees_nettoyees" / f"{actif}_5min.csv"
        if not fichier.exists():
            fichier = RACINE / "donnees_partagees" / f"{actif}_5min.csv.gz"
        table = pd.read_csv(fichier, nrows=len(grille), usecols=["Heure", "Volume_USDT"])
        heures = pd.DatetimeIndex(pd.to_datetime(table["Heure"], utc=True))
        if not heures.equals(grille):
            raise ValueError(f"Calendrier du volume {actif} incorrect.")
        volume = table["Volume_USDT"].to_numpy(dtype=np.float64)
        if (volume[np.isfinite(volume)] < 0).any():
            raise ValueError(f"Volume négatif pour {actif}.")
        volumes.append(np.log1p(volume).astype(np.float32))

    volumes = np.stack(volumes, axis=1).reshape(-1, PAS_PAR_JOUR, 2)
    positions = donnees.jours.get_indexer(sequences.dates)
    n = sequences.jours
    valides = np.isfinite(volumes).all(axis=(1, 2))
    masque = np.array([valides[p-n:p].all() for p in positions])
    X_volume = np.stack([volumes[p-n:p].reshape(-1, 2) for p in positions[masque]])
    X = np.concatenate([sequences.X_5min[masque], X_volume], axis=2)
    return Sequences(sequences.dates[masque], X, sequences.X_jour[masque],
                     sequences.veille[masque], sequences.y[masque], n)
