"""Observations datées à leur clôture. Les fenêtres excluent le jour prédit."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
ACTIFS = ("BTC", "ETH")
PAS = 288
VARIABLES = ("vol", "rendement", "vol_6h", "vol_1h", "moy_abs", "amplitude",
             "part_baisse", "part_pic", "volume", "transactions")


@dataclass
class Marche:
    jours: pd.DatetimeIndex
    vol: np.ndarray           # jour, actif
    journalier: np.ndarray    # jour, actif, variable
    intra: np.ndarray         # jour, créneau, actif, variable
    comouvement: np.ndarray


def charger(fin="2026-01-01"):
    """Lit les trois CSV de la partie 1 jusqu'à la borne UTC exclue."""
    jours = pd.date_range("2018-01-01", fin, inclusive="left", tz="UTC",
                          name="jour_cible_utc")
    grille = pd.date_range(jours[0], periods=PAS * len(jours), freq="5min")

    def lire(nom, colonnes=None):
        fichier = RACINE / "donnees_partagees" / (nom + ".csv.gz")
        df = pd.read_csv(fichier, usecols=colonnes, nrows=len(grille),
                         index_col=0, parse_dates=[0])
        if not df.index.equals(grille):
            raise ValueError(f"Grille UTC incorrecte pour {nom}")
        return df

    ret = lire("rendements_5min")[list(ACTIFS)].to_numpy().reshape(-1, PAS, 2)
    vol = np.sqrt((ret ** 2).sum(axis=1))
    quotidien, intra = [], []
    for i, actif in enumerate(ACTIFS):
        df = lire(actif + "_5min", ["Heure", "High", "Low", "Volume_USDT", "Transactions"])
        amplitude = np.log(df.High / df.Low).to_numpy().reshape(-1, PAS)
        usdt = df.Volume_USDT.to_numpy().reshape(-1, PAS)
        transactions = df.Transactions.to_numpy(dtype=float).reshape(-1, PAS)
        r, v = ret[:, :, i], vol[:, i]
        quotidien.append(np.column_stack([
            v, r.sum(1), np.linalg.norm(r[:, -72:], axis=1),
            np.linalg.norm(r[:, -12:], axis=1), np.abs(r).mean(1), amplitude.mean(1),
            (np.minimum(r, 0) ** 2).sum(1) / v**2, (r**2).max(1) / v**2,
            np.log1p(usdt.sum(1)), np.log1p(transactions.sum(1)),
        ]))
        intra.append(np.stack([r, np.abs(r)], axis=-1).astype("float32"))

    cov = (ret[:, :, 0] * ret[:, :, 1]).sum(1)
    return Marche(jours, vol, np.stack(quotidien, axis=1),
                  np.stack(intra, axis=2), cov / vol.prod(axis=1))


def indices(marche, duree, *, cible_requise=True):
    """Renvoie les positions de D et les indices de [D-durée, D[ sans combler les trous."""
    if duree <= 0:
        raise ValueError("Durée non positive")
    pos = np.arange(duree, len(marche.jours))
    passe = pos[:, None] - np.arange(duree, 0, -1)
    complet = np.isfinite(marche.journalier).all(axis=(1, 2)) & (marche.vol > 0).all(1)
    masque = complet[passe].all(1)
    if cible_requise:
        masque &= np.isfinite(marche.vol[pos]).all(1) & (marche.vol[pos] > 0).all(1)
    return pos[masque], passe[masque]


def entrees_jour(marche, actifs, variables):
    """Les variables de niveau sont logarithmiques, le rendement est signé."""
    x = marche.journalier[:, list(actifs)].copy()
    x[:, :, 1] /= x[:, :, 0]
    for j in (0, 2, 3, 4, 5):
        x[:, :, j] = np.log(x[:, :, j].clip(min=1e-10))
    n = {"base": 2, "marche": 8, "volume": 10}[variables]
    return x[:, :, :n].reshape(len(x), -1)
