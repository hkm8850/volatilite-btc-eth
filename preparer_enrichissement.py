"""Jeux de données complémentaires. Exécution depuis la racine du dépôt."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "donnees_enrichies"
OUT.mkdir(exist_ok=True)
ACTIFS = ("BTC", "ETH")
JOURS = pd.date_range("2018-01-01", "2026-12-15", tz="UTC", name="jour_cible_utc")
GRILLE = pd.date_range(JOURS[0], periods=288 * len(JOURS), freq="5min", name="ouverture_utc")
PHASES = {"train": (2018, 2023), "validation": (2024, 2025), "test": (2026, 2026)}
CAL = ["weekend", "lundi", "samedi", "jour_sin", "jour_cos"]


def lire(nom, chemin):
    f = ROOT / chemin / (nom + ".csv")
    if not f.exists():
        f = ROOT / "donnees_partagees" / (nom + ".csv.gz")
    return pd.read_csv(f, index_col=0, parse_dates=[0])


def par_jour(s):
    return s.to_numpy().reshape(-1, 288)


def calculer(actif, df, r):
    """Les agrégats locaux du jour ne deviennent disponibles que le lendemain."""
    a = par_jour(r)
    complet = np.isfinite(a).all(axis=1)
    rv = np.sqrt((a**2).sum(axis=1))
    v = pd.Series(rv, index=JOURS)
    assert (v.dropna() > 0).all()
    volume = par_jour(df.Volume_USDT).sum(axis=1)
    transactions = par_jour(df.Transactions).sum(axis=1)
    amplitude = np.log(df.High / df.Low)
    b = pd.DataFrame(index=JOURS)
    b["vol_1j"] = v
    b["vol_7j"] = v.rolling(7).mean()
    b["vol_30j"] = v.rolling(30).mean()
    b["vol_3j"] = v.rolling(3).mean()
    b["vol_14j"] = v.rolling(14).mean()
    b["vol_meme_jour"] = v.shift(6)
    b["vol_1h"] = np.sqrt((a[:, -12:]**2).sum(axis=1))
    b["vol_6h"] = np.sqrt((a[:, -72:]**2).sum(axis=1))
    b["part_baisse"] = (np.minimum(a, 0)**2).sum(axis=1) / rv**2
    b["part_pic"] = (a**2).max(axis=1) / rv**2
    b["retour_1j"] = a.sum(axis=1)
    b["retour_6h"] = a[:, -72:].sum(axis=1)
    b["moy_abs"] = np.abs(a).mean(axis=1)
    b["amplitude_moy"] = par_jour(amplitude).mean(axis=1)
    b["log_volume"] = np.log1p(volume)
    b["log_transactions"] = np.log1p(transactions)
    b.loc[~complet] = np.nan
    b["volume_relatif"] = b.log_volume - b.log_volume.rolling(7).mean()
    b["transactions_relatives"] = b.log_transactions - b.log_transactions.rolling(7).mean()
    # Tous les canaux sont connus à la clôture de la bougie. Aucun centrage futur.
    seq = pd.DataFrame(index=GRILLE)
    seq["r"] = r
    seq["abs_r"] = r.abs()
    seq["amplitude"] = amplitude
    seq["log_usdt"] = np.log1p(df.Volume_USDT)
    seq["log_trades"] = np.log1p(df.Transactions)
    return b.shift(1).add_prefix(actif + "_"), seq.add_prefix(actif + "_"), v


def construire():
    r = lire("rendements_5min", "volatilite_realisee")
    assert r.index.equals(GRILLE)
    x = pd.DataFrame(index=JOURS)
    x["weekend"] = (JOURS.dayofweek >= 5).astype(int)
    x["lundi"] = (JOURS.dayofweek == 0).astype(int)
    x["samedi"] = (JOURS.dayofweek == 5).astype(int)
    x["jour_sin"] = np.sin(2*np.pi*JOURS.dayofweek/7)
    x["jour_cos"] = np.cos(2*np.pi*JOURS.dayofweek/7)
    s = pd.DataFrame(index=GRILLE)
    v = pd.DataFrame(index=JOURS)
    for actif in ACTIFS:
        df = lire(actif + "_5min", "donnees_nettoyees")
        assert df.index.equals(GRILLE)
        np.testing.assert_allclose(r[actif], np.log(df.Close / df.Close.shift()), atol=1e-14)
        features, seq, v[actif] = calculer(actif, df, r[actif])
        x = x.join(features)
        s = s.join(seq)
    prod = (par_jour(r.BTC) * par_jour(r.ETH)).sum(axis=1)
    x["comouvement"] = pd.Series(prod / (v.BTC * v.ETH), index=JOURS).shift(1)
    x["rapport_vol"] = x.ETH_vol_1j / x.BTC_vol_1j
    angle = 2*np.pi*(GRILLE.hour * 60 + GRILLE.minute) / 1440
    s["heure_sin"] = np.sin(angle)
    s["heure_cos"] = np.cos(angle)
    s["weekend"] = (GRILLE.dayofweek >= 5).astype(int)
    original = lire("volatilite_quotidienne", "volatilite_realisee")
    assert original.index.equals(JOURS)
    np.testing.assert_allclose(v, original, atol=1e-12)
    # Les cibles ne sont jamais intégrées à X. La fenêtre se termine strictement avant D.
    journal = pd.DataFrame(index=JOURS)
    journal["debut_7j_utc"] = JOURS - pd.Timedelta(days=7)
    journal["debut_14j_utc"] = JOURS - pd.Timedelta(days=14)
    journal["fin_exclue_utc"] = JOURS
    journal["cible_complete"] = v.notna().all(axis=1)
    presents = pd.Series(s.notna().all(axis=1).to_numpy().reshape(-1,288).all(axis=1), index=JOURS)
    for k in (7,14):
        journal[f"sequence_{k}j"] = presents.shift(1).rolling(k).sum().eq(k)
    journal["tabulaire_30j"] = x.notna().all(axis=1)
    journal["commun"] = journal.cible_complete & journal.sequence_14j & journal.tabulaire_30j
    assert (journal.tabulaire_30j == v.notna().all(axis=1).shift().rolling(30).sum().eq(30)).all()
    assert not np.isinf(x.to_numpy()).any() and not np.isinf(s.to_numpy()).any()
    return x, s, original.add_suffix("_cible").rename_axis("jour_cible_utc"), journal


def exporter(x, s, y, journal):
    # Le fichier de test ne contient pas les réponses du test.
    for phase, (debut, fin) in PHASES.items():
        dates = JOURS[(JOURS.year >= debut) & (JOURS.year <= fin)]
        idx = journal.loc[dates].copy()
        idx.to_csv(OUT / f"dates_{phase}.csv")
        x.loc[dates].to_csv(OUT / f"X_jours_{phase}.csv")
        # Entrées de contexte séparées pour les séquences de la personne 2.
        contexte = x.loc[dates, CAL].copy()
        contexte["jour_semaine"] = dates.dayofweek
        contexte.to_csv(OUT / f"calendrier_{phase}.csv")
        if phase != "test":
            y.loc[dates].to_csv(OUT / f"y_{phase}.csv")
        print(phase, idx[["cible_complete","sequence_7j","commun"]].sum().to_dict(), flush=True)
    # Lots annuels sans chevauchement. Le dernier jour de test n'est jamais une entrée.
    for an in range(2018, 2027):
        part = s.loc[str(an)]
        part = part.loc[part.index < JOURS[-1]]
        part.to_csv(OUT / f"X_5min_{an}.csv.gz", float_format="%.8g",
                    compression={"method":"gzip", "compresslevel":3, "mtime":0})
    # Une ligne par jour observé pour le LSTM, sans fenêtre mensuelle obligatoire.
    observations = pd.DataFrame(index=JOURS[:-1])
    for actif in ACTIFS:
        for champ in ["vol_1j","vol_6h","moy_abs","retour_1j","log_volume","part_baisse"]:
            col = actif+"_"+champ
            observations[col] = x[col].iloc[1:].to_numpy()
    observations.index.name = "jour_observe_utc"
    observations.to_csv(OUT / "observations_LSTM.csv")


if __name__ == "__main__":
    exporter(*construire())
