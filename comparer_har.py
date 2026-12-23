"""Comparaison chronologique des variantes HAR. Aucun accès aux cibles 2026."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "donnees_enrichies"
OUT = ROOT / "resultats_enrichis"
OUT.mkdir(exist_ok=True)
ACTIFS = ["BTC","ETH"]
VARIANTES = ["HAR", "log_HAR", "calendrier", "intrajour", "activite", "deux_actifs",
             "calendrier_recent", "intrajour_recent", "activite_recente", "deux_actifs_recents"]


def lire(nom):
    return pd.concat([pd.read_csv(DATA / f"{nom}_{p}.csv", index_col=0, parse_dates=[0])
                      for p in ("train", "validation")])


def variables(x, actif, variante):
    autre = "ETH" if actif == "BTC" else "BTC"
    niveau = VARIANTES.index(variante)
    if niveau >= 6:
        niveau -= 4
    a = x.filter(regex=f"^{actif}_").rename(columns=lambda c: c[4:])
    b = x.filter(regex=f"^{autre}_").rename(columns=lambda c: c[4:])
    z = a[["vol_1j", "vol_7j", "vol_30j"]].copy()
    if niveau >= 1:
        z = np.log(z)
    if niveau >= 2:
        for col in ["weekend", "lundi", "samedi", "jour_sin", "jour_cos"]:
            z[col] = x[col]
    if niveau >= 3:
        for col in ["vol_1h","vol_6h","moy_abs","amplitude_moy"]:
            z[col] = np.log(a[col].clip(lower=1e-10))
        z["signe"] = a.retour_1j / a.vol_1j
        z["baisse"] = a.part_baisse
        z["pic"] = a.part_pic
    if niveau >= 4:
        z["volume"] = a.volume_relatif
        z["transactions"] = a.transactions_relatives
    if niveau >= 5:
        z["autre_1j"] = np.log(b.vol_1j)
        z["autre_7j"] = np.log(b.vol_7j)
        z["autre_6h"] = np.log(b.vol_6h.clip(lower=1e-10))
        z["comouvement"] = x.comouvement
    return z.to_numpy()


def prevoir(x, y, dates, variante):
    # Moindres carrés récursifs via les sommes X'X et X'y. Pour les variantes
    # récentes, le poids d'une observation est divisé par deux après 365 jours.
    log = variante != "HAR"
    recent = "recent" in variante
    cible = np.log(y) if log else y
    mat = np.column_stack([np.ones(len(x)), x])
    gram = np.zeros((mat.shape[1], mat.shape[1]))
    xy = np.zeros(mat.shape[1])
    yy = 0.
    forecasts = np.full(len(y), np.nan)
    for i, ligne in enumerate(mat):
        if i >= 200:
            beta = np.linalg.solve(gram, xy)
            estimate = ligne @ beta
            if log:
                # Correction de retransformation log-normale estimée sur le passé.
                residu = max((yy - xy @ beta) / gram[0, 0], 0)
                estimate = np.exp(estimate + 0.5 * residu)
            forecasts[i] = max(estimate, 1e-10)
        # La réponse du jour est ajoutée uniquement APRÈS la prévision.
        facteur = 1.
        if recent and i:
            facteur = 0.5 ** ((dates[i] - dates[i-1]).days / 365)
        gram = gram * facteur + np.outer(ligne, ligne)
        xy = xy * facteur + ligne * cible[i]
        yy = yy * facteur + cible[i] ** 2
    return forecasts


def score(y, p):
    assert np.isfinite(p).all() and (p>0).all() and (y>0).all()
    z = (y/p)**2
    return dict(MAE_points=100*np.abs(p-y).mean(), RMSE_points=100*np.sqrt(((p-y)**2).mean()),
                QLIKE=(z-np.log(z)-1).mean())


def main():
    idx = lire("dates")
    dates = idx.index[idx.commun]
    x = lire("X_jours").loc[dates]
    y = lire("y").loc[dates]
    assert len(dates[dates.year < 2024]) == 1512
    assert dates.is_monotonic_increasing and dates.is_unique
    assert dates.max().year == 2025 and x.notna().all().all()
    # Coût de sélection : moyenne des deux MAE relatives au HAR classique.
    def comparer(fin, debut):
        d = dates[dates.year <= fin]
        pred = y.loc[d].copy()
        res = []
        for actif in ACTIFS:
            reel = pred[actif+"_cible"]
            pred[actif+"_naif"] = x.loc[d, actif+"_vol_1j"]
            for nom in VARIANTES:
                z = variables(x.loc[d], actif, nom)
                pred[actif+"_"+nom] = prevoir(z, reel.to_numpy(), d, nom)
            for nom in ["naif"]+VARIANTES:
                sel = d.year >= debut
                res.append(dict(actif=actif, modele=nom, n=int(sel.sum()),
                                **score(reel[sel],pred.loc[sel,actif+"_"+nom])))
        return pd.DataFrame(res), pred.loc[str(debut):].copy()

    interne, _ = comparer(2023, 2021)
    pivot = interne.pivot(index="modele", columns="actif", values="MAE_points")
    cout = (pivot / pivot.loc["HAR"]).mean(axis=1)
    choix = cout.loc[VARIANTES].idxmin()
    interne["choisi"] = interne.modele == choix
    interne.to_csv(OUT / "selection_2021_2023.csv", index=False)
    print("Sélection sur 2021-2023",choix,cout.round(4))
    scores, pred = comparer(2025, 2024)
    reference = pd.read_csv(ROOT / "modeles_reference/previsions_validation.csv", index_col=0, parse_dates=[0])
    pd.testing.assert_frame_equal(pred[reference.columns], reference, check_freq=False, atol=1e-10, rtol=1e-9)
    assert len(pred)==731
    scores["choisi"] = scores.modele == choix
    scores.to_csv(OUT/"scores_validation.csv", index=False)
    detail = []
    for a in ACTIFS:
        pred[a+"_retenu"] = pred[a+"_"+choix]
        for annee, bloc in pred.groupby(pred.index.year):
            for m in ["naif","HAR",choix]:
                detail.append(dict(annee=annee, actif=a, modele=m, n=len(bloc),
                                   **score(bloc[a+"_cible"], bloc[a+"_"+m])))
    pd.DataFrame(detail).to_csv(OUT/"scores_par_annee.csv", index=False)
    pred.to_csv(OUT/"previsions_validation.csv")
    print(scores.round(5).to_string(index=False))
    print(pd.DataFrame(detail).round(5).to_string(index=False))


if __name__=="__main__":
    main()
