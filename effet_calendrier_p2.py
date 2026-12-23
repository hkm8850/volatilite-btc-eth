"""Mesurer séparément l'effet du jour de semaine sur les prévisions publiques P2."""
import numpy as np
import pandas as pd
from comparer_har import DATA, OUT, score

REVISION = "19f02f7a9f1db7b349b0a37c6fd68de7defade2e"
URL = f"https://raw.githubusercontent.com/hkm8850/volatilite-btc-eth/{REVISION}/deep_learning/resultats/previsions_validation.csv"


def comparer(fichier):
    pred = pd.read_csv(fichier, index_col="jour_cible_utc", parse_dates=[0])
    y = pd.read_csv(DATA/"y_validation.csv", index_col=0, parse_dates=[0])
    jour = pd.read_csv(DATA/"calendrier_validation.csv", index_col=0, parse_dates=[0]).jour_semaine
    assert y.index.equals(pred.index) and y.index.equals(jour.index)
    assert (pred > 0).all().all() and len(pred)==731
    facteurs = pd.DataFrame(index=pd.Index(range(7),name="jour_semaine"))
    sorties = pd.DataFrame(index=y.loc["2025"].index)
    scores = []
    for col in pred:
        actif, modele = col.split("_",1)
        reel = y[actif+"_cible"]
        # Correction multiplicative centrée. Le niveau géométrique moyen reste inchangé
        # sur 2024. Les facteurs ne sont plus ajustés après le 31/12/2024.
        ecart = np.log(reel.loc["2024"] / pred.loc["2024",col])
        log_effet = ecart.groupby(jour.loc["2024"]).mean() - ecart.mean()
        facteurs[col] = np.exp(log_effet)
        brute = pred.loc["2025",col]
        corrigee = brute * jour.loc["2025"].map(facteurs[col])
        sorties[col+"_initial"] = brute
        sorties[col+"_calendrier"] = corrigee
        for variante, estimation in [("initial",brute), ("calendrier",corrigee)]:
            scores.append(dict(actif=actif, modele=modele, version=variante, n=len(brute),
                               **score(reel.loc["2025"], estimation)))
    facteurs.to_csv(OUT/"P2_facteurs_2024.csv")
    sorties.to_csv(OUT/"P2_comparaison_2025.csv")
    df = pd.DataFrame(scores)
    df.to_csv(OUT/"P2_scores_2025.csv",index=False)
    print(facteurs.round(3))
    print(df.round(5).to_string(index=False))


if __name__=="__main__":
    import sys
    comparer(sys.argv[1] if len(sys.argv)>1 else URL)
