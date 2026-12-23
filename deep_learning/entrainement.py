"""Abdellaoui Mohamed Khalil — Modèles retenus pour la partie 2.

A lancer depuis la racine du dépôt : python -m deep_learning.entrainement
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .donnees import ACTIFS, charger_donnees, construire_sequences
from .modeles import entrainer, predire


RESULTATS = Path(__file__).resolve().parent / "resultats"


def appareil_calcul(choix="auto"):
    if choix == "auto":
        choix = "cuda" if torch.cuda.is_available() else "cpu"
    appareil = torch.device(choix)
    if appareil.type == "cpu":
        torch.set_num_threads(4)
    return appareil


def charger_parametres():
    return json.loads((RESULTATS / "parametres.json").read_text(encoding="utf-8"))


def periodes_validation(cadence):
    mois = 3 if cadence == "trimestrielle" else 6
    jours = pd.date_range("2024-01-01", "2026-01-01", freq=f"{mois}MS")
    return [(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")) for a, b in zip(jours[:-1], jours[1:])]


def prevoir_bloc(sequences, famille, parametres, debut, fin, appareil):
    """Apprend sur les dates antérieures au bloc et prévoit le bloc suivant."""
    candidat = parametres["candidat"]
    train = sequences.dates < pd.Timestamp(debut, tz="UTC")
    bloc = (sequences.dates >= pd.Timestamp(debut, tz="UTC")) & (sequences.dates < pd.Timestamp(fin, tz="UTC"))
    assert train.any() and bloc.any()
    frequence = "jour" if famille == "LSTM" else "5min"
    X = sequences.X_jour if famille == "LSTM" else sequences.X_5min
    journalier = sequences.X_jour if candidat["architecture"] == "CNN-LSTM-multiechelle" else None
    jour_train = journalier[train] if journalier is not None else None
    jour_bloc = journalier[bloc] if journalier is not None else None
    X_train, veille_train, y_train = X[train], sequences.veille[train], sequences.y[train]
    X_bloc, veille_bloc = X[bloc], sequences.veille[bloc]

    predictions, journaux = [], []
    for graine in parametres["graines"]:
        debut_calcul = time.perf_counter()
        resultat = entrainer(X_train, veille_train, y_train, candidat["architecture"], frequence, appareil,
                             epoques=parametres["epoques"], perte=candidat["perte"], taux=candidat["taux"],
                             unites=candidat["unites"], dropout=candidat["dropout"], graine=graine,
                             journalier=jour_train)
        predictions.append(predire(resultat, X_bloc, veille_bloc, jour_bloc))
        duree = round(time.perf_counter() - debut_calcul, 2)
        journaux.append({"candidat": candidat["nom"], "graine": graine, "debut_previsions": debut,
                         "fin_previsions_exclue": fin, "dernier_jour_appris": str(sequences.dates[train][-1]),
                         "jours_apprentissage": int(train.sum()), "jours_prevus": int(bloc.sum()),
                         "epoques": parametres["epoques"], "parametres": sum(p.numel() for p in resultat.modele.parameters()),
                         "duree_secondes": duree, "famille": famille})
        print(f"{famille} | {debut} | graine {graine} | {duree:.1f} s", flush=True)

    # Pour le CNN-LSTM, on moyenne les trois variances puis on obtient la volatilité.
    valeurs = predictions[0]
    if len(predictions) > 1:
        valeurs = np.sqrt(np.mean(np.asarray(predictions, dtype=np.float64) ** 2, axis=0))
    previsions = pd.DataFrame(valeurs, index=sequences.dates[bloc], columns=[f"{a}_{famille}" for a in ACTIFS])
    return previsions, journaux


def calculer_scores(previsions, cibles):
    lignes = []
    for actif in ACTIFS:
        reel = cibles.loc[previsions.index, actif + "_cible"].to_numpy(dtype=np.float64)
        for modele in ["LSTM", "CNN_LSTM"]:
            estime = previsions[actif + "_" + modele].to_numpy(dtype=np.float64)
            erreur = estime - reel
            z = (reel / estime) ** 2
            lignes.append({"Actif": actif, "Modele": modele, "Jours": len(reel),
                           "MAE_points": 100 * np.mean(np.abs(erreur)),
                           "RMSE_points": 100 * np.sqrt(np.mean(erreur ** 2)),
                           "QLIKE": np.mean(z - np.log(z) - 1)})
    return pd.DataFrame(lignes)


def executer(appareil, test=False):
    """Reproduit les prévisions des deux configurations sélectionnées."""
    config = charger_parametres()
    donnees = charger_donnees("2026-12-16" if test else "2026-01-01")
    sequences = construire_sequences(donnees, config["fenetre_jours"])
    predictions, journaux = [], []
    for famille, parametres in config["modeles"].items():
        bornes = [("2026-01-01", "2026-12-16")] if test else periodes_validation(parametres["cadence_validation"])
        blocs = []
        for debut, fin in bornes:
            p, journal = prevoir_bloc(sequences, famille, parametres, debut, fin, appareil)
            blocs.append(p)
            journaux.extend(journal)
        predictions.append(pd.concat(blocs))
    previsions = pd.concat(predictions, axis=1).sort_index()
    assert previsions.index.is_unique and np.isfinite(previsions).all().all() and (previsions > 0).all().all()
    suffixe = "test" if test else "validation"
    previsions.to_csv(RESULTATS / f"previsions_{suffixe}.csv", index_label="jour_cible_utc")
    pd.DataFrame(journaux).to_csv(RESULTATS / f"entrainements_{suffixe}.csv", index=False)
    if not test:
        calculer_scores(previsions, donnees.cibles).to_csv(RESULTATS / "scores_validation.csv", index=False)
    return previsions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--appareil", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--test", action="store_true", help="Test 2026 après décision de l'équipe.")
    args = parser.parse_args()
    previsions = executer(appareil_calcul(args.appareil), test=args.test)
    print("Jours prévus :", len(previsions))
