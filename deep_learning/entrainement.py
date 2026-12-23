"""Exécuter depuis la racine avec python -m deep_learning.entrainement."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .apprentissage import prevoir_annee
from .bilan import comparer_origine, evaluer
from .donnees import ACTIFS, charger
from .har import previsions_har
from .modeles import Config
from .selection import retenir, selectionner

RESULTATS = Path(__file__).parent / "resultats"


def produire(marche, har, reglages, dossier, test=False):
    annees = [2026] if test else [2024, 2025]
    suffixe = "test" if test else "validation"
    journal, sorties = [], {}
    for nom, choix in reglages["modeles"].items():
        config = Config(**choix["config"])
        blocs = []
        for annee in annees:
            p, traces = prevoir_annee(marche, har, config, annee, choix["epoques"],
                                      reglages["graines"], reglages["mois"])
            blocs.append(p)
            journal.extend(dict(modele=nom, **t) for t in traces)
            print(f"{nom} {annee} — {len(p)} jours", flush=True)
        sorties[nom] = pd.concat(blocs).add_suffix("_" + nom)

    # La partie 3 attend toujours exactement quatre colonnes de prévisions.
    commun = sorties["LSTM"].join(sorties["CNN_LSTM"], validate="one_to_one")
    supplement = sorties["HAR_LSTM"].copy()
    if not supplement.index.equals(commun.index):
        raise ValueError("Les dates de l'hybride diffèrent des dates communes")
    for j, actif in enumerate(ACTIFS):
        supplement[actif + "_HAR_enrichi"] = har[marche.jours.get_indexer(commun.index), j]

    for table in (commun, supplement):
        if not (np.isfinite(table).all().all() and (table > 0).all().all()):
            raise ValueError("Prévisions non positives ou incomplètes")
    commun.to_csv(dossier / f"previsions_{suffixe}.csv")
    supplement.to_csv(dossier / f"complements_{suffixe}.csv")
    pd.DataFrame(journal).to_csv(dossier / f"entrainements_{suffixe}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    groupe = parser.add_mutually_exclusive_group()
    groupe.add_argument("--selection", action="store_true", help="Refaire les essais sur 2024")
    groupe.add_argument("--test", action="store_true", help="Produire les prévisions finales 2026")
    parser.add_argument("--sortie", type=Path, default=RESULTATS)
    parser.add_argument("--appareil", choices=["cpu"], default="cpu")
    parser.add_argument("--origine", type=Path, help="CSV de validation de la révision 19f02f7")
    args = parser.parse_args()
    torch.set_num_threads(3)
    dossier = args.sortie
    dossier.mkdir(parents=True, exist_ok=True)
    marche = charger("2026-12-16" if args.test else "2026-01-01")
    har = previsions_har(marche)
    if args.selection:
        table = selectionner(marche, har, dossier)
        config = retenir(table)
        (dossier / "parametres.json").write_text(json.dumps(config, indent=2) + "\n",
                                                  encoding="utf-8")
    else:
        config = json.loads((RESULTATS / "parametres.json").read_text(encoding="utf-8"))
    produire(marche, har, config, dossier, args.test)
    if not args.test:
        evaluer(dossier)
        if args.origine:
            comparer_origine(dossier, args.origine)


if __name__ == "__main__":
    main()
