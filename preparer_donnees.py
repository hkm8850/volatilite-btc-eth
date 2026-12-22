"""Reconstitue les CSV de travail sans télécharger les archives Binance."""
from pathlib import Path
import gzip
import shutil

racine = Path(__file__).resolve().parent
for nom, dossier in [
    ("BTC_5min.csv", "donnees_nettoyees"),
    ("ETH_5min.csv", "donnees_nettoyees"),
    ("rendements_5min.csv", "volatilite_realisee"),
]:
    source = racine / "donnees_partagees" / (nom + ".gz")
    cible = racine / dossier / nom
    cible.parent.mkdir(exist_ok=True)
    if cible.exists():
        print("Fichier existant conservé", cible)
        continue
    temporaire = cible.with_suffix(".csv.part")
    try:
        with gzip.open(source, "rb") as entree, temporaire.open("wb") as sortie:
            shutil.copyfileobj(entree, sortie)
        temporaire.replace(cible)
    finally:
        temporaire.unlink(missing_ok=True)
    print("Fichier créé", cible)
