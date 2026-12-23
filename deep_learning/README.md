# Partie 2 — Deep Learning

**Abdellaoui Mohamed Khalil — Personne 2**

Ce dossier contient les deux modèles retenus pour prévoir la volatilité journalière de BTC et ETH. Le LSTM exploite les données journalières et le CNN-LSTM multi-échelle combine les observations à cinq minutes avec les résumés journaliers. Les configurations ont été sélectionnées sur 2024 et évaluées en validation sur 2025.

## Exécution

Placer le dossier `deep_learning` à la racine du dépôt commun et activer l'environnement Python du projet.

```bash
python -m pip install -r deep_learning/requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m deep_learning.entrainement --appareil cpu
```

Les notebooks `07_Preparation_Sequences.ipynb` et `08_Modeles_Deep_Learning.ipynb` présentent la préparation des données, la sélection des configurations et les résultats des modèles retenus. Les données proviennent de la première partie du projet.

## Livrables

- `Rapport_Abdellaoui.pdf` — rapport scientifique et résultats.
- `Rapport_Abdellaoui.md` — version éditable du rapport.
- `resultats/previsions_validation.csv` — prévisions des deux modèles retenus pour la comparaison commune, sur 731 journées UTC.
- `resultats/parametres.json` — configurations sélectionnées (architecture, perte, hyperparamètres, cadence et graines).
- `resultats/scores_validation.csv` et `resultats/entrainements_validation.csv` — métriques et journal des réestimations retenues.
- Les tableaux de sélection et d'ablation dans `resultats/` documentent les choix expérimentaux.

Le fichier de prévisions possède les colonnes `jour_cible_utc`, `BTC_LSTM`, `ETH_LSTM`, `BTC_CNN_LSTM` et `ETH_CNN_LSTM`. Les valeurs sont exprimées en volatilité journalière décimale, conformément à la partie 1 et à l'évaluation commune de la partie 3.

Après fixation du protocole final par l'équipe, les prévisions de 2026 peuvent être générées avec :

```bash
python -m deep_learning.entrainement --appareil cpu --test
```

Les modèles sont entraînés avec les cibles disponibles jusqu'au 31 décembre 2025, puis leurs poids sont fixés pour l'intégralité du test 2026.
