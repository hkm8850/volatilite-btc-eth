# Prévoir la volatilité de BTC et ETH à 24 heures

**Branche donnees-enrichies** — [Guide par membre du groupe et exemples de lecture](GUIDE_DONNEES.md) · [CSV enrichis](donnees_enrichies/) · [Résultats de validation](resultats_enrichis/synthese.csv)

À minuit UTC, prévoir la volatilité réalisée des 24 heures suivantes pour chaque actif. Le [rapport de la personne 1](Rapport_Volatilite.pdf) présente les données, le nettoyage et les références naïve et HAR. Voir aussi la [note de cadrage](rapport_projet_deep_learning_latex.pdf).

## Démarrage rapide dans VS Code

Après avoir accepté l’invitation GitHub, ouvrir un terminal et utiliser Python 3.13.

```bash
git clone https://github.com/hkm8850/volatilite-btc-eth.git
cd volatilite-btc-eth
python -m venv .venv
```

Activer l’environnement avec `.\.venv\Scripts\Activate.ps1` dans PowerShell ou `source .venv/bin/activate` sous macOS ou Linux. Puis lancer les commandes suivantes.

```bash
python -m pip install -r requirements.txt
python preparer_donnees.py
```

Ouvrir le dossier du dépôt dans VS Code et choisir le noyau Python de `.venv`. Le script restaure les trois grands CSV à partir des copies compressées de `donnees_partagees/`. Il conserve les fichiers déjà présents. Les notebooks 04 à 06 et les travaux du groupe peuvent commencer sans relancer la collecte. Les dépendances de base couvrent les notebooks 01 à 06. Ajouter les bibliothèques propres aux nouveaux modèles dans les dossiers correspondants.

## Répartition et branches

| Responsable | Branche | Travail |
|---|---|---|
| Personne 1 | `donnees-har` | Notebooks 01 à 06, contrôles et modèles de référence |
| Personne 2 | `deep-learning` | [Séquences, LSTM et CNN-LSTM](deep_learning/README.md) |
| Personne 3 | `evaluation` | [XGBoost, métriques et comparaison](evaluation/README.md) |

Après le clonage, choisir sa branche avec `git switch deep-learning`, `git switch evaluation` ou `git switch donnees-har`. Exemple pour la personne 2 depuis la racine du dépôt.

```bash
git switch deep-learning
git add deep_learning
git commit -m "Préparer les séquences de sept jours"
git push -u origin deep-learning
```

Ouvrir ensuite une pull request vers `main` sur GitHub pour faire relire les changements. Avant une nouvelle série de modifications, actualiser la branche avec `git fetch origin` puis `git merge origin/main`. Éviter de modifier le même notebook à plusieurs.

## Données communes et dates

- Les fichiers `donnees_nettoyees/BTC_5min.csv` et `ETH_5min.csv` contiennent les bougies. `Heure` indique le début du créneau UTC. Les lignes vides signalent les trous à conserver.
- `volatilite_realisee/rendements_5min.csv` donne les rendements logarithmiques en décimal. Les CSV quotidiens sont déjà disponibles dans [volatilite_realisee](volatilite_realisee/).
- La ligne D de `cibles_communes.csv` représente la journée à prévoir. Les colonnes `BTC_cible` et `ETH_cible` servent uniquement de réponses. La dernière bougie admissible commence à 23 h 55 UTC la veille. Calculer les fenêtres sur le calendrier complet avant d'exclure les dates manquantes.
- Entraînement initial sur 2018–2023. Validation sur 2024–2025. Test indépendant du 1er janvier au 15 décembre 2026 après fixation des paramètres. Ajuster les transformations uniquement sur les données d’apprentissage.

## Reproduire la collecte

Les notebooks numérotés s’exécutent à la racine, dans l’ordre de 01 à 06. Le 01 récupère les [archives Binance Spot](https://github.com/binance/binance-public-data), le 02 les regroupe et le 03 les nettoie. Les archives brutes et les CSV intermédiaires sont exclus de Git. Les étapes 04 à 06 couvrent l’analyse, la cible et la validation. Les fichiers compressés sont une copie figée des données communes, à actualiser explicitement si la préparation change.
