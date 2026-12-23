# Partie 2 · Prévision de la volatilité à 24 heures

**Abdellaoui Mohamed Khalil**

Les deux modèles du projet sont le LSTM journalier et le CNN-LSTM à cinq minutes. Le HAR-LSTM est une expérience complémentaire. Les [résultats détaillés](Rapport_Abdellaoui.pdf) distinguent la sélection sur 2024 de la validation sur 2025.

## Fichiers pour l'évaluation commune

Depuis la racine du dépôt, joindre les fichiers sur `jour_cible_utc`. La date indique le jour à prévoir. Les valeurs sont des volatilités journalières en décimal. Les 731 jours du 1er janvier 2024 au 31 décembre 2025 sont présents une seule fois.

| Fichier dans `deep_learning/resultats/` | Colonnes de prévisions |
|---|---|
| [previsions_validation.csv](resultats/previsions_validation.csv) | `BTC_LSTM`, `ETH_LSTM`, `BTC_CNN_LSTM`, `ETH_CNN_LSTM` |
| [complements_validation.csv](resultats/complements_validation.csv) | `BTC_HAR_LSTM`, `ETH_HAR_LSTM`, `BTC_HAR_enrichi`, `ETH_HAR_enrichi` |

Les cibles, le naïf et le HAR classique proviennent de `modeles_reference/previsions_validation.csv`. La variante enrichie correspond à `BTC_retenu` et `ETH_retenu` de la [branche de la partie 1](https://github.com/hkm8850/volatilite-btc-eth/tree/2899f350d4b10bea6f3530e6dcadef0b1b6afc89). L'effet du jour de semaine est déjà appris dans chaque réseau. Ajouter les anciens multiplicateurs calendaires modifierait la prévision une seconde fois.

## Reproduire les résultats

Activer l'environnement du projet et exécuter les commandes depuis la racine. Le module lit les trois CSV compressés de `donnees_partagees/`. La branche de la partie 1 peut être fusionnée séparément. Le code fonctionne aussi avec les données initiales.

```bash
python -m pip install -r requirements.txt
python -m pip install -r deep_learning/requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m unittest deep_learning.test_modeles
python -m deep_learning.entrainement
```

La commande d'entraînement utilise les réglages de [parametres.json](resultats/parametres.json). Pour refaire les 41 essais et conserver les résultats livrés, choisir un dossier de sortie distinct.

```bash
python -m deep_learning.entrainement --selection --sortie _local/reproduction
```

Le tableau `avant_apres_2025.csv` compare la version actuelle aux [prévisions d'origine](https://github.com/hkm8850/volatilite-btc-eth/blob/19f02f7a9f1db7b349b0a37c6fd68de7defade2e/deep_learning/resultats/previsions_validation.csv). Pour le recalculer, ajouter `--origine chemin/vers/previsions_validation.csv` en utilisant ce fichier historique.

Les notebooks [07](07_Preparation_Sequences.ipynb) et [08](08_Modeles_Deep_Learning.ipynb) vérifient les séquences, illustrent les architectures et recalculent les scores à partir des prévisions. L'exécution de référence utilise Python 3.14.1, PyTorch 2.16.0 CPU, NumPy 2.4.2 et pandas 3.0.0. Les versions de NumPy et pandas du fichier commun diffèrent légèrement. Des écarts numériques sont possibles selon l'environnement.

## Protocole

- `donnees.py` conserve le calendrier UTC continu. Les variables de marché s'arrêtent à la veille. Les fenêtres incomplètes sont écartées.
- `har.py` reprend la variante `deux_actifs_recents` de la partie 1 et produit les prévisions nécessaires à l'apprentissage des résidus avant 2024.
- `selection.py` utilise le dernier trimestre 2023 pour l'arrêt anticipé et les 366 jours de 2024 pour le choix des paramètres. Les résultats mono-actif, l'attention et le Transformer servent de points de comparaison.
- `apprentissage.py` ajuste les réseaux chaque 1er janvier, avec les données antérieures. Les poids restent fixes pendant l'année. Le HAR enrichi est actualisé chaque jour après réalisation de la cible, y compris dans l'hybride.
- `bilan.py` compare les modèles et estime les intervalles de l'écart de QLIKE sur 2025.

Après accord de l'équipe sur le protocole final, `python -m deep_learning.entrainement --test` produira les prévisions du 1er janvier au 15 décembre 2026 dans des fichiers distincts, sans calcul de score. Ce test n'a pas servi aux choix présentés ici.
