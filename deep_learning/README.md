# Personne 2 · LSTM et CNN-LSTM

Lancer `python preparer_donnees.py` à la racine. Si le notebook est ouvert dans ce dossier, utiliser `../volatilite_realisee/` et `../donnees_nettoyees/` pour les chemins relatifs.

Pour une cible D, une fenêtre de sept jours va de D−7 à minuit inclus à D à minuit exclu. Vérifier les 2 016 pas de cinq minutes, leur ordre et les valeurs manquantes. Conserver les dates de prévision pour l’évaluation commune.

Exporter une ligne par journée UTC de validation avec `jour_cible_utc`, `BTC_LSTM`, `ETH_LSTM`, `BTC_CNN_LSTM` et `ETH_CNN_LSTM`. Utiliser des volatilités décimales sans annualisation. Documenter les hyperparamètres, les versions et la graine aléatoire.
