# Personne 3 · XGBoost et évaluation

Lire les références dans `modeles_reference/previsions_validation.csv` et les cibles dans `volatilite_realisee/cibles_communes.csv`, depuis la racine. Créer les variables XGBoost avec les seules observations antérieures au jour prédit.

Joindre toutes les prévisions par `jour_cible_utc` et contrôler les doublons, les dates exclues et les unités. Recalculer les scores des cinq modèles sur l’intersection des dates. Le notebook 06 fournit une vérification sur 731 jours avant intersection.

Exprimer la MAE et la RMSE en points de pourcentage de volatilité. Pour QLIKE, calculer la moyenne de `z - log(z) - 1` avec `z = variance observée / variance prévue`. Définir les régimes sur l’entraînement. Réserver 2026 au test final décidé en équipe.
