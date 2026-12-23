# Prévision de la volatilité du Bitcoin et de l'Ethereum par Deep Learning

**Abdellaoui Mohamed Khalil — Personne 2**

## 1. Objectif et préparation des données

L'objectif est de prévoir, chaque jour à minuit UTC, la volatilité réalisée de BTC et ETH sur les 24 heures suivantes. Les rendements logarithmiques de cinq minutes, les cibles journalières et les partitions chronologiques sont issus des données communes préparées dans la première partie du projet.

Pour une cible associée au jour D, la fenêtre historique contient uniquement les observations des n jours terminés avant D. Elle s'arrête à la bougie de 23 h 55 UTC de la veille. Les fenêtres sont construites sur le calendrier continu et toute fenêtre incomplète est exclue. Les deux actifs sont traités sur les mêmes dates, y compris pour les expériences mono-actif.

Les entrées intrajournalières sont le rendement logarithmique signé et sa valeur absolue pour chaque actif. Les entrées journalières sont la somme des rendements et le logarithme de la volatilité réalisée. La volatilité de la veille fournit un point de départ commun aux deux réseaux. Les normalisations sont ajustées exclusivement à partir des données d'apprentissage disponibles à chaque réestimation.

## 2. Modèles et choix de la fenêtre

Le LSTM journalier comporte 24 unités suivies d'un dropout de 0,15 et d'une couche dense. Le CNN-LSTM ajoute une convolution 1D de 12 filtres, de noyau 5 et de pas 4, une activation ReLU et un pooling moyen de taille 18. Le pooling réduit les entrées à quatre représentations par journée. Les deux réseaux prédisent une correction de la log-volatilité de la veille. L'exponentielle après dénormalisation garantit des sorties positives en volatilité journalière décimale.

La durée de la fenêtre est comparée sur les mêmes 91 dates de janvier à mars 2024. L'arrêt anticipé s'appuie sur octobre à décembre 2023.

| Fenêtre | MAE moyenne | RMSE moyenne | QLIKE moyenne |
|---:|---:|---:|---:|
| 3 jours | 0,81088 | 1,17214 | 0,31851 |
| 7 jours | 0,74963 | 1,10793 | 0,30827 |
| 14 jours | 0,79849 | 1,14293 | **0,28765** |

Le critère de sélection étant la QLIKE moyenne des deux actifs, la fenêtre retenue est de 14 jours, soit 4 032 observations à cinq minutes. Elle fournit 1 817 séquences admissibles pour l'entraînement initial. Les premières architectures comportent respectivement 2 934 et 3 954 paramètres entraînables. Elles sont réestimées au début de chaque semestre sur un historique croissant, avec la MSE sur les log-cibles normalisées.

## 3. Étude des fréquences et des variables

Les prévisions sont évaluées sur les 731 dates communes de 2024–2025. La MAE et la RMSE sont exprimées en points de pourcentage de volatilité. QLIKE utilise le rapport entre variance observée et variance prévue, conformément au protocole commun.

Quatre configurations du CNN-LSTM sont comparées en conservant la durée des fenêtres et les dates admissibles. La version journalière utilise une convolution adaptée à la fréquence sans pooling. Les versions mono-actif entraînent séparément un réseau par cryptomonnaie.

| Configuration CNN-LSTM | QLIKE BTC | QLIKE ETH |
|---|---:|---:|
| Journalier mono-actif | **0,28355** | **0,24340** |
| Journalier multi-actifs | 0,28840 | 0,26948 |
| 5 min mono-actif | 0,31083 | 0,27621 |
| 5 min multi-actifs | 0,32710 | 0,29360 |

L’étude d’ablation montre que la fréquence intrajournalière et l'ajout du second actif ne procurent pas de gain systématique de QLIKE. Une expérience complémentaire ajoute le logarithme du volume en USDT aux entrées intrajournalières. La QLIKE passe de 0,32710 à 0,30958 pour BTC et de 0,29360 à 0,28164 pour ETH, avec une légère amélioration de RMSE et une augmentation de MAE.

## 4. Optimisation des réseaux

La MSE appliquée au logarithme de la volatilité et QLIKE représentent des objectifs différents. Pour une volatilité observée σ et une prévision σ̂, QLIKE s'écrit comme z − log(z) − 1, avec z = σ² / σ̂². On compare donc la MSE normalisée, QLIKE et une perte mixte égale à la moitié de leur somme. La fonction est calculée en tenant compte de la dénormalisation du logarithme, conformément à la définition de QLIKE étudiée par Patton (2011).

Le CNN-LSTM multi-échelle regroupe les quatre représentations intrajournalières correspondant à une journée, puis leur concatène les variables journalières calculées sur cette même journée terminée. Le LSTM exploite ainsi une séquence de 14 pas journaliers qui conserve des motifs appris à cinq minutes. Le modèle compte 7 794 paramètres avec 24 unités LSTM.

Seize configurations sont comparées sur les 366 dates de 2024. La recherche porte sur la fonction de perte, la présence de la branche journalière, la capacité du LSTM (12 ou 24 unités), le taux d'apprentissage (0,00075 ou 0,0015), le dropout (0,15 ou 0,30) et l'ajout des volumes. L'arrêt anticipé est effectué sur octobre–décembre 2023. La sélection des candidats repose sur la QLIKE moyenne pour les deux actifs en 2024.

| Modèle | Perte | QLIKE moyenne 2024 |
|---|---|---:|
| LSTM | MSE log | 0,26968 |
| LSTM | QLIKE | 0,24324 |
| LSTM | Mixte | **0,23707** |
| CNN-LSTM | MSE log | 0,30435 |
| CNN-LSTM | Mixte | 0,26810 |
| CNN-LSTM multi-échelle | MSE log | 0,26044 |
| CNN-LSTM multi-échelle | QLIKE | 0,25153 |
| CNN-LSTM multi-échelle | Mixte | **0,23490** |

La perte mixte est retenue pour les deux familles. Le CNN-LSTM multi-échelle avec cette perte obtient une QLIKE moyenne plus faible que le CNN-LSTM classique associé à la même perte. Les seize configurations et leurs scores détaillés sont disponibles dans `resultats/selection_2024.csv`.

## 5. Réestimation et robustesse

La réestimation semestrielle et la réestimation trimestrielle sont comparées sur 2024. La cadence semestrielle donne une QLIKE de 0,23707 pour le LSTM, contre 0,23756 au trimestre. Pour le CNN-LSTM multi-échelle, la cadence trimestrielle donne 0,23248, contre 0,23490 au semestre.

Les graines 42, 17 et 91 permettent d'étudier la sensibilité à l'initialisation. Une combinaison est construite en moyennant les variances prévues, puis en prenant la racine carrée. La sélection entre la graine 42 initialement prévue et cette combinaison est effectuée sur 2024. Le LSTM conserve la graine 42. Le CNN-LSTM multi-échelle utilise les trois graines.

| Hyperparamètre | LSTM retenu | CNN-LSTM multi-échelle retenu |
|---|---|---|
| Fenêtre | 14 jours | 14 jours |
| Perte | Mixte | Mixte |
| Unités LSTM | 24 | 24 |
| Taux AdamW | 0,0015 | 0,0015 |
| Dropout | 0,15 | 0,15 |
| Époques | 19 | 20 |
| Réestimation en validation | Semestrielle | Trimestrielle |
| Graines | 42 | 42, 17 et 91 |

## 6. Résultats des modèles retenus

Après la sélection en 2024, les configurations fixées sont évaluées en validation sur les 365 jours de 2025. Le tableau présente les moyennes des deux actifs.

| Famille | Version | MAE | RMSE | QLIKE |
|---|---|---:|---:|---:|
| LSTM | Initiale | 0,70005 | 1,09124 | 0,30169 |
| LSTM | Optimisée | 0,74727 | 1,10185 | **0,27732** |
| CNN-LSTM | Initiale | 0,74572 | 1,16453 | 0,31637 |
| CNN-LSTM | Optimisée | **0,73184** | **1,08378** | **0,28852** |

La QLIKE diminue de 8,1 % pour le LSTM et de 8,8 % pour le CNN-LSTM en 2025. Le CNN-LSTM optimisé réduit aussi en moyenne la RMSE de 6,9 % et la MAE de 1,9 %. Pour le LSTM, l'amélioration de QLIKE s'accompagne d'une hausse de MAE et d'une légère hausse de RMSE.

![QLIKE des versions initiales et optimisées en 2025](resultats/comparaison_qlike_2025.png)

Pour la comparaison finale du groupe, les prévisions des configurations retenues couvrent les 731 dates de validation de 2024–2025. Leurs métriques sont les suivantes.

| Actif | Modèle optimisé | MAE | RMSE | QLIKE |
|---|---|---:|---:|---:|
| BTC | LSTM | 0,64405 | 0,95129 | 0,27549 |
| BTC | CNN-LSTM | 0,63065 | 0,92832 | 0,27752 |
| ETH | LSTM | 0,83314 | 1,23566 | 0,23885 |
| ETH | CNN-LSTM | 0,81738 | 1,20867 | 0,24098 |

## 7. Incertitude et conclusion

La variabilité des gains de QLIKE en 2025 est examinée par un bootstrap circulaire de 2 000 rééchantillonnages par blocs de 7 et 14 journées consécutives, à partir de la différence de QLIKE entre les versions optimisée et initiale. Pour les deux réseaux, les intervalles exploratoires à 95 % contiennent zéro. L'amélioration ponctuelle observée reste donc à confirmer pendant le test indépendant final.

Les prévisions retenues sont enregistrées dans `resultats/previsions_validation.csv`. Elles respectent le calendrier commun, les unités et les noms de colonnes convenus pour l'évaluation des cinq modèles. Les fichiers de paramètres, de scores et de journaux rendent les expériences reproductibles. L'année 2026 est réservée au test final en équipe.

## Références

- Patton, A. J. (2011). *Volatility forecast comparison using imperfect volatility proxies*. Journal of Econometrics, 160(1), 246–256. [DOI](https://doi.org/10.1016/j.jeconom.2010.03.034)
- Künsch, H. R. (1989). *The Jackknife and the Bootstrap for General Stationary Observations*. The Annals of Statistics, 17(3), 1217–1241. [DOI](https://doi.org/10.1214/aos/1176347265)
