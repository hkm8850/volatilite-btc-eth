# Données et modèles de référence pour la prévision de la volatilité à 24 heures

Chaque jour à minuit UTC, nous cherchons à prévoir l’intensité des fluctuations du Bitcoin (BTC) et de l’ether (ETH) au cours des 24 heures suivantes. Notre première expérience teste si l’historique de la semaine et du mois améliore une prévision fondée uniquement sur la veille. Sur la validation 2024–2025, le modèle HAR réduit l’erreur absolue moyenne de **15,65 % pour BTC et 14,04 % pour ETH** par rapport au modèle naïf.

## Constitution du jeu de données

Nous avons collecté les bougies de cinq minutes des paires BTC/USDT et ETH/USDT sur le marché au comptant de [Binance](https://data.binance.vision/), du 1er janvier 2018 au 15 décembre 2026 inclus. Chaque bougie décrit les prix d’ouverture, de clôture, le maximum et le minimum de l’intervalle. Nous conservons également la quantité échangée, le montant en USDT et le nombre de transactions.

Pour chaque actif, nous avons réuni 107 archives mensuelles jusqu’en novembre 2026 et 15 archives journalières pour décembre. Les empreintes SHA-256 des 244 fichiers correspondent à celles publiées par Binance. Nous avons converti les horodatages en UTC en tenant compte du passage des millisecondes aux microsecondes à partir de janvier 2025, conformément au [format des archives Binance Spot](https://github.com/binance/binance-public-data).

### Contrôle des observations

Pour vérifier la régularité des données, nous avons construit un calendrier de 288 créneaux par jour. Les deux actifs présentent les mêmes nombres d’observations et les mêmes créneaux manquants.

| Contrôle | BTC | ETH |
|---|---:|---:|
| Créneaux théoriques | 942 048 | 942 048 |
| Lignes lues | 940 442 | 940 442 |
| Horodatages dupliqués | 0 | 0 |
| Bougies hors grille | 241 | 241 |
| Bougies retenues | 940 201 | 940 201 |
| Créneaux laissés vides | 1 847 | 1 847 |

Les 9 et 10 février 2018, certaines bougies commencent à des heures décalées, par exemple à 09 h 58 min 14,789 s UTC pour BTC. Les arrondir à 10 h aurait attribué leurs prix au mauvais intervalle. Nous les avons isolées dans des fichiers distincts. Aucune autre ligne n’a échoué aux contrôles de cohérence des prix, des volumes et du nombre de transactions.

Nous avons laissé les créneaux absents vides. Si le prix de 10 h 05 manque, calculer une variation de 10 h à 10 h 10 mélangerait des horizons différents. Recopier le prix de 10 h introduirait un rendement nul artificiel.

## Construction de la cible

Soit $P_{D,i}$ le prix de clôture de la bougie $i$ du jour $D$. Pour la première bougie, le prix précédent est la dernière clôture de la veille. Nous calculons les rendements logarithmiques sur la série continue avant de les regrouper par journée UTC.

$$
r_{D,i}=\ln\left(\frac{P_{D,i}}{P_{D,i-1}}\right),\qquad
RV_D=\sum_{i=1}^{288}r_{D,i}^2,\qquad
\sigma_D=\sqrt{RV_D}.
$$

La cible est la volatilité quotidienne $\sigma_D$, exprimée en décimal et sans annualisation. La quantité $RV_D$ est la variance réalisée. Nous exigeons 288 rendements valides par actif. Sur 3 271 jours, 31 comportent des trous et le premier jour manque de la dernière clôture de 2017. Il reste **3 239 jours avec une cible complète pour les deux actifs**.

| Période | Rôle | Jours avec deux cibles complètes |
|---|---|---:|
| 2018–2023 | Entraînement initial | 2 159 |
| 2024–2025 | Validation chronologique | 731 |
| 2026 jusqu’au 15 décembre | Test réservé | 349 |

## Analyse exploratoire de la période d’entraînement

Sur les 629 131 intervalles de cinq minutes où les deux rendements sont disponibles, le mouvement absolu médian atteint 0,0816 % pour BTC et 0,1042 % pour ETH. La corrélation de Pearson entre leurs rendements simultanés est de 0,833. Elle motive une comparaison entre modèles mono-actif et multi-actifs. Elle ne permet pas à elle seule de conclure que les variations d’un actif aident à prévoir celles de l’autre.

![Corrélations annuelles entre les rendements de BTC et ETH](analyse_exploratoire/02_correlations.png)

*Figure 1. La corrélation annuelle des rendements de cinq minutes varie de 0,77 en 2019 à 0,88 en 2022.*

## Deux modèles de référence

Pour une prévision émise le jour $D$ à 00 h UTC, la dernière bougie disponible est celle qui a commencé la veille à 23 h 55. Le modèle naïf reprend la volatilité de la veille, soit $\widehat{\sigma}_D=\sigma_{D-1}$.

Le modèle HAR combine trois horizons. Nous retenons 7 et 30 jours calendaires pour représenter la semaine et le mois sur un marché ouvert tous les jours. Nous ajustons une régression linéaire distincte par actif sur la volatilité réalisée en niveau.

$$
\widehat{\sigma}_D = b_0 + b_1\sigma_{D-1}
+ b_7\frac{1}{7}\sum_{k=1}^{7}\sigma_{D-k}
+ b_{30}\frac{1}{30}\sum_{k=1}^{30}\sigma_{D-k}.
$$

Nous calculons les moyennes avant de retirer les dates incomplètes. Un jour manquant peut ainsi rendre inutilisables les 30 fenêtres suivantes. Cette règle ramène l’entraînement initial à 1 512 observations. Elle évite d’étendre une fenêtre au-delà de sa durée prévue, mais réduit la représentation des périodes affectées par les trous.

Nous estimons les coefficients par moindres carrés avec une fenêtre d’apprentissage croissante. Pour le 1er janvier 2024, nous utilisons les observations admissibles jusqu’au 31 décembre 2023. Chaque jour suivant, nous réestimons les coefficients en intégrant les journées terminées. Les deux modèles sont évalués sur les mêmes 731 dates.

## Résultats de validation et limites

La MAE mesure l’erreur absolue moyenne. La RMSE donne plus de poids aux grandes erreurs. Toutes deux sont exprimées en points de pourcentage de volatilité. Pour QLIKE, nous calculons la moyenne de $z-\ln(z)-1$, avec $z=\sigma_D^2/\widehat{\sigma}_D^2$. Une valeur plus faible est préférable pour les trois critères.

| Actif | Modèle | MAE | RMSE | QLIKE |
|---|---|---:|---:|---:|
| BTC | Naïf | 0,76990 | 1,15520 | 0,45682 |
| BTC | HAR | 0,64942 | 0,97598 | 0,29568 |
| ETH | Naïf | 0,99528 | 1,50036 | 0,38280 |
| ETH | HAR | 0,85550 | 1,28753 | 0,26347 |

HAR obtient les erreurs moyennes les plus faibles sur les deux actifs. Pour BTC, la MAE baisse de 0,12048 point de pourcentage, soit 15,65 % de la MAE naïve. Pour ETH, la baisse est de 0,13978 point, soit 14,04 %.

![Volatilités observées et prévues au premier trimestre 2024](modeles_reference/validation_T1_2024.png)

*Figure 2. Le graphique couvre le premier trimestre 2024. Le tableau de scores couvre les deux années de validation.*

Les pics soudains restent difficiles à anticiper. Le 3 janvier 2024, la volatilité réalisée de BTC atteint 7,02 %. HAR prévoyait 2,70 % et le modèle naïf 3,24 %. Les deux sous-estiment le pic, et le modèle naïf est plus précis ce jour-là. Cet exemple invite à comparer les erreurs en périodes calmes et agitées, avec des seuils déterminés sur l’entraînement.

Ces résultats portent uniquement sur les deux références en validation. Pour comparer les cinq modèles, l’équipe devra retenir les mêmes dates de prévision, fixer les paramètres et le protocole de réestimation, puis évaluer les modèles sur le test indépendant de 2026.
