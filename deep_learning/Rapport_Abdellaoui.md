# Prévoir la volatilité de BTC et ETH à 24 heures

**Abdellaoui Mohamed Khalil** · Partie 2 · Deep Learning

## Du rendement à la prévision

Chaque jour à minuit UTC, on cherche à prévoir l’intensité des fluctuations des 24 heures suivantes. L’enjeu est de mesurer ce que les rendements à cinq minutes apportent au-delà des résumés quotidiens et du calendrier.

### Des journées complètes

Les séries BTC/USDT et ETH/USDT proviennent des archives Binance Spot préparées en partie 1. La cible de D est la racine de la somme des 288 rendements logarithmiques au carré du jour D. Elle est exprimée en décimal, sans annualisation. La fenêtre se termine par la bougie ouverte à 23 h 55 la veille. Les créneaux manquants conservent leur place.

| Fenêtre | Pas à 5 min | Entraînement initial | Validation |
|---|---:|---:|---:|
| 7 jours | 2 016 | 1 976 | 731 |
| 14 jours | 4 032 | 1 817 | 731 |
| 30 jours | 8 640 | 1 512 | 731 |

Une fenêtre plus longue expose davantage de séquences aux trous du calendrier. Le nombre de cibles d’apprentissage change donc avec la durée. Toutes les variantes sont évaluées sur les mêmes jours.

### Trois façons de prévoir

**LSTM journalier.** Chaque actif fournit huit mesures par journée terminée. On utilise les volatilités sur 24 h, 6 h et 1 h, le rendement signé rapporté à la volatilité, la moyenne des rendements absolus, l’amplitude moyenne log(haut/bas) et les parts de variance liées aux baisses et au plus grand mouvement. Les niveaux de volatilité et d’amplitude sont transformés en logarithmes.

**CNN-LSTM.** Les rendements signés et absolus des deux actifs forment quatre canaux. Chaque jour, huit filtres de taille 5 et de pas 4, une ReLU et un pooling moyen de taille 18 produisent quatre groupes de huit valeurs. Ces 32 valeurs complètent les 16 variables journalières avant le LSTM.

**HAR-LSTM.** Le réseau corrige la prévision du HAR enrichi de la partie 1. Les prévisions historiques sont calculées avant l’intégration de chaque réponse. Après 200 jours d’initialisation du HAR, 1 312 séquences restent disponibles pour le premier ajustement du réseau.

> Les deux modèles principaux partent de la moyenne géométrique entre la volatilité de la veille et la moyenne des sept dernières volatilités. Chaque réseau ajoute une correction logarithmique et un effet du jour de semaine. L’exponentielle garantit des sorties positives.

## Choisir les réglages sur 2024

Les 41 configurations utilisent le même calendrier de prévision. L’arrêt anticipé s’appuie sur octobre à décembre 2023, avec un maximum de 32 époques et une patience de 6. Chaque modèle est ensuite réentraîné sur l’historique disponible jusqu’à fin 2023 pour prévoir les 366 jours de 2024.

### Ce que chaque entrée apporte

La référence utilise 14 jours, les variables de marché des deux actifs, le calendrier, 16 unités et un dropout de 0,15. Une seule option varie par essai. Les valeurs sont des QLIKE moyennes BTC et ETH, avec la graine 42. Une valeur plus faible indique une erreur plus petite.

| Variante | LSTM | CNN-LSTM | HAR-LSTM |
|---|---:|---:|---:|
| Référence | 0,19130 | 0,18053 | 0,19846 |
| Sans jour de semaine | 0,22012 | 0,22186 | — |
| Volatilité et rendement seuls | 0,18447 | 0,18082 | — |
| Un réseau par actif | 0,18851 | 0,19934 | — |
| Ajout des volumes et transactions | 0,19301 | 0,19845 | 0,20136 |
| Fenêtre de 7 jours | 0,19789 | 0,18337 | 0,20052 |
| Fenêtre de 30 jours | 0,18580 | 0,18171 | 0,19803 |

Le calendrier réduit la QLIKE des deux réseaux. Dans la configuration de référence, la branche à cinq minutes fait passer l’erreur de 0,19130 à 0,18053. Le traitement conjoint aide le CNN-LSTM. Pour le LSTM simple, séparer les actifs donne une erreur légèrement plus faible. Les nombres d’époques varient avec l’arrêt anticipé.

### Une perte adaptée à la variance

Pour z = (volatilité observée / volatilité prévue)², QLIKE vaut z − ln(z) − 1. On combine cette perte avec la moyenne des erreurs au carré en log-volatilité divisées par la variance des log-cibles d’apprentissage. Les poids de QLIKE testés sont 25 %, 50 %, 75 % et 100 %.

| Modèle retenu | Poids QLIKE | Dropout | Époques | QLIKE 2024 |
|---|---:|---:|---:|---:|
| LSTM | 50 % | 0,30 | 14 | 0,18125 |
| CNN-LSTM | 25 % | 0,15 | 11 | 0,17989 |
| HAR-LSTM | 50 % | 0,30 | 14 | 0,18965 |

La sélection retient le minimum de QLIKE par famille multi-actifs. Les trois réseaux utilisent 14 jours, 16 unités, AdamW au taux de 0,003 et des lots de 64. Les essais incluent aussi 8 et 24 unités et un taux de 0,0015. Les témoins avec attention et Transformer obtiennent respectivement 0,21890 et 0,20629 dans les configurations testées.

## Résultats sur les 365 jours de 2025

Les réseaux sont ajustés chaque 1er janvier sur l’historique croissant. Leurs poids restent fixes pendant l’année, tandis que leurs entrées évoluent chaque jour. On moyenne les variances prévues par trois initialisations (42, 17 et 91) avant de prendre la racine carrée. Le HAR est réestimé chaque jour, y compris dans l’hybride.

### Comparaison sur les mêmes dates

Les scores sont calculés séparément par actif, puis moyennés à poids égaux. MAE et RMSE sont exprimées en points de pourcentage de volatilité. QLIKE est sans unité.

| Modèle | MAE | RMSE | QLIKE |
|---|---:|---:|---:|
| Naïf | 0,88681 | 1,34616 | 0,43939 |
| HAR classique | 0,75997 | 1,14055 | 0,29287 |
| HAR enrichi | 0,61271 | 0,94110 | 0,19562 |
| LSTM | 0,68663 | 0,98223 | 0,21140 |
| CNN-LSTM | 0,62037 | 0,95425 | 0,20580 |
| HAR-LSTM | 0,62630 | 0,93889 | 0,19465 |

Le CNN-LSTM améliore les trois scores du LSTM journalier. Le HAR enrichi conserve la meilleure MAE moyenne. L’hybride obtient les plus faibles RMSE et QLIKE moyennes, avec un avantage limité. Les cadences d’ajustement des références et des réseaux restent différentes.

### Évolution par rapport aux réseaux initiaux

| Réseau | QLIKE initiale | QLIKE retenue | Baisse MAE | Baisse QLIKE |
|---|---:|---:|---:|---:|
| LSTM | 0,27732 | 0,21140 | 8,1 % | 23,8 % |
| CNN-LSTM | 0,28852 | 0,20580 | 15,2 % | 28,7 % |

La comparaison utilise les prévisions de la révision 19f02f7. Elle mesure l’effet cumulé des changements de variables, de niveau de départ, de régularisation, de perte et de réestimation. La baisse de QLIKE du CNN-LSTM est de 28,7 % sur les anciennes prévisions brutes. Les prévisions corrigées a posteriori par la partie 1 constituent une expérience différente.

> Le CNN-LSTM réduit le biais moyen du samedi de +0,99 à +0,36 point sur les deux actifs. Pour BTC, il surestime encore la volatilité 48 samedis sur 52. La correction réduit surtout l’amplitude des erreurs.

## Interpréter le gain de l’hybride

Le traitement conjoint des deux actifs donne une prévision par actif. Les scores séparés montrent sur quel marché se situe l’écart entre le réseau et sa référence statistique.

### Résultats par actif en 2025

| Actif et modèle | MAE | RMSE | QLIKE |
|---|---:|---:|---:|
| BTC · HAR enrichi | 0,47018 | 0,74671 | 0,19961 |
| BTC · LSTM | 0,56641 | 0,79753 | 0,22473 |
| BTC · CNN-LSTM | 0,50526 | 0,76521 | 0,21090 |
| BTC · HAR-LSTM | 0,50882 | 0,75875 | 0,19711 |
| ETH · HAR enrichi | 0,75524 | 1,13549 | 0,19164 |
| ETH · LSTM | 0,80684 | 1,16694 | 0,19806 |
| ETH · CNN-LSTM | 0,73548 | 1,14329 | 0,20071 |
| ETH · HAR-LSTM | 0,74378 | 1,11903 | 0,19218 |

Le léger gain de QLIKE de l’hybride provient de BTC. Sur ETH, le HAR enrichi garde l’avantage en QLIKE et le CNN-LSTM minimise la MAE parmi les modèles du tableau.

### Incertitude de l’écart de QLIKE

On soustrait chaque jour la QLIKE du HAR enrichi de celle du réseau, puis on moyenne les deux actifs. Les mêmes blocs circulaires de 14 jours sont tirés pour les deux actifs et les deux modèles, sur 5 000 réplications. Un écart négatif favorise le réseau.

| Modèle | Écart moyen | Borne à 2,5 % | Borne à 97,5 % |
|---|---:|---:|---:|
| LSTM | +0,01578 | −0,00403 | +0,03466 |
| CNN-LSTM | +0,01018 | −0,00387 | +0,02309 |
| HAR-LSTM | −0,00097 | −0,00877 | +0,00654 |

Les trois intervalles incluent zéro et le constat reste identique avec des blocs de sept jours. La validation a déjà servi à explorer le biais hebdomadaire. Seul le test réservé de 2026 pourra apporter une vérification indépendante après fixation du protocole par l’équipe.

> Les réseaux améliorent nettement le HAR classique. Face au HAR enrichi, le gain moyen de 0,5 % en QLIKE du HAR-LSTM reste incertain. Cette incertitude justifie de conserver les deux références dans la comparaison finale.

### Sources et reproductibilité

Dépôt du groupe hkm8850/volatilite-btc-eth, révisions 2899f35 (HAR enrichi) et 19f02f7 (réseaux initiaux). Patton (2011), Journal of Econometrics, 160, 246–256, DOI 10.1016/j.jeconom.2010.03.034. Les essais et les prévisions se trouvent dans le dossier resultats.
