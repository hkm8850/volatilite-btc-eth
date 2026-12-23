# Données enrichies pour les trois modèles du groupe

Cette branche ajoute des variables et des expériences. Elle conserve les six notebooks, les cibles et les prévisions de référence. **Aucune modification de la définition de la volatilité**, aucun remplissage des trous et aucune suppression de pics. Les modèles présentés ici ne sont ni entraînés ni évalués sur 2026.

[CSV pour l’équipe](donnees_enrichies/) · [Comparatif chiffré](resultats_enrichis/synthese.csv) · [Détail des variantes HAR](resultats_enrichis/scores_validation.csv) · [Comparaison des prévisions de la personne 2](resultats_enrichis/P2_scores_2025.csv)

![Réduction de l’erreur absolue moyenne par expérience](resultats_enrichis/gains_validation.png)

Le graphique compare **chaque modèle à sa propre référence**. Les deux réseaux sont évalués sur 2025 après calibration sur 2024. HAR et le pilote XGBoost sont évalués sur 2024–2025. Les périodes et les cadences d’apprentissage diffèrent. On ne peut donc pas classer les quatre modèles à partir de ces gains.

## Utilisation depuis sa propre branche

Après avoir sauvegardé son travail, on peut récupérer les données sans modifier le code des autres membres. Depuis la racine du dépôt, sur sa branche de travail, utiliser ces commandes si les deux dossiers n’existent pas déjà localement.

```bash
git fetch origin donnees-enrichies
git restore --source=origin/donnees-enrichies -- donnees_enrichies resultats_enrichis GUIDE_DONNEES.md
```

Pour récupérer aussi les scripts, fusionner la branche complète avec `git merge origin/donnees-enrichies` à la place de la deuxième commande. Les commandes suivantes supposent que le dossier courant est la racine du projet. Les CSV fournis suffisent pour commencer.

## Personne 2 • LSTM et CNN-LSTM

### Exploiter les fenêtres de 14 jours

Le [travail de la personne 2](https://github.com/hkm8850/volatilite-btc-eth/tree/19f02f7a9f1db7b349b0a37c6fd68de7defade2e/deep_learning) utilise une fenêtre de 14 jours. Pour prédire D, sélectionner **[D−14 jours, D[**. Le dernier créneau de cinq minutes commence la veille à 23 h 55 UTC. Les indicateurs de calendrier se rapportent à D et sont connus à l’avance.

- `observations_LSTM.csv` contient douze colonnes de marché par jour **observé**. La ligne D devient disponible le lendemain. Pour reproduire les entrées journalières d’origine, sélectionner les retours sur un jour et le logarithme des volatilités sur un jour pour les deux actifs.
- `X_5min_AAAA.csv.gz` contient les bougies **observées** dans l’année, depuis 2018. Pandas les ouvre directement. Les quatre colonnes de base dans l’ordre de la personne 2 sont BTC_r, BTC_abs_r, ETH_r, ETH_abs_r. Pour conserver la précision initiale des cibles, lire les fichiers y. Les entrées cinq minutes ont huit chiffres significatifs.
- `dates_train.csv` donne 1 817 séquences de 14 jours avec cible complète, ou 1 976 pour 7 jours. Les deux durées couvrent les 731 dates de validation. Appliquer le masque de 30 jours à l’entraînement des réseaux écarterait des séquences utilisables.
- `calendrier_validation.csv` contient les variables connues du jour prédit. Les joindre à la sortie du réseau avant la couche finale ou tester séparément la correction ci-dessous. Ne pas appliquer les deux corrections d’office.

Exemple pour le premier jour de validation, à cheval sur deux années au moment de la prévision. Pour une série complète, concaténer toutes les années utiles **avant** de construire les fenêtres.

```python
from pathlib import Path
import pandas as pd

p = Path("donnees_enrichies")
d = pd.Timestamp("2024-01-01", tz="UTC")
jours = pd.read_csv(p/"observations_LSTM.csv", index_col=0, parse_dates=[0])
intra = pd.read_csv(p/"X_5min_2023.csv.gz", index_col=0, parse_dates=[0])
def fenetre(df, d):
    return df.loc[(df.index >= d - pd.Timedelta(days=14)) & (df.index < d)]

x_jour = fenetre(jours, d)
x_5min = fenetre(intra, d)
assert x_jour.shape == (14, 12) and x_5min.shape == (4032, 13)
assert x_jour.notna().all().all() and x_5min.notna().all().all()
```

Dans la version de la personne 2 citée ci-dessus, le regroupement des séquences impose quatre canaux. Pour tester les treize, adapter cette dimension et celle de l’entrée du réseau. Les modèles existants fonctionnent sans cette modification avec les quatre colonnes de base. Estimer les paramètres de normalisation exclusivement sur l’apprentissage.

### Amélioration testable sans réentraîner les réseaux

Les [prévisions d’origine](https://github.com/hkm8850/volatilite-btc-eth/blob/19f02f7a9f1db7b349b0a37c6fd68de7defade2e/deep_learning/resultats/previsions_validation.csv) montrent un biais lié au jour de la semaine. Pour chaque série de prévisions de 2024, on calcule le logarithme du rapport observé/prévu. On prend la moyenne par jour de semaine, on soustrait la moyenne générale, puis on applique l’exponentielle. Le résultat est un multiplicateur par actif, modèle et jour. Les 28 facteurs sont **figés avant leur application aux prévisions 2025**. Le modèle de base garde sa propre cadence d’entraînement.

Par exemple, la prévision BTC du CNN-LSTM est multipliée par environ 0,625 le samedi et 1,156 le lundi. Il s’agit d’une calibration spécifique à ces prévisions. Si les réseaux changent, réestimer les facteurs sur des prévisions chronologiques antérieures. Les facteurs ajustés sur 2024 ne doivent jamais servir à noter 2024.

| Série | MAE initiale 2025 | MAE corrigée 2025 | Baisse de la MAE |
|---|---:|---:|---:|
| LSTM BTC | 0,62172 | 0,56572 | 9,01 % |
| LSTM ETH | 0,87282 | 0,82432 | 5,56 % |
| CNN-LSTM BTC | 0,60728 | 0,55851 | 8,03 % |
| CNN-LSTM ETH | 0,85639 | 0,80658 | 5,82 % |

Les fichiers [facteurs](resultats_enrichis/P2_facteurs_2024.csv) et [prévisions avant et après correction](resultats_enrichis/P2_comparaison_2025.csv) permettent de contrôler le calcul. Les résultats d’origine ne sont pas écrasés. Cette expérience est exploratoire, car les scores de validation de l’équipe existaient déjà.

## Personne 3 • XGBoost et évaluation

Les fichiers `X_jours_*.csv` sont **déjà décalés**. Une ligne D contient 43 variables disponibles à minuit le jour D. Joindre les deux réponses y sur la même date, sans décalage supplémentaire. Les colonnes de qualité et les réponses ne doivent jamais entrer dans X. Une cible manquante est une information connue après la prévision.

```python
from pathlib import Path
import pandas as pd
p = Path("donnees_enrichies")

def charger(phase):
    def lire(prefixe):
        return pd.read_csv(p/f"{prefixe}_{phase}.csv", index_col=0, parse_dates=[0])
    x, y, dates = lire("X_jours"), lire("y"), lire("dates")
    assert x.index.equals(y.index) and x.index.equals(dates.index)
    garder = dates["commun"]
    return x.loc[garder], y.loc[garder]

X_train, y_train = charger("train")
X_val, y_val = charger("validation")
assert X_train.shape == (1512, 43) and X_val.shape == (731, 43)
```

**Pilote XGBoost.** Pour chaque actif, un modèle sur le logarithme de la cible, 120 arbres de profondeur 3, taux 0,05, poids minimal 12. Entraînement initial fixe jusqu’à fin 2023, aucune réestimation sur 2024–2025. On applique l’exponentielle aux sorties. Tous les essais utilisent les mêmes paramètres et les mêmes jours. Le modèle de base observe les six volatilités à 1, 7 et 30 jours des deux actifs.

| Entrées du pilote | MAE BTC | MAE ETH |
|---|---:|---:|
| Six variables de base | 0,64912 | 0,85599 |
| Base et calendrier | 0,56295 | 0,78027 |
| Ensemble des 43 variables | 0,52420 | 0,74584 |

Les [scores du pilote](resultats_enrichis/XGBoost_scores.csv) ne mesurent pas la performance du modèle définitif de la personne 3. Pour évaluer l’apport des entrées dans son modèle, conserver ses paramètres, ses dates et sa cadence de réestimation.

## Personne 1 • HAR enrichi

L’ancien HAR est reproduit sur les mêmes dates, avec vérification des 731 prévisions contre le notebook 06. La nouvelle variante estime le logarithme de la volatilité, ajoute le calendrier et des mesures des deux marchés. La perte donne deux fois moins de poids à un jour vieux d’un an qu’à un jour récent. On réestime les coefficients chaque jour. La correction de retour au niveau utilise l’exponentielle de la prédiction logarithmique augmentée de la moitié de la variance résiduelle pondérée, estimée sur le passé.

Le script compare dix configurations dont le HAR original. Il sélectionne une seule variante pour les deux actifs sur les jours admissibles de 2021–2023 en minimisant la moyenne des deux MAE divisées par celles du HAR original. La variante retenue est `deux_actifs_recents`. Elle utilise les fenêtres 1/7/30 jours, le calendrier, les dernières 1 et 6 heures, les amplitudes, le sens et la concentration des mouvements, l’activité relative, les volatilités de l’autre actif et le co-mouvement. Les entrées détaillées figurent dans `variables()` de [comparer_har.py](comparer_har.py).

| Actif, 2024–2025 | MAE initiale → enrichie | RMSE initiale → enrichie | QLIKE initial → enrichi |
|---|---:|---:|---:|
| BTC | 0,64942 → 0,52248 | 0,97598 → 0,81688 | 0,29568 → 0,19214 |
| ETH | 0,85550 → 0,72643 | 1,28753 → 1,12200 | 0,26347 → 0,19438 |

La MAE baisse sur [chacune des deux années](resultats_enrichis/scores_par_annee.csv). Une partie importante du gain vient déjà du calendrier. Ajouter les volumes et l’autre actif n’aide pas systématiquement. Pour ETH, la variante intrajournalière récente sans ces ajouts atteint une MAE de 0,72082. On conserve le choix antérieur à la validation pour les deux actifs.

Pour la comparaison du groupe, garder HAR et HAR enrichi dans deux colonnes distinctes. Les colonnes `BTC_retenu` et `ETH_retenu` du [fichier de prévisions](resultats_enrichis/previsions_validation.csv) désignent le modèle enrichi. La MAE et la RMSE sont exprimées en points de pourcentage. QLIKE utilise le rapport des variances. Les intervalles du graphique sont indicatifs, issus de 3 000 rééchantillonnages appariés par blocs circulaires de 14 jours. Ils ne couvrent ni la sélection des modèles ni un changement de régime futur.

## Dictionnaire des données

| Fichier ou groupe | Sens |
|---|---|
| `X_jours_*` | Jour à prédire D. Les colonnes de marché s’arrêtent à la dernière bougie de D−1. |
| `weekend, lundi, samedi, jour_sin, jour_cos` | Indicateurs du jour à prédire et encodage cyclique du jour de semaine. Lundi vaut 0 et dimanche 6 dans `calendrier_*`. |
| `vol_1j, vol_3j, vol_7j, vol_14j, vol_30j` | Volatilité d’hier et moyennes arithmétiques sur les derniers jours complets consécutifs. |
| `vol_meme_jour` | Volatilité du même jour de la semaine passée, D−7. |
| `vol_1h, vol_6h` | Racine de la somme des rendements au carré sur les 12 ou 72 dernières bougies. Pas d’annualisation. |
| `part_baisse, part_pic` | Part de la variance d’hier due aux rendements négatifs ou à la plus grande variation au carré. |
| `retour_1j, retour_6h` | Somme des rendements logarithmiques signés sur 24 ou 6 heures. |
| `moy_abs, amplitude_moy` | Moyenne des valeurs absolues des rendements et moyenne de log(High/Low) sur la veille. |
| `log_volume, log_transactions` | Logarithme naturel de 1 plus le montant quotidien en USDT ou le nombre total de transactions. |
| `volume_relatif, transactions_relatives` | Mesure logarithmique d’hier moins sa moyenne sur sept jours, veille incluse. |
| `comouvement, rapport_vol` | Somme des produits des rendements simultanés divisée par le produit des volatilités de la veille, et rapport ETH/BTC des volatilités. |
| `X_5min_*` | Heure d’ouverture UTC. Par actif, rendement signé, valeur absolue, log(High/Low), log(1 + montant USDT), log(1 + transactions). En commun, cycle horaire et indicateur de week-end de la bougie. |
| `dates_*` | Bornes UTC et masques de disponibilité. Pour les réseaux, combiner `sequence_14j` ou `sequence_7j` avec `cible_complete` pour l’évaluation. `commun` exige aussi les 30 jours de HAR. |
| `y_train, y_validation` | Volatilités cibles en décimal. Les trous restent visibles. Aucune colonne cible dans X. |

Les fichiers d’entrées incluent les dates 2026 pour les prévisions futures du groupe. Seules les données antérieures à chaque date sont admises dans sa fenêtre. Les fichiers d’observations sont chronologiques et leurs dates correspondent au début des intervalles observés. Ne pas les utiliser en bloc pour une normalisation globale. Ne pas utiliser les indicateurs de présence d'une cible comme prédicteurs. L’unique test final reste réservé à 2026.

## Reproduire les essais

Les CSV sont déjà prêts. Pour les recréer depuis la racine du dépôt, utiliser l’environnement du projet décrit dans le README. Les trois premières commandes n'exigent aucune bibliothèque de modélisation supplémentaire.

```bash
python preparer_donnees.py
python preparer_enrichissement.py
python comparer_har.py
```

Pour reproduire les essais complémentaires, installer PyTorch et XGBoost dans un environnement isolé. Versions utilisées pour les pilotes sous Python 3.13 : torch 2.11.0 CPU et xgboost 3.5.0. Pour la calibration, le script télécharge uniquement les prévisions publiques 2024–2025 de la révision citée. Hors ligne, fournir le chemin de ce CSV en argument.

```bash
python tester_entrees.py lstm
python tester_entrees.py xgb
python effet_calendrier_p2.py
python verifier_resultats.py
```

Le [petit LSTM expérimental](resultats_enrichis/LSTM_scores.csv) utilise sept jours et 1 976 exemples, 16 unités, trois graines et un apprentissage fixe. Il sert à comparer les entrées à architecture constante, indépendamment des réseaux à quatorze jours du groupe. Avec ce pilote, les deux volatilités et le calendrier donnent la meilleure MAE. Les douze variables avec le calendrier donnent la meilleure RMSE et le meilleur QLIKE. La variante compacte à six variables a été ajoutée après inspection des premiers résultats. Pour éviter toute confusion, ces essais ne figurent pas dans le graphique du groupe.

Les scores ici constituent des expériences de validation. Les données 2024–2025 ont déjà été étudiées dans le projet. Geler les choix avant toute mesure sur 2026, définir une cadence commune de réestimation et conserver les résultats initiaux pour la comparaison finale.
