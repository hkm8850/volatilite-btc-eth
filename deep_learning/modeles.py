"""Réseaux et apprentissage communs aux expériences Deep Learning."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


GRAINE = 42
TAILLE_BATCH = 64
MAX_EPOQUES = 20
PATIENCE = 5


class ModeleVolatilite(nn.Module):
    def __init__(self, nb_actifs, architecture, frequence, nb_variables=None,
                 unites=24, dropout=0.15, nb_variables_jour=0):
        super().__init__()
        if nb_variables is None:
            nb_variables = 2 * nb_actifs
        self.multiechelle = architecture == "CNN-LSTM-multiechelle"
        self.convolution = None
        if architecture in ("CNN-LSTM", "CNN-LSTM-multiechelle"):
            # A cinq minutes, une convolution suivie d'un pooling représente
            # six heures par pas LSTM (72 bougies). Sur les jours, pas de pooling.
            pas = 4 if frequence == "5min" else 1
            noyau = 5 if frequence == "5min" else 3
            self.convolution = nn.Sequential(
                nn.Conv1d(nb_variables, 12, noyau, stride=pas, padding=noyau // 2),
                nn.ReLU(),
                nn.AvgPool1d(18) if frequence == "5min" else nn.Identity(),
            )
            nb_variables = 12
            if self.multiechelle:
                # Quatre représentations de six heures par jour, puis les
                # variables journalières calculées sur ce même jour terminé.
                nb_variables = 4 * nb_variables + nb_variables_jour

        self.lstm = nn.LSTM(nb_variables, hidden_size=unites, batch_first=True)
        self.sortie = nn.Sequential(nn.Dropout(dropout), nn.Linear(unites + nb_actifs, nb_actifs))

    def forward(self, x, veille, journalier=None):
        if self.convolution is not None:
            x = self.convolution(x.transpose(1, 2)).transpose(1, 2)
        if self.multiechelle:
            x = x.reshape(x.shape[0], journalier.shape[1], -1)
            x = torch.cat([x, journalier], dim=2)
        _, (h, _) = self.lstm(x)
        correction = self.sortie(torch.cat([h[-1], veille], dim=1))
        # La tête apprend une correction de la log-volatilité de la veille.
        return veille + correction


@dataclass
class Normalisation:
    moyenne_x: np.ndarray
    ecart_x: np.ndarray
    moyenne_y: np.ndarray
    ecart_y: np.ndarray

    def entrees(self, X):
        return (X - self.moyenne_x) / self.ecart_x

    def volatilites(self, y):
        return (np.log(y) - self.moyenne_y) / self.ecart_y

    def inverse(self, y):
        # Retour à la volatilité journalière en décimal, strictement positive.
        return np.exp(y * self.ecart_y + self.moyenne_y)


def ajuster_normalisation(X, y):
    moyenne_x = X.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    ecart_x = X.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    log_y = np.log(y)
    return Normalisation(moyenne_x, np.maximum(ecart_x, 1e-8),
                         log_y.mean(axis=0), np.maximum(log_y.std(axis=0), 1e-8))


@dataclass
class Entrainement:
    modele: ModeleVolatilite
    normalisation: Normalisation
    epoques: int
    historique: list
    normalisation_jour: Normalisation | None = None


def tenseur(x, appareil):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=appareil)


def calculer_perte(estime, cible, ecart_y, choix):
    mse = nn.functional.mse_loss(estime, cible)
    if choix == "log_mse":
        return mse
    # estime et cible sont des log-volatilités normalisées. Le facteur 2
    # transforme leur écart en logarithme du rapport des variances.
    delta = 2 * ecart_y * (cible - estime)
    qlike = (torch.expm1(delta) - delta).mean()
    if choix == "qlike":
        return qlike
    if choix == "mixte":
        return 0.5 * (mse + qlike)
    raise ValueError(f"Fonction de perte inconnue : {choix}")


def entrainer(X, veille, y, architecture, frequence, appareil,
              epoques=MAX_EPOQUES, validation=None, *, perte="log_mse",
              taux=0.0015, unites=24, dropout=0.15, graine=GRAINE,
              journalier=None, validation_jour=None):
    """Apprend uniquement avec X, veille et y fournis par la partition passée.

    Une validation interne, si fournie, permet de choisir le nombre d'époques.
    Toute normalisation est ajustée uniquement sur X et y d'apprentissage.
    """
    torch.manual_seed(graine)
    if appareil.type == "cuda":
        torch.cuda.manual_seed_all(graine)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    norme = ajuster_normalisation(X, y)
    x = tenseur(norme.entrees(X), appareil)
    v = tenseur(norme.volatilites(veille), appareil)
    cible = tenseur(norme.volatilites(y), appareil)
    norme_jour = None
    j = None
    nb_variables_jour = 0
    if journalier is not None:
        norme_jour = ajuster_normalisation(journalier, y)
        j = tenseur(norme_jour.entrees(journalier), appareil)
        nb_variables_jour = journalier.shape[2]
    modele = ModeleVolatilite(y.shape[1], architecture, frequence, X.shape[2],
                             unites, dropout, nb_variables_jour).to(appareil)
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=taux, weight_decay=1e-4)
    ecart_y = tenseur(norme.ecart_y, appareil)

    if validation is not None:
        X_val, veille_val, y_val = validation
        xv = tenseur(norme.entrees(X_val), appareil)
        vv = tenseur(norme.volatilites(veille_val), appareil)
        yv = tenseur(norme.volatilites(y_val), appareil)
        jv = tenseur(norme_jour.entrees(validation_jour), appareil) if norme_jour is not None else None

    historique = []
    meilleur_score = float("inf")
    meilleure_epoque = epoques
    meilleur_etat = None
    attente = 0
    for epoque in range(1, epoques + 1):
        modele.train()
        ordre = torch.randperm(len(x), device=appareil)
        cumul = 0.0
        for indices in ordre.split(TAILLE_BATCH):
            optimiseur.zero_grad()
            journal = j[indices] if j is not None else None
            estimation = modele(x[indices], v[indices], journal)
            loss = calculer_perte(estimation, cible[indices], ecart_y, perte)
            if not torch.isfinite(loss):
                raise ValueError("La perte d'apprentissage n'est pas finie.")
            loss.backward()
            nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            optimiseur.step()
            cumul += loss.item() * len(indices)

        ligne = {"epoque": epoque, "perte_train": cumul / len(x), "perte_interne": np.nan}
        if validation is not None:
            modele.eval()
            with torch.no_grad():
                perte_val = calculer_perte(modele(xv, vv, jv), yv, ecart_y, perte).item()
            ligne["perte_interne"] = perte_val
            if perte_val < meilleur_score - 1e-4:
                meilleur_score = perte_val
                meilleure_epoque = epoque
                meilleur_etat = deepcopy(modele.state_dict())
                attente = 0
            else:
                attente += 1

        historique.append(ligne)
        if validation is not None and attente >= PATIENCE:
            break

    if meilleur_etat is not None:
        modele.load_state_dict(meilleur_etat)
    return Entrainement(modele, norme, meilleure_epoque, historique, norme_jour)


def predire(entrainement, X, veille, journalier=None):
    modele = entrainement.modele
    norme = entrainement.normalisation
    appareil = next(modele.parameters()).device
    modele.eval()
    previsions = []
    with torch.no_grad():
        for debut in range(0, len(X), TAILLE_BATCH):
            fin = debut + TAILLE_BATCH
            x = tenseur(norme.entrees(X[debut:fin]), appareil)
            v = tenseur(norme.volatilites(veille[debut:fin]), appareil)
            j = None
            if journalier is not None:
                j = tenseur(entrainement.normalisation_jour.entrees(journalier[debut:fin]), appareil)
            previsions.append(modele(x, v, j).cpu().numpy())
    resultat = norme.inverse(np.concatenate(previsions))
    if not np.isfinite(resultat).all() or not (resultat > 0).all():
        raise ValueError("Prévisions non finies ou non positives.")
    return resultat
