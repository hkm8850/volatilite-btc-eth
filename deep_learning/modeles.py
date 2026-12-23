"""Petits réseaux à deux sorties. Les corrections sont en log-volatilité."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Config:
    modele: str = "LSTM"
    jours: int = 14
    variables: str = "marche"
    calendrier: bool = True
    unites: int = 16
    dropout: float = 0.15
    taux: float = 0.003
    poids_qlike: float = 0.5
    mono: bool = False


def perte(log_prevu, log_reel, ecart, poids_qlike):
    erreur = log_reel - log_prevu
    mse = (erreur / ecart).square().mean()
    # Le rapport des variances est exp(2 * erreur).
    qlike = (torch.expm1(2 * erreur) - 2 * erreur).mean()
    return (1 - poids_qlike) * mse + poids_qlike * qlike


class Reseau(nn.Module):
    def __init__(self, config, dimension, actifs):
        super().__init__()
        self.config = config
        h = config.unites
        self.cnn = None
        if config.modele == "CNN_LSTM":
            # Chaque journée est traitée séparément, sans franchir minuit.
            self.cnn = nn.Sequential(
                nn.Conv1d(2 * actifs, 8, 5, stride=4, padding=2),
                nn.ReLU(), nn.AvgPool1d(18), nn.Flatten(),
            )
            dimension += 8 * 4

        if config.modele == "Transformer":
            self.projection = nn.Linear(dimension, h)
            self.position = nn.Parameter(torch.randn(1, config.jours, h) * 0.02)
            self.encodeur = nn.TransformerEncoderLayer(
                h, nhead=2, dim_feedforward=2*h, dropout=config.dropout, batch_first=True)
        else:
            self.encodeur = nn.LSTM(dimension, h, batch_first=True)
            if config.modele == "Attention":
                self.attention = nn.Linear(h, 1, bias=False)

        self.sortie = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(h, actifs))
        self.calendrier = nn.Linear(7, actifs, bias=False) if config.calendrier else None
        if self.calendrier is not None:
            nn.init.zeros_(self.calendrier.weight)

    def forward(self, jours, calendrier, base, intra=None):
        if self.cnn is not None:
            n, duree, pas, canaux = intra.shape
            motifs = self.cnn(intra.reshape(-1, pas, canaux).transpose(1, 2))
            jours = torch.cat([jours, motifs.reshape(n, duree, -1)], dim=2)

        if self.config.modele == "Transformer":
            etat = self.encodeur(self.projection(jours) + self.position)[:, -1]
        else:
            suite, _ = self.encodeur(jours)
            if self.config.modele == "Attention":
                poids = self.attention(suite).softmax(dim=1)
                etat = (suite * poids).sum(dim=1)
            else:
                etat = suite[:, -1]

        correction = self.sortie(etat)
        if self.calendrier is not None:
            correction = correction + self.calendrier(calendrier)
        return base + correction
