"""Ajustement sur historique croissant, sans normalisation sur le bloc prévu."""

import numpy as np
import pandas as pd
import torch

from .donnees import ACTIFS, PAS, entrees_jour, indices
from .modeles import Reseau, perte


def normaliser(x, jours_appris):
    train = x[jours_appris].reshape(-1, x.shape[-1])
    moyenne = train.mean(0, dtype=np.float64)
    ecart = train.std(0, dtype=np.float64).clip(min=1e-8)
    return torch.tensor((x - moyenne) / ecart, dtype=torch.float32)


def preparer_bloc(marche, har, config, actifs, debut, fin):
    """Le dernier bloc peut être prévu sans disposer de ses cibles."""
    pos, passe = indices(marche, config.jours, cible_requise=False)
    dates = marche.jours[pos]
    admissible = (dates < fin) & ((dates >= debut) | np.isfinite(marche.vol[pos]).all(1))
    if config.modele == "HAR_LSTM":
        admissible &= np.isfinite(har[pos]).all(1)
    pos, passe = pos[admissible], passe[admissible]
    n = int((marche.jours[pos] < debut).sum())
    attendues = pd.date_range(debut, fin, inclusive="left")
    if n == 0 or not marche.jours[pos[n:]].equals(attendues):
        raise ValueError(f"Historique ou dates de prévision incomplets pour {debut}")

    appris = np.unique(passe[:n])
    x = entrees_jour(marche, actifs, config.variables)
    jours = normaliser(x, appris)
    intra = None
    if config.modele == "CNN_LSTM":
        brut = marche.intra[:, :, list(actifs)].reshape(len(x), PAS, -1)
        intra = normaliser(brut, appris)

    # Le jour de semaine de D est connu dès l'émission de la prévision.
    calendrier = torch.eye(7)[marche.jours[pos].dayofweek.to_numpy(copy=True)]
    if config.modele == "HAR_LSTM":
        base = np.log(har[pos][:, actifs])
    else:
        vol = marche.vol[:, actifs]
        semaine = vol[passe[:, -7:]].mean(axis=1)
        base = 0.5 * (np.log(vol[pos - 1]) + np.log(semaine))
    base = torch.tensor(base, dtype=torch.float32)
    cible = torch.tensor(np.log(marche.vol[pos[:n]][:, actifs]), dtype=torch.float32)
    fenetres = torch.as_tensor(passe, dtype=torch.long)

    def lot(lignes):
        p = fenetres[lignes]
        bougies = None if intra is None else intra[p]
        return jours[p], calendrier[lignes], base[lignes], bougies

    return lot, cible, marche.jours[pos], x.shape[1]


def ajuster(marche, har, config, actifs, debut, fin, graine, epoques=None):
    """Sans nombre d'époques fixé, réserve le bloc à l'arrêt anticipé."""
    lot, cible, dates, dim = preparer_bloc(marche, har, config, actifs, debut, fin)
    n = len(cible)
    ecart = cible.std(0, unbiased=False).clamp(min=1e-6)
    torch.manual_seed(graine)
    reseau = Reseau(config, dim, len(actifs))
    optim = torch.optim.AdamW(reseau.parameters(), lr=config.taux, weight_decay=1e-4)

    @torch.no_grad()
    def prevoir():
        reseau.eval()
        return torch.cat([reseau(*lot(slice(i, i + 64))) for i in range(n, len(dates), 64)])

    meilleur, optimum = np.inf, 0
    if epoques is None:
        if fin > pd.Timestamp("2024-01-01", tz="UTC"):
            raise ValueError("Arrêt anticipé limité à l'historique avant 2024")
        reel = marche.vol[marche.jours.get_indexer(dates[n:])][:, actifs]
        validation = torch.tensor(np.log(reel), dtype=torch.float32)

    for epoque in range(1, (epoques or 32) + 1):
        reseau.train()
        for lignes in torch.randperm(n).split(64):
            optim.zero_grad(set_to_none=True)
            valeur = perte(reseau(*lot(lignes)), cible[lignes], ecart, config.poids_qlike)
            if not torch.isfinite(valeur):
                raise ValueError("Perte non finie")
            valeur.backward()
            torch.nn.utils.clip_grad_norm_(reseau.parameters(), 1.)
            optim.step()

        if epoques is None:
            score = perte(prevoir(), validation, ecart, config.poids_qlike).item()
            if not np.isfinite(score):
                raise ValueError("Perte interne non finie")
            if score < meilleur - 1e-5:
                meilleur, optimum = score, epoque
            elif epoque - optimum >= 6:
                break

    if epoques is None:
        return optimum
    log_vol = prevoir().double().numpy()
    trace = dict(debut=debut.date(), fin_exclue=fin.date(), dernier_jour_appris=dates[n-1].date(),
                 jours_apprentissage=n, jours_prevus=len(log_vol), graine=graine, epoques=epoques,
                 parametres=sum(p.numel() for p in reseau.parameters()))
    return np.exp(log_vol), trace


def groupes(config):
    return [(0,), (1,)] if config.mono else [(0, 1)]


def choisir_epoques(marche, har, config):
    debut, fin = pd.to_datetime(["2023-10-01", "2024-01-01"], utc=True)
    return [ajuster(marche, har, config, g, debut, fin, 42) for g in groupes(config)]


def prevoir_annee(marche, har, config, annee, epoques, graines, mois=12):
    if mois < 1 or not graines:
        raise ValueError("Préciser une cadence positive et au moins une graine")
    debut = pd.Timestamp(f"{annee}-01-01", tz="UTC")
    fin = min(pd.Timestamp(f"{annee+1}-01-01", tz="UTC"), marche.jours[-1] + pd.Timedelta(days=1))
    blocs, journal = [], []
    while debut < fin:
        borne = min(debut + pd.DateOffset(months=mois), fin)
        dates = pd.date_range(debut, borne, inclusive="left", name="jour_cible_utc")
        sorties = []
        for actifs, nb in zip(groupes(config), epoques, strict=True):
            predictions = []
            for graine in graines:
                p, trace = ajuster(marche, har, config, actifs, debut, borne, graine, nb)
                predictions.append(p)
                trace["actifs"] = "+".join(ACTIFS[i] for i in actifs)
                if annee in (2024, 2025):
                    y = marche.vol[marche.jours.get_indexer(dates)][:, actifs]
                    z = (y / p)**2
                    trace["QLIKE_graine"] = np.mean(z - np.log(z) - 1)
                journal.append(trace)
            # Une combinaison de prévisions de variance conserve la positivité.
            sorties.append(np.sqrt(np.mean(np.square(predictions), axis=0)))
        blocs.append(pd.DataFrame(np.column_stack(sorties), index=dates, columns=ACTIFS))
        debut = borne
    return pd.concat(blocs), journal
