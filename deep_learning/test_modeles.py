"""Tests de chronologie, de calcul et du format livré pour la validation."""

import unittest

import numpy as np
import pandas as pd
import torch

from .apprentissage import preparer_bloc
from .bilan import assembler, tableau_scores
from .donnees import Marche, PAS, RACINE, indices
from .har import previsions_har
from .modeles import Config, Reseau, perte


def exemple():
    rng = np.random.default_rng(42)
    jours = pd.date_range("2020-01-01", periods=320, tz="UTC")
    x = rng.uniform(0.001, 0.05, size=(len(jours), 2, 10))
    intra = rng.normal(size=(len(jours), PAS, 2, 2)).astype("float32")
    return Marche(jours, x[:, :, 0], x, intra, rng.uniform(-1, 1, len(jours)))


class Tests(unittest.TestCase):
    def test_trou_et_fenetre(self):
        m = exemple()
        m.vol[25, 0] = np.nan
        pos, passe = indices(m, 14)
        self.assertFalse(np.isin(np.arange(25, 40), pos).any())
        np.testing.assert_array_equal(passe[pos == 40][0], np.arange(26, 40))
        np.testing.assert_array_equal(passe[:, -1], pos - 1)

    def test_aucune_information_du_jour_predit(self):
        m = exemple()
        debut, fin = m.jours[300], m.jours[301]
        h = previsions_har(m)
        c = Config(modele="CNN_LSTM")
        lot, y, _, _ = preparer_bloc(m, h, c, (0, 1), debut, fin)
        avant = lot([-1])
        m.journalier[300:] *= 10
        m.intra[300:] *= 10
        nouveau = previsions_har(m)
        np.testing.assert_allclose(h[:301], nouveau[:301])
        lot, cible, _, _ = preparer_bloc(m, nouveau, c, (0, 1), debut, fin)
        torch.testing.assert_close(y, cible)
        for a, b in zip(avant, lot([-1])):
            torch.testing.assert_close(a, b)

    def test_perte_sur_variance(self):
        reel = torch.tensor([0.02, 0.05], dtype=torch.float64)
        prevu = torch.tensor([0.03, 0.04], dtype=torch.float64)
        z = (reel / prevu)**2
        q = perte(prevu.log(), reel.log(), torch.ones(2), 1.)
        torch.testing.assert_close(q, (z - z.log() - 1).mean())

    def test_dimensions(self):
        for nom in ("LSTM", "CNN_LSTM", "HAR_LSTM", "Attention", "Transformer"):
            for n in (1, 2):
                c = Config(modele=nom, jours=7, mono=n == 1)
                reseau = Reseau(c, 8*n, n)
                p = reseau(torch.randn(3, 7, 8*n), torch.eye(7)[:3],
                           torch.zeros(3, n), torch.randn(3, 7, PAS, 2*n))
                self.assertEqual(p.shape, (3, n))
                self.assertTrue(torch.isfinite(p).all())

    def test_livraison_validation(self):
        dossier = RACINE / "deep_learning" / "resultats"
        df = assembler(dossier)
        p = pd.read_csv(dossier / "previsions_validation.csv", index_col=0)
        self.assertEqual(p.columns.tolist(),
                         ["BTC_LSTM", "ETH_LSTM", "BTC_CNN_LSTM", "ETH_CNN_LSTM"])
        attendu = pd.read_csv(dossier / "scores_validation.csv")
        calcule = tableau_scores(df, ["LSTM", "CNN_LSTM"])
        pd.testing.assert_frame_equal(calcule, attendu, atol=1e-10, rtol=1e-10)

    def test_journal(self):
        fichier = RACINE / "deep_learning" / "resultats" / "entrainements_validation.csv"
        journal = pd.read_csv(fichier)
        self.assertTrue((journal.dernier_jour_appris < journal.debut).all())
        self.assertTrue((journal.fin_exclue <= "2026-01-01").all())
        self.assertTrue(journal.groupby(["modele", "debut"]).graine.nunique().eq(3).all())


if __name__ == "__main__":
    unittest.main()
