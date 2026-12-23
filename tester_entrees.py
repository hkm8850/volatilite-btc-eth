"""Tests à paramètres fixes. Dépendances facultatives : torch et xgboost."""
from comparer_har import lire, score, ACTIFS, OUT, DATA
import sys
import pandas as pd
import numpy as np

CAL = ["weekend", "lundi", "samedi", "jour_sin", "jour_cos"]
dates = lire("dates")
x = lire("X_jours")
y = lire("y")
depart = pd.Timestamp("2024-01-01", tz="UTC")
validation = dates.index[dates.commun & (dates.index >= depart)]
assert len(validation)==731


def test_xgb():
    import xgboost as xgb
    print("XGBoost", xgb.__version__)
    train = dates.index[dates.commun & (dates.index < depart)]
    base = [a + "_vol_" + h for a in ACTIFS for h in ["1j", "7j", "30j"]]
    result = y.loc[validation].copy()
    for nom, colonnes in [("base",base),("calendrier",base+CAL),("enrichi",list(x.columns))]:
        for actif in ACTIFS:
            dtrain = xgb.DMatrix(x.loc[train,colonnes].values, label=np.log(y.loc[train,actif+"_cible"]).values, nthread=2)
            dval = xgb.DMatrix(x.loc[validation,colonnes].values, nthread=2)
            params = dict(objective="reg:squarederror",max_depth=3,eta=0.05,min_child_weight=12,
                          nthread=2, seed=42, tree_method="hist")
            modele = xgb.train(params,dtrain,num_boost_round=120)
            result[actif+"_"+nom] = np.exp(modele.predict(dval))
    exporter(result, "XGBoost", len(train))


def test_lstm():
    import torch
    from torch import nn
    print("PyTorch", torch.__version__)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train = dates.index[dates.sequence_7j & dates.cible_complete & (dates.index < depart)]
    jours = train.append(validation)
    obs = pd.read_csv(DATA/"observations_LSTM.csv", index_col=0,parse_dates=[0],nrows=len(x))
    assert obs.index.equals(x.index)
    cols = [a+"_vol_1j" for a in ACTIFS]
    obs = obs[cols+[c for c in obs if c not in cols]].copy()
    for col in obs.columns:
        if "_vol_" in col or "_moy_abs" in col:
            obs[col] = np.log(obs[col].clip(lower=1e-10))
    # Sept observations précédentes, jamais celle du jour prédit.
    indices = x.index.get_indexer(jours)[:,None] - np.arange(7,0,-1)
    assert (indices>=0).all()
    assert (obs.index[indices[:,-1]] == jours - pd.Timedelta(days=1)).all()
    n = len(train)
    seq = obs.to_numpy()[indices]
    contexte = x.loc[jours,CAL].to_numpy()
    cibles = np.log(y.loc[train].to_numpy())
    assert np.isfinite(seq).all() and np.isfinite(cibles).all()

    def normaliser(a, axes):
        return torch.tensor((a-a[:n].mean(axis=axes))/a[:n].std(axis=axes), dtype=torch.float32)
    seq = normaliser(seq,(0,1))
    contexte = normaliser(contexte,0)
    cible = normaliser(cibles,0)

    class PetitLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(seq.shape[2],16,batch_first=True)
            self.sortie = nn.Linear(16+len(CAL),2)

        def forward(self, valeurs, calendrier):
            h, _ = self.lstm(valeurs)
            return self.sortie(torch.cat([h[:,-1],calendrier],dim=1))

    result = y.loc[validation].copy()
    scores_graines = []
    for nom in ["base","calendrier","compact","enrichi"]:
        entrees = seq.clone()
        contexte_jour = contexte.clone()
        # Masquer les canaux exclus conserve exactement la même architecture.
        if nom == "compact":
            # Sept jours de volatilités 24 h, six dernières heures et moyenne de |r|.
            for k, col in enumerate(obs.columns):
                if col[4:] not in ("vol_1j", "vol_6h", "moy_abs"):
                    entrees[:,:,k] = 0
        elif nom != "enrichi":
            entrees[:,:,2:] = 0
        if nom == "base":
            contexte_jour.zero_()
        predictions = []
        for graine in [11,22,33]:
            torch.manual_seed(graine)
            modele = PetitLSTM()
            optim = torch.optim.AdamW(modele.parameters(), lr=0.005)
            for epoch in range(25):
                for batch in torch.randperm(n).split(128):
                    optim.zero_grad()
                    perte = nn.functional.mse_loss(modele(entrees[batch],contexte_jour[batch]),cible[batch])
                    perte.backward()
                    optim.step()
            with torch.no_grad():
                modele.eval()
                sortie = modele(entrees[n:],contexte_jour[n:]).numpy()
                p = np.exp(sortie*cibles.std(0)+cibles.mean(0))
            predictions.append(p)
            for j,a in enumerate(ACTIFS):
                scores_graines.append(dict(actif=a,variables=nom,graine=graine,
                                      **score(result[a+"_cible"],p[:,j])))
        for j,a in enumerate(ACTIFS):
            result[a+"_"+nom] = np.mean(predictions,axis=0)[:,j]
    pd.DataFrame(scores_graines).to_csv(OUT/"LSTM_graines.csv",index=False)
    exporter(result, "LSTM", n)


def exporter(result, algo, n):
    scores = []
    for actif in ACTIFS:
        for nom in ["base","calendrier","compact","enrichi"]:
            if actif+"_"+nom not in result:
                continue
            scores.append(dict(actif=actif,variables=nom,n_train=n,n_validation=len(result),
                               **score(result[actif+"_cible"], result[actif+"_"+nom])))
    result.to_csv(OUT/(algo+"_previsions.csv"))
    df = pd.DataFrame(scores)
    df.to_csv(OUT/(algo+"_scores.csv"),index=False)
    print(df.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    if len(sys.argv)==1 or "lstm" in sys.argv:
        test_lstm()
    if len(sys.argv)==1 or "xgb" in sys.argv:
        test_xgb()
