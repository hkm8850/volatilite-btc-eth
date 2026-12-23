"""Audit des fichiers livrés et synthèse des comparaisons par paires."""
import numpy as np
import pandas as pd
from comparer_har import DATA, OUT, lire, score, ACTIFS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = lire("X_jours")
y = lire("y")
dates = lire("dates")
obs = pd.read_csv(DATA/"observations_LSTM.csv", index_col=0,parse_dates=[0],nrows=len(x))
assert obs.index.equals(x.index) and y.index.equals(x.index)
assert not set(x).intersection(y)
for c in obs:
    np.testing.assert_allclose(x[c],obs[c].shift(),atol=1e-12)
# Contrôle indépendant des bornes et des rendements après compression.
parts = []
for an in range(2018,2026):
    f = pd.read_csv(DATA/f"X_5min_{an}.csv.gz", usecols=["ouverture_utc","BTC_r","ETH_r"],
                    index_col=0,parse_dates=[0])
    parts.append(f)
r = pd.concat(parts)
assert r.index.equals(pd.date_range("2018-01-01","2025-12-31 23:55",tz="UTC",freq="5min"))
for a in ACTIFS:
    rv = np.sqrt((r[a+"_r"]**2).resample("D").sum(min_count=288))
    np.testing.assert_allclose(rv,y[a+"_cible"],rtol=1e-6)
    for k in [1,3,7,14,30]:
        np.testing.assert_allclose(rv.shift().rolling(k).mean(),x[a+f"_vol_{k}j"],rtol=1e-6)
for k in [7,14]:
    assert dates[f"sequence_{k}j"].equals(y.notna().all(axis=1).shift().rolling(k).sum().eq(k))
    assert ((dates.index - pd.to_datetime(dates[f"debut_{k}j_utc"]))==pd.Timedelta(days=k)).all()

# Résultats comparés uniquement à protocole identique au sein de chaque ligne.
synthese = []
def ajouter(nom, fichier, initial, nouveau, annee):
    table = pd.read_csv(OUT/fichier,index_col=0,parse_dates=[0])
    calendrier = y.loc["2024":] if annee==2024 else y.loc["2025"]
    assert table.index.equals(calendrier.index)
    for actif in ACTIFS:
        cible = calendrier[actif+"_cible"].to_numpy()
        p0 = table[actif+"_"+initial].to_numpy()
        p1 = table[actif+"_"+nouveau].to_numpy()
        s0,s1 = score(cible,p0),score(cible,p1)
        # Rééchantillonnage apparié par blocs circulaires de 14 jours.
        rng = np.random.default_rng(42)
        n = len(cible)
        debuts = rng.integers(0,n,size=(3000,(n+13)//14))
        indices = ((debuts[:,:,None]+np.arange(14))%n).reshape(3000,-1)[:,:n]
        err0 = np.abs(cible-p0)
        err1 = np.abs(cible-p1)
        gains = 100*(1-err1[indices].mean(1)/err0[indices].mean(1))
        lo,hi = np.quantile(gains,[0.025,0.975])
        synthese.append(dict(modele=nom, actif=actif, n=n, debut=annee, fin=2025,
                     reference=initial, variante=nouveau,
                     **{k+"_avant":v for k,v in s0.items()},
                     **{k+"_apres":v for k,v in s1.items()},
                     gain_MAE_pct=100*(1-s1["MAE_points"]/s0["MAE_points"]),
                     borne_basse_pct=lo,borne_haute_pct=hi))

ajouter("HAR","previsions_validation.csv","HAR","retenu",2024)
ajouter("XGBoost pilote","XGBoost_previsions.csv","base","enrichi",2024)
for m in ["LSTM","CNN_LSTM"]:
    ajouter(m,"P2_comparaison_2025.csv",m+"_initial",m+"_calendrier",2025)
df=pd.DataFrame(synthese)
df.to_csv(OUT/"synthese.csv",index=False)
print(df[["modele","actif","gain_MAE_pct","borne_basse_pct","borne_haute_pct"]].round(2).to_string(index=False))
fig,ax=plt.subplots(figsize=(10.5,6.1))
pos = np.array([9.5,8.5,7,6,3.8,2.8,1.3,0.3])
ax.axvline(0,color="#8193a1",lw=1)
ax.axhline(4.9,color="#d3dde3",lw=1)
for p,row in zip(pos,df.itertuples()):
    co="#006d68" if row.actif=="BTC" else "#a84a1a"
    ax.plot([row.borne_basse_pct,row.borne_haute_pct],[p,p],color=co,lw=2.2)
    ax.scatter(row.gain_MAE_pct,p,color=co,s=58,zorder=3)
    ax.text(row.borne_haute_pct+.65,p,f"{row.gain_MAE_pct:.1f} %".replace(".",","),va="center",color=co,fontweight="bold")
ax.set_yticks(pos,[f"{m.replace('_','-')}   /   {a}" for m,a in zip(df.modele,df.actif)])
ax.set_xlim(min(-2,df.borne_basse_pct.min()-1),df.borne_haute_pct.max()+5)
ax.set_ylim(-.45,10.45)
ax.grid(axis="x",alpha=.22)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=7,labelcolor="#18354b")
fig.subplots_adjust(left=.36,right=.96,top=.81,bottom=.18)
fig.text(.035,.925,"Baisse de l’erreur absolue moyenne",fontsize=19,weight="bold",color="#14354b")
fig.text(.035,.865,"Chaque variante est comparée à sa propre référence. Les valeurs positives indiquent un gain.",fontsize=11,color="#3d566c")
fig.text(.035,.665,"2024–2025\n731 jours",weight="bold",color="#18354b")
fig.text(.035,.34,"2025\n365 jours",weight="bold",color="#18354b")
fig.text(.035,.055,"Points : gains relatifs en %. Traits : intervalles indicatifs à 95 % par rééchantillonnage de blocs de 14 jours.",fontsize=9.5,color="#3d566c")
fig.savefig(OUT/"gains_validation.png",dpi=150)
plt.close(fig)
