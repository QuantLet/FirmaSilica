"""Paired confidence intervals for further period sums of the historical forecasts against Haiku.
Same code, replicates and seed as ~/c6mac/ft/owners12800/review2-1214/score_lawvar.py; writes nothing there. Aggregates only."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path.home()/'c6mac/ft/owners12800/review2-1214'; O=HERE.parent; P=O.parent/'tsicl_pilot_20261209'
sys.path.insert(0,str(O/'direct-allyears-1212'))
import score as S
ALL=list(S.ALL); B=S.B; f=lambda x:round(float(x)/1e6,4); names=['tm2m_pooled','haiku']
allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); pos={int(v):j for j,v in enumerate(allids)}
A=np.random.default_rng(121212).standard_normal((B,len(allids))); sims={};pts={}
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); z=np.load(HERE/f'lawvar_{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T
    o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy()
    y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.)
    FC=dict(**{k:z[k][o] for k in names[:1]},haiku=S.haiku(t).reindex(v['anon']).to_numpy())
    cols=np.column_stack([(FC[k]-y)*g*w for k in names]); point=cols.sum(0); sim=np.tile(point,(B,1)); col=S.KC[t]
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    sims[t]=np.abs(sim);pts[t]=np.abs(point)
rows=[]
P_=tuple((str(t),[t]) for t in ALL)+(('2018-2022',[2018,2019,2020,2021,2022]),('2023-2026',[2023,2024,2025,2026]),('2018-2026',ALL),
    ('2019-2022',[2019,2020,2021,2022]),('2018,2023-2026',[2018,2023,2024,2025,2026]),('2023,2024,2026',[2023,2024,2026]),('2018,2025',[2018,2025]))
for label,yrs in P_:
    r=dict(year=label,B=B,**{'err_'+k:f(sum(pts[t][j] for t in yrs)) for j,k in enumerate(names)})
    for j,k in enumerate(names[:1]):
        gd=sum(sims[t][:,j]-sims[t][:,1] for t in yrs); r.update({'gain_'+k:f(sum(pts[t][j]-pts[t][1] for t in yrs)),'lo_'+k:f(np.quantile(gd,.025)),'hi_'+k:f(np.quantile(gd,.975))})
    rows.append(r)
df=pd.DataFrame(rows); pd.set_option('display.width',280); pd.set_option('display.max_columns',40)
df.to_csv(Path(__file__).resolve().parent/'periods_extra.csv',index=False)
print(df.to_string(index=False))
