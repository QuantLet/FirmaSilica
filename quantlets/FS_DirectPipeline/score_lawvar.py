"""Score the four versions of the law (law_variants.py) on the panel against the direct owner (Haiku), like direct-allyears-1212/score.py.
Aggregates only."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path(__file__).resolve().parent; O=HERE.parent; P=O.parent/'tsicl_pilot_20261209'
sys.path.insert(0,str(O/'direct-allyears-1212'))
import score as S
ALL=list(S.ALL); B=S.B; f=lambda x:round(float(x)/1e6,2); names=['tm2_stored','tm2_pooled','tm2m_stored','tm2m_pooled','haiku']
allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); pos={int(v):j for j,v in enumerate(allids)}
A=np.random.default_rng(121212).standard_normal((B,len(allids))); sims={};pts={};rows=[]
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); z=np.load(HERE/f'lawvar_{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T
    o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy()
    y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.)
    FC=dict(**{k:z[k][o] for k in names[:4]},haiku=S.haiku(t).reindex(v['anon']).to_numpy())
    cols=np.column_stack([(FC[k]-y)*g*w for k in names]); point=cols.sum(0); sim=np.tile(point,(B,1)); col=S.KC[t]
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    sims[t]=np.abs(sim);pts[t]=np.abs(point)
    r=dict(year=t,**{'err_'+k:f(pts[t][j]) for j,k in enumerate(names)},**{'signed_'+k:f(point[j]) for j,k in enumerate(names)})
    for j,k in enumerate(names[:4]):
        gd=sims[t][:,j]-sims[t][:,4]; r.update({'gain_'+k:f(pts[t][j]-pts[t][4]),'lo_'+k:f(np.quantile(gd,.025)),'hi_'+k:f(np.quantile(gd,.975))})
    rows.append(r)
for label,yrs in (('2018-2026',ALL),('without 2024-2025',[t for t in ALL if t not in(2024,2025)]),('2024-2026',[2024,2025,2026]),('2018-2023',[t for t in ALL if t<2024]),('without 2023',[t for t in ALL if t!=2023]),('without 2024',[t for t in ALL if t!=2024]),('2018-2022',[t for t in ALL if t<2023]),('2023-2026',[2023,2024,2025,2026])):
    r=dict(year=label,**{'err_'+k:f(sum(pts[t][j] for t in yrs)) for j,k in enumerate(names)})
    for j,k in enumerate(names[:4]):
        gd=sum(sims[t][:,j]-sims[t][:,4] for t in yrs); r.update({'gain_'+k:f(sum(pts[t][j]-pts[t][4] for t in yrs)),'lo_'+k:f(np.quantile(gd,.025)),'hi_'+k:f(np.quantile(gd,.975))})
    rows.append(r)
df=pd.DataFrame(rows); df.to_csv(HERE/'lawvar_scores.csv',index=False); pd.set_option('display.width',280)
print(df[['year']+['err_'+k for k in names]].to_string(index=False))
print(df[['year']+['signed_'+k for k in names]].iloc[:9].to_string(index=False))
for k in names[:4]: print(k); print(df[['year','gain_'+k,'lo_'+k,'hi_'+k]].to_string(index=False))
