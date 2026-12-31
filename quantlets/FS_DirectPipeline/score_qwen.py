"""Qwen 4 (no reasoning) asked directly, all nine panel years, all 12,800 firms a year, against the register and Claude Haiku 5.5.
Same valuation, weights and replicates as score.py (Haiku). Aggregates only."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import score as S
HERE=S.HERE; O=S.O; F=S.F; P=S.P; B=S.B; ALL=list(S.ALL); design=S.design
Q={t:{} for t in ALL}
for name in ('qwen_reused.jsonl','qwen_answers.jsonl'):
    for z in map(json.loads,(HERE/name).open()):
        assert z['fid'] not in Q[z['year']]; Q[z['year']][z['fid']]=z['q']
allids=np.unique(np.concatenate([design[str(t)][:,0] for t in ALL])); pos={int(v):j for j,v in enumerate(allids)}
A=np.random.default_rng(121212).standard_normal((B,len(allids))); sims={};pts={};rows=[];f=lambda x:round(float(x)/1e6,2)
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); ids,groups,drawn,pop=design[str(t)].T
    assert np.array_equal(ids,v['id'])
    m=pd.read_csv(F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[ids]; pm=m.prev.eq(1).to_numpy()
    y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.)
    h=S.haiku(t).reindex(v['anon']).to_numpy(); q=pd.Series(Q[t],dtype=float).reindex(v['anon']).to_numpy()
    assert np.isfinite(h).all() and np.isfinite(q).all() and len(Q[t])==12800,(t,len(Q[t]))
    FC={'haiku':h,'qwen':q}; names=list(FC)
    cols=np.column_stack([(FC[k]-y)*g*w for k in FC]+[w*(1-y)*pm,w*(1-q)*pm]); point=cols.sum(0)
    sim=np.tile(point,(B,1)); col=S.KC[t]
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    sims[t]=np.abs(sim[:,:2]); pts[t]=np.abs(point[:2])
    r=dict(year=t,valued=int(a.sum()),exits_register=round(point[2]),exits_qwen=round(point[3]),qwen_signed=f(point[1]),mean_p_qwen=round(float(np.average(q,weights=w)),3),mean_register=round(float(np.average(y,weights=w)),3))
    for j,k in enumerate(names):
        r['err_'+k]=f(pts[t][j])
        if k!='qwen':
            gd=sims[t][:,j]-sims[t][:,1]; r['gain_vs_'+k]=f(pts[t][j]-pts[t][1]); r['lo_'+k]=f(np.quantile(gd,.025)); r['hi_'+k]=f(np.quantile(gd,.975))
    rows.append(r); print(t,'scored',flush=True)
for label,yrs in (('2018-2026',ALL),('without 2024-2025',[t for t in ALL if t not in (2024,2025)]),('2023-2026',[2023,2024,2025,2026])):
    r=dict(year=label)
    for j,k in enumerate(names):
        r['err_'+k]=f(sum(pts[t][j] for t in yrs))
        if k!='qwen':
            gd=sum(sims[t][:,j]-sims[t][:,1] for t in yrs); r['gain_vs_'+k]=f(sum(pts[t][j]-pts[t][1] for t in yrs)); r['lo_'+k]=f(np.quantile(gd,.025)); r['hi_'+k]=f(np.quantile(gd,.975))
    r['worst_year_qwen']=f(max(pts[t][1] for t in yrs)); r['worst_year_haiku']=f(max(pts[t][0] for t in yrs))
    rows.append(r)
df=pd.DataFrame(rows); df.to_csv(HERE/'qwen_allyears_scores.csv',index=False)
pd.set_option('display.width',260); pd.set_option('display.max_columns',60)
print(df[['year']+['err_'+k for k in names]+['worst_year_qwen','worst_year_haiku']].to_string(index=False))
for k in names[:-1]: print(df[['year','gain_vs_'+k,'lo_'+k,'hi_'+k]].to_string(index=False))
print(df[['year','valued','exits_register','exits_qwen','qwen_signed','mean_p_qwen','mean_register']].to_string(index=False))
old=pd.read_csv(HERE/'allyears_scores.csv'); 
for k in names[:-1]: assert np.allclose(old['err_'+k],df['err_'+k]),k
print('Claude Haiku 5.5 identical to allyears_scores.csv')
