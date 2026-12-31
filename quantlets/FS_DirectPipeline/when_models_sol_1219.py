"""Paired confidence intervals by kind of year for the four models that answer as the owner, and for Haiku with neutral labels (2024-2026),
against the matched historical forecast. Same panel, weights, replicates and seed as score_lawvar.py and periods_extra_1219.py.
Stored answers only, no model call. Aggregates only. 19 Dec 2026. Copy of when_models_1219.py with gpt-6-sol added (full panel of 19 Dec); nothing else changed."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path.home()/'c6mac/ft/owners12800/review2-1214'; O=HERE.parent; P=O.parent/'tsicl_pilot_20261209'; DA=O/'direct-allyears-1212'
sys.path.insert(0,str(DA))
import score as S
ALL=list(S.ALL); B=S.B; f=lambda x:round(float(x)/1e6,4)
def read(*paths):
    d={t:{} for t in ALL}
    for p in paths:
        for line in open(p):
            if not line.endswith('\n'): continue
            z=json.loads(line)
            if z['q'] is not None: d[z['year']][z['fid']]=z['q']
    return d
ANS=dict(qwen=read(DA/'qwen_reused.jsonl',DA/'qwen_answers.jsonl'),gptoss=read(DA/'from_spark_final_1215/gptoss.jsonl'),nemotron=read(DA/'nemotron_1218/answers_panel.jsonl'),sol=read(DA/'openai_sol_1215/answers.jsonl'),
         masked=read(O/'masked-years-1212/answers.jsonl',O/'masked-2026-1214/answers.jsonl'))
HIST=['tm2m_pooled']; MOD=['haiku','qwen','gptoss','nemotron','sol','masked']
allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); A=np.random.default_rng(121212).standard_normal((B,len(allids))); sims={};pts={};sg={}
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); z=np.load(HERE/f'lawvar_{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T
    o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy()
    y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.)
    FC={k:z[k][o] for k in HIST}; FC['haiku']=S.haiku(t).reindex(v['anon']).to_numpy()
    for k in ('qwen','gptoss','nemotron','sol','masked'):
        m=pd.Series(ANS[k][t],dtype=float).reindex(v['anon']).to_numpy()
        if k=='masked':
            if t<2024: m=np.full(len(y),np.nan)
            else:
                assert np.isfinite(m[g!=0]).all(),(k,t); m=np.where(np.isfinite(m),m,FC['haiku'])   # firms without a valued difference carry no weight in the error
        else: assert np.isfinite(m).all() and len(ANS[k][t])==12800,(k,t)
        FC[k]=m
    names=HIST+MOD; cols=np.column_stack([np.where(np.isfinite(FC[k]),(FC[k]-y)*g*w,0.) for k in names]); point=cols.sum(0); sim=np.tile(point,(B,1)); col=S.KC[t]
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    sims[t]=np.abs(sim);pts[t]=np.abs(point);sg[t]=point
J={k:j for j,k in enumerate(names)}
PER=tuple((str(t),[t]) for t in ALL)+(('2019-2022',[2019,2020,2021,2022]),('2018,2023-2026',[2018,2023,2024,2025,2026]),('2018-2026',ALL),('2019-2021',[2019,2020,2021]),('2023-2026',[2023,2024,2025,2026]),('2024-2026',[2024,2025,2026]),('without 2024-2025',[2018,2019,2020,2021,2022,2023,2026]))
rows=[]
for k in MOD:
    for label,yrs in PER:
        if k=='masked' and min(yrs)<2024: continue
        r=dict(model=k,year=label,B=B,err_model=f(sum(pts[t][J[k]] for t in yrs)),signed_model=f(sg[yrs[0]][J[k]]) if len(yrs)==1 else np.nan)
        for h in HIST+(['haiku'] if k!='haiku' else []):
            gd=sum(sims[t][:,J[h]]-sims[t][:,J[k]] for t in yrs)
            r.update({'err_'+h:f(sum(pts[t][J[h]] for t in yrs)),'gain_'+h:f(sum(pts[t][J[h]]-pts[t][J[k]] for t in yrs)),'lo_'+h:f(np.quantile(gd,.025)),'hi_'+h:f(np.quantile(gd,.975))})
        rows.append(r)
df=pd.DataFrame(rows); out=Path(sys.argv[1]); df.to_csv(out,index=False); pd.set_option('display.width',320); pd.set_option('display.max_columns',40)
print(df.round(1).to_string(index=False))
