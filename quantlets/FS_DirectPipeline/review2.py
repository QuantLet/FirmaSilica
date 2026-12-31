"""Second review, free checks, all panel years, aggregates only:
(1) offsetting of signed errors between five groups of firms, C = 1 - |sum_g e_g| / sum_g |e_g|, Claude Haiku 5.5 and Qwen 4;
(2) the micro tax line alone: absolute error of the two models.
Groups (accounts of t-2, register of t-1): former micro with staff at or below the ceiling of year t; former micro above that ceiling;
other former micro; former profit tax; previous regime unknown. Same replicates as direct-allyears-1212/score.py."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path(__file__).resolve().parent; O=HERE.parent; F=O.parent; P=F/'tsicl_pilot_20261209'; D=O/'direct-allyears-1212'
sys.path.insert(0,str(D))
import score as S
from firmsim import tax_engine as TE
ALL=list(S.ALL); B=S.B; f=lambda x:round(float(x)/1e6,2)
Q={t:{} for t in ALL}
for name in ('qwen_reused.jsonl','qwen_answers.jsonl'):
    for z in map(json.loads,(D/name).open()): Q[z['year']][z['fid']]=z['q']
allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); pos={int(v):j for j,v in enumerate(allids)}
A=np.random.default_rng(121212).standard_normal((B,len(allids)))
names=['haiku','qwen']; G=['micro_staff_below','micro_above','micro_other','profit','unknown']
comb={};mic={};off=[];cnt=[]
def replicate(cols,t):
    ids,groups,drawn,pop=S.design[str(t)].T; point=cols.sum(0); sim=np.tile(point,(B,1)); col=S.KC[t]
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    return point,sim
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); m=pd.read_csv(F/f'p128c_1209/score_inputs/{t}.csv'); assert np.array_equal(m.id,v['id'])
    y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.);mi=np.where(a,v['micro'],0.)
    FC=dict(haiku=S.haiku(t).reindex(v['anon']).to_numpy(),qwen=pd.Series(Q[t],dtype=float).reindex(v['anon']).to_numpy())
    assert all(np.isfinite(x).all() for x in FC.values())
    prev=m.prev.to_numpy(); pm=prev==1
    z=np.load(HERE/f'lawvar_{t}.npz'); o_=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy(); rev=z['rev2'][o_]; emp=z['emp2'][o_]
    over=pm&(rev>TE.CEILING[t]); under=pm&(rev<=TE.CEILING[t])&(emp>=1)
    masks=[under,over,pm&~(over|under),prev==0,~(pm|(prev==0))]; assert np.all(np.sum(masks,axis=0)==1)
    cnt.append(dict(year=t,**{G[j]:int(k.sum()) for j,k in enumerate(masks)}))
    comb[t]=replicate(np.column_stack([(FC[k]-y)*g*w for k in names]),t); mic[t]=replicate(np.column_stack([(FC[k]-y)*mi*w for k in names]),t)
    for j,k in enumerate(names):
        e=np.array([((FC[k]-y)*g*w)[mk].sum() for mk in masks]); assert abs(e.sum()-comb[t][0][j])<1
        off.append(dict(year=t,forecast=k,**{'signed_'+G[i]:f(e[i]) for i in range(5)},net_abs=f(abs(e.sum())),sum_abs_groups=f(np.abs(e).sum()),offset_index=round(1-abs(e.sum())/np.abs(e).sum(),3)))
    print(t,'done',flush=True)
pd.set_option('display.width',250)
print(pd.DataFrame(cnt).to_string(index=False))
o=pd.DataFrame(off); o.to_csv(HERE/'offsetting_tm2.csv',index=False)
print(o.pivot(index='year',columns='forecast',values='offset_index')[names].to_string())
print(o.pivot(index='year',columns='forecast',values='sum_abs_groups')[names].to_string())
s=o.groupby('forecast')[['net_abs','sum_abs_groups']].sum().loc[names]; s['offset_index_pooled']=(1-s.net_abs/s.sum_abs_groups).round(3); print(s.to_string())
rows=[]
for n,ys in [(str(t),[t]) for t in ALL]+[('2018-2026',ALL),('without 2022',[u for u in ALL if u!=2022]),('without 2024, 2025',[u for u in ALL if u not in(2024,2025)])]:
    r=dict(years=n,**{'err_'+k:f(sum(abs(mic[t][0][j]) for t in ys)) for j,k in enumerate(names)}); rows.append(r)
ml=pd.DataFrame(rows); ml.to_csv(HERE/'micro_line.csv',index=False); print(ml.to_string(index=False))
old=pd.read_csv(D/'allyears_scores.csv'); assert np.allclose(old['err_haiku'][:9],[f(abs(comb[t][0][0])) for t in ALL]); print('combined errors of Claude Haiku 5.5 identical to allyears_scores.csv')
