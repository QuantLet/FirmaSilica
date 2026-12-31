"""GPT-6 Sol next to Haiku on the quantities reported so far for Haiku only: sub-periods against the historical forecasts on the same accounts,
exits, microenterprise tax alone, Brier score. Same panel, weights, stable firm key, replicates and seed as when_models_sol_1219.py.
Stored answers only, no model call. Aggregates only. 19 Dec 2026."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path.home()/'c6mac/ft/owners12800/review2-1214'; O=HERE.parent; DA=O/'direct-allyears-1212'
sys.path.insert(0,str(DA))
import score as S
ALL=list(S.ALL); B=S.B; f=lambda x:round(float(x)/1e6,4)
sol={t:{} for t in ALL}
for line in open(DA/'openai_sol_1215/answers.jsonl'):
    z=json.loads(line)
    if z['q'] is not None: sol[z['year']][z['fid']]=z['q']
HIST=['tm2m_pooled','tm2m_stored','tm2_pooled','tm2_stored']; MOD=['haiku','sol']; names=HIST+MOD
allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); A=np.random.default_rng(121212).standard_normal((B,len(allids)))
def rep(cols,t,groups,pop):
    point=cols.sum(0); sim=np.tile(point,(B,1)); col=S.KC[t]
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    return point,sim
C={};M={};X={};BR={}; yr=[]
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); z=np.load(HERE/f'lawvar_{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T
    o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy()
    y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.);mi=np.where(a,v['micro'],0.)
    m=pd.read_csv(S.F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[ids]; pm=m.prev.eq(1).to_numpy()
    FC={k:z[k][o] for k in HIST}; FC['haiku']=S.haiku(t).reindex(v['anon']).to_numpy()
    FC['sol']=pd.Series(sol[t],dtype=float).reindex(v['anon']).to_numpy(); assert all(np.isfinite(FC[k]).all() for k in names),t
    C[t]=rep(np.column_stack([(FC[k]-y)*g*w for k in names]),t,groups,pop)                      # combined liability, lei
    M[t]=rep(np.column_stack([(FC[k]-y)*mi*w for k in names]),t,groups,pop)                     # microenterprise tax alone, lei
    X[t]=rep(np.column_stack([w*(1-y)*pm]+[w*(1-FC[k])*pm for k in names]),t,groups,pop)        # exits among firms that were microenterprises
    BR[t]=rep(np.column_stack([w*(FC[k]-y)**2/w.sum() for k in names]),t,groups,pop)            # Brier score, weights fixed
J={k:j for j,k in enumerate(names)}; q=lambda d:(np.quantile(d,.025),np.quantile(d,.975))
PER=tuple((str(t),[t]) for t in ALL)+(('2018-2026',ALL),('2018-2022',[2018,2019,2020,2021,2022]),('2019-2022',[2019,2020,2021,2022]),('2018,2023-2026',[2018,2023,2024,2025,2026]),('2023-2026',[2023,2024,2025,2026]),('2024-2026',[2024,2025,2026]),('without 2023',[t for t in ALL if t!=2023]),('without 2024-2025',[t for t in ALL if t not in (2024,2025)]))
rows=[]
for k in MOD:
    for label,yrs in PER:
        r=dict(model=k,period=label,err=f(sum(abs(C[t][0][J[k]]) for t in yrs)),micro_abs=f(sum(abs(M[t][0][J[k]]) for t in yrs)))
        if len(yrs)==1:
            t=yrs[0]; r.update(signed=f(C[t][0][J[k]]),micro_signed=f(M[t][0][J[k]]),profit_signed=f(C[t][0][J[k]]-M[t][0][J[k]]),exits_register=round(X[t][0][0]),exits=round(X[t][0][1+J[k]]),brier=round(BR[t][0][J[k]],4))
            lo,hi=q(BR[t][1][:,J['sol']]-BR[t][1][:,J['haiku']]); r.update(brier_sol_less_haiku=round(BR[t][0][J['sol']]-BR[t][0][J['haiku']],4),brier_lo=round(lo,4),brier_hi=round(hi,4))
            for h in ('tm2m_pooled',): r['exits_'+h]=round(X[t][0][1+J[h]])
        for h in HIST+[x for x in MOD if x!=k]:
            gd=sum(np.abs(C[t][1][:,J[h]])-np.abs(C[t][1][:,J[k]]) for t in yrs); lo,hi=q(gd)
            r.update({'err_'+h:f(sum(abs(C[t][0][J[h]]) for t in yrs)),'gain_'+h:f(sum(abs(C[t][0][J[h]])-abs(C[t][0][J[k]]) for t in yrs)),'lo_'+h:f(lo),'hi_'+h:f(hi)})
            gm=sum(np.abs(M[t][1][:,J[h]])-np.abs(M[t][1][:,J[k]]) for t in yrs); lo,hi=q(gm)
            r.update({'microerr_'+h:f(sum(abs(M[t][0][J[h]]) for t in yrs)),'microgain_'+h:f(sum(abs(M[t][0][J[h]])-abs(M[t][0][J[k]]) for t in yrs)),'microlo_'+h:f(lo),'microhi_'+h:f(hi)})
        rows.append(r)
df=pd.DataFrame(rows); df.to_csv(sys.argv[1],index=False); pd.set_option('display.width',330); pd.set_option('display.max_columns',60)
for k in MOD:
    d=df[df.model==k]; print(k); print(d[['period','err','signed','micro_signed','profit_signed','micro_abs','exits_register','exits','exits_tm2m_pooled','brier']].round(1).to_string(index=False))
    print(d[['period']+[c+h for h in ('tm2m_pooled','tm2m_stored','tm2_pooled','tm2_stored') for c in ('err_','gain_','lo_','hi_')]].round(1).to_string(index=False))
