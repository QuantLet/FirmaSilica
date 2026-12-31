"""Masked-year Haiku against the register and the original Haiku answers. Aggregates only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; O=HERE.parent; P=Path.home()/'c6mac/ft/tsicl_pilot_20261209'; B=3000
design=np.load(P/'design.npz'); EXPECT={2024:108798813,2025:14965291}
def original(t):
    reuse=O/'revised-2024-full-pair/reused.jsonl' if t==2024 else O/'reviewed-forward-2025-26/2025/answers.jsonl'
    on={r['fid']:r['q'] for r in map(json.loads,reuse.open())}
    for r in map(json.loads,(O/f'revised-{t}-full-pair/new_answers.jsonl').open()):
        if r['arm']=='on': on[r['fid']]=r['q']
    return pd.Series(on)
def masked(t):
    d={}
    p=HERE/'answers.jsonl'
    if p.exists():
        for z in map(json.loads,p.open()):
            if z['year']==t: d[z['fid']]=z['q']
    return pd.Series(d,dtype=float)
def score(t,mq,full,rows):
    v=np.load(O/f'valuation/{t}.npz'); ids,groups,drawn,pop=design[str(t)].T
    assert np.array_equal(ids,v['id'])
    m=pd.read_csv(Path.home()/f'c6mac/ft/p128c_1209/score_inputs/{t}.csv').set_index('id').loc[ids]; pm=m.prev.eq(1).to_numpy()
    h=original(t).reindex(v['anon']).to_numpy(); q=mq.reindex(v['anon']).to_numpy(); ok=np.isfinite(q)
    y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.)
    base=float(((h-y)*g*w).sum()); assert round(abs(base))==EXPECT[t]
    f=lambda x:round(float(x)/1e6,2)
    if not full:
        print(t,'answered',int(ok.sum()),'| mean p masked',round(q[ok].mean(),4),'original',round(h[ok].mean(),4),'register',round(y[ok].mean(),4),'| corr masked-original',round(np.corrcoef(q[ok],h[ok])[0,1],3),'| mean abs diff',round(np.abs(q[ok]-h[ok]).mean(),4))
        for nm,mk in (('prior micro',pm&ok),('others',~pm&ok)): print('  ',nm,int(mk.sum()),'masked',round(q[mk].mean(),4),'original',round(h[mk].mean(),4),'register',round(y[mk].mean(),4))
        return
    assert ok.all() and len(mq)==12800
    cols=np.column_stack([(h-y)*g*w,(q-y)*g*w,w*(1-y)*pm,w*(1-h)*pm,w*(1-q)*pm]); point=cols.sum(0)
    sim=np.tile(point,(B,1)); rng=np.random.default_rng(1212+t)
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=rng.standard_normal((B,n))@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    E=np.abs(sim[:,:2]); e=np.abs(point[:2]); ci=lambda x:[f(z) for z in np.quantile(x,[.025,.975])]
    for j,k in enumerate(('haiku_original','haiku_masked')):
        lo,hi=ci(E[:,j]); rows.append(dict(year=t,item='abs_error_'+k,mn_lei=f(e[j]),low95=lo,high95=hi,signed_mn_lei=f(point[j])))
    for j,k in ((0,'haiku_original'),):
        lo,hi=ci(E[:,j]-E[:,1]); rows.append(dict(year=t,item='gain_of_masked_over_'+k,mn_lei=f(e[j]-e[1]),low95=lo,high95=hi))
    rows.append(dict(year=t,item='exits_register/original/masked',mn_lei=None,low95=round(point[2]),high95=round(point[3]),signed_mn_lei=round(point[4])))
    rows.append(dict(year=t,item='brier_original/masked; mean_abs_diff',mn_lei=None,low95=round(float(np.average((h-y)**2,weights=w)),4),high95=round(float(np.average((q-y)**2,weights=w)),4),signed_mn_lei=round(float(np.abs(q-h).mean()),4)))
    return E
if __name__=='__main__':
    if sys.argv[1:]==['archive']:
        for t in (2024,2025):
            r=[]; score(t,original(t),True,r); print(pd.DataFrame(r).to_string(index=False))
    else:
        full=all(len(masked(t))==12800 for t in (2024,2025)); r=[]; Es={}
        for t in (2024,2025): Es[t]=score(t,masked(t),full,r)
        if full:
            f=lambda x:round(float(x)/1e6,2)
            for j,k in ((0,'haiku_original'),):
                g=sum(Es[t][:,j]-Es[t][:,1] for t in Es); pt=sum(x['mn_lei'] for x in r if x['item']=='gain_of_masked_over_'+k)
                r.append(dict(year='2024-2025',item='gain_of_masked_over_'+k+' (years drawn independently)',mn_lei=round(pt,2),low95=f(np.quantile(g,.025)),high95=f(np.quantile(g,.975))))
            df=pd.DataFrame(r); df.to_csv(HERE/'masked_scores.csv',index=False); print(df.to_string(index=False))
