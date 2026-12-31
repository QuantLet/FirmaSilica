"""Masked-year Haiku against the register and the original Haiku answers. Aggregates only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; O=HERE.parent; P=Path.home()/'c6mac/ft/tsicl_pilot_20261209'; B=3000
design=np.load(P/'design.npz'); EXPECT={2026:0.32}   # mn lei, original Haiku in allyears_scores.csv
def original(t):
    d={}
    for name in ('reused.jsonl','answers.jsonl'):
        for z in map(json.loads,(O/'direct-allyears-1212'/name).open()):
            if z['year']==t: d[z['fid']]=z['q']
    return pd.Series(d,dtype=float)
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
    base=float(((h-y)*g*w).sum()); assert round(abs(base)/1e6,2)==EXPECT[t],base
    f=lambda x:round(float(x)/1e6,2)
    if not full:
        print(t,'answered',int(ok.sum()),'| mean p masked',round(q[ok].mean(),4),'original',round(h[ok].mean(),4),'register',round(y[ok].mean(),4),'| corr masked-original',round(np.corrcoef(q[ok],h[ok])[0,1],3),'| mean abs diff',round(np.abs(q[ok]-h[ok]).mean(),4))
        for nm,mk in (('prior micro',pm&ok),('others',~pm&ok)): print('  ',nm,int(mk.sum()),'masked',round(q[mk].mean(),4),'original',round(h[mk].mean(),4),'register',round(y[mk].mean(),4))
        return
    assert ok[a].all() and int(a.sum())==9625,(int(ok[a].sum()),int(a.sum()))   # 14 Dec: only the valued firms were asked
    q=np.where(a,q,h)   # the other firms carry no tax (g=0); their column is zero for every forecast
    cols=np.column_stack([(h-y)*g*w,(q-y)*g*w,w*(1-y)*pm*a,w*(1-h)*pm*a,w*(1-q)*pm*a]); point=cols.sum(0)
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
    rows.append(dict(year=t,item='exits_among_valued_firms_register/original/masked',mn_lei=None,low95=round(point[2]),high95=round(point[3]),signed_mn_lei=round(point[4])))
    rows.append(dict(year=t,item='valued_firms_brier_original/masked; mean_abs_diff',mn_lei=None,low95=round(float(np.average(((h-y)**2)[a],weights=w[a])),4),high95=round(float(np.average(((q-y)**2)[a],weights=w[a])),4),signed_mn_lei=round(float(np.abs(q-h)[a].mean()),4)))
    rows.append(dict(year=t,item='valued_firms_weighted_mean_p_register/original/masked',mn_lei=None,low95=round(float(np.average(y[a],weights=w[a])),4),high95=round(float(np.average(h[a],weights=w[a])),4),signed_mn_lei=round(float(np.average(q[a],weights=w[a])),4)))
    return E
if __name__=='__main__':
    if sys.argv[1:]==['archive']:
        for t in (2026,):
            r=[]; score(t,original(t),True,r); print(pd.DataFrame(r).to_string(index=False))
    else:
        full=len(sys.argv)>1 and sys.argv[1]=='full'; r=[]; Es={}
        for t in (2026,): Es[t]=score(t,masked(t),full,r)
        if full:
            df=pd.DataFrame(r); df.to_csv(HERE/'masked_scores.csv',index=False); print(df.to_string(index=False))
