"""Haiku asked directly against the register, all panel years. Aggregates only.
Joint replicates: one standard-normal multiplier per firm kept across years (stratified variance with finite-population correction)."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path(__file__).resolve().parent; O=HERE.parent; F=O.parent; P=F/'tsicl_pilot_20261209'; B=3000
design=np.load(P/'design.npz'); ALL=range(2018,2027)
# Stable firm key (20261214): the ids of design.npz are drawn anew in each wave, so the multiplier of a firm is linked across years by the
# official firm key, joined here on the data host; only aggregates leave this directory. KC[t] is the column of each firm of wave t.
def _keys():
    k={t:pd.read_parquet(F/f'efn/keys/{t}.parquet',columns=['id','cui']).set_index('id').loc[design[str(t)][:,0],'cui'] for t in ALL}
    assert all(v.notna().all() and v.is_unique for v in k.values()); k={t:v.to_numpy(np.int64) for t,v in k.items()}
    allk=np.unique(np.concatenate(list(k.values()))); return {t:np.searchsorted(allk,v) for t,v in k.items()}
KC=_keys()
def haiku(t):
    if t in (2024,2025):
        reuse=O/'revised-2024-full-pair/reused.jsonl' if t==2024 else O/'reviewed-forward-2025-26/2025/answers.jsonl'
        on={r['fid']:r['q'] for r in map(json.loads,reuse.open())}
        for r in map(json.loads,(O/f'revised-{t}-full-pair/new_answers.jsonl').open()):
            if r['arm']=='on': on[r['fid']]=r['q']
        return pd.Series(on)
    d={}
    for name in ('reused.jsonl','answers.jsonl'):
        if (HERE/name).exists():
            for z in map(json.loads,(HERE/name).open()):
                if z['year']==t: assert z['fid'] not in d; d[z['fid']]=z['q']
    return pd.Series(d,dtype=float)
def main(pilot):
    allids=np.unique(np.concatenate([design[str(t)][:,0] for t in ALL])); pos={int(v):j for j,v in enumerate(allids)}
    A=np.random.default_rng(121212).standard_normal((B,len(allids))); sims={};pts={};rows=[];names=None;f=lambda x:round(float(x)/1e6,2)
    for t in ALL:
        v=np.load(O/f'valuation/{t}.npz'); ids,groups,drawn,pop=design[str(t)].T
        assert np.array_equal(ids,v['id'])
        m=pd.read_csv(F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[ids]; pm=m.prev.eq(1).to_numpy(); pp=m.prev.eq(0).to_numpy()
        y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.)
        h=haiku(t).reindex(v['anon']).to_numpy(); ok=np.isfinite(h)
        if pilot:
            if ok.sum()==0 or t in (2024,2025): continue
            print(t,'answered',int(ok.sum()),'| mean p: haiku',round(h[ok].mean(),3),'register',round(y[ok].mean(),3),'| unweighted mean abs error per firm: haiku',round(np.abs(h-y)[ok].mean(),3))
            for nm,mk in (('  prior micro',pm&ok),('  prior profit',pp&ok),('  prior unknown',~(pm|pp)&ok)):
                if mk.sum(): print(nm,int(mk.sum()),'haiku',round(h[mk].mean(),3),'register',round(y[mk].mean(),3))
            continue
        assert ok.all(),(t,int(ok.sum()))
        FC={'haiku':h}; names=list(FC)
        cols=np.column_stack([(FC[k]-y)*g*w for k in FC]+[w*(1-y)*pm,w*(1-h)*pm]); point=cols.sum(0)
        sim=np.tile(point,(B,1)); col=KC[t]
        for hh in np.unique(groups):
            ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
            if n==N or n<2: continue
            sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
        sims[t]=np.abs(sim[:,:1]); pts[t]=np.abs(point[:1])
        r=dict(year=t,valued=int(a.sum()),exits_register=round(point[1]),exits_haiku=round(point[2]),haiku_signed=f(point[0]))
        for j,k in enumerate(names):
            r['err_'+k]=f(pts[t][j])
        rows.append(r); print(t,'scored',flush=True)
    if pilot: return
    for label,yrs in (('2018-2026',list(ALL)),('without 2024-2025',[t for t in ALL if t not in (2024,2025)]),('2023-2026',[2023,2024,2025,2026])):
        r=dict(year=label)
        for j,k in enumerate(names):
            r['err_'+k]=f(sum(pts[t][j] for t in yrs))
        rows.append(r)
    df=pd.DataFrame(rows); df.to_csv(HERE/'allyears_scores.csv',index=False)
    pd.set_option('display.width',250); print(df[['year']+['err_'+k for k in names]].to_string(index=False)); print(df[['year','valued','exits_register','exits_haiku','haiku_signed']].to_string(index=False))
if __name__=='__main__': main('--pilot' in sys.argv)
