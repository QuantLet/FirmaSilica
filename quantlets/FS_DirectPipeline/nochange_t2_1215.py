"""Law applied mechanically with the information of the owner's prompt (15 Dec 2026). Aggregates only.
Regime of t-1 from the register; the access test of year t is applied to the accounts of t-2
given to the owner (revenue and employees in the prompt values).
Unknown revenue passes the ceiling test, unknown
employees fail the employee test from 2023; variant *_k keeps firms with unknown employees.
Same valuation, weights, stable firm key and 3,000 replicates as score.py."""
import json, sys
import numpy as np, pandas as pd
import score as S
from firmsim import legal as TE
from firmsim.clones.c6_rules_text import Arm
ARM=Arm('anon'); B=S.B; ALL=S.ALL; f=lambda x:round(float(x)/1e6,2); O=S.O
def access_t2(t,anon,keep_unknown_emp=False):
    p=O/f'revised-{t}-full-pair/inputs.jsonl' if t in (2024,2025) else O/f'direct-allyears-1212/inputs_{t}.jsonl'
    d={}
    for r in map(json.loads,p.open()):
        v=r['values']; rev,emp=v.get('revenue'),v.get('employees')
        d[int(r['fid'])]=(np.nan if rev is None else ARM.to_eur(float(rev)), np.nan if emp is None else float(emp))
    assert len(d)==12800
    a=np.array([d[int(x)] for x in anon]); rev,emp=a[:,0],a[:,1]
    if t>=2023:
        noemp=~(emp>=1) if not keep_unknown_emp else (emp<1)
        lose=noemp|(rev>=(1_000_000 if t==2023 else TE.CEILING[t]))
    else: lose=rev>=TE.ELIGIBILITY_TEST.get(t-1,TE.CEILING[t])
    return ~lose,int(np.isnan(rev).sum()),int(np.isnan(emp).sum())
def main():
    A=np.random.default_rng(121212).standard_normal((B,len(np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])))))
    names=['haiku','mech_t2_m','mech_t2_p','mech_t2_m_k','mech_t2_p_k']; sims={};pts={};rows=[]
    for t in ALL:
        v=np.load(S.O/f'valuation/{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T
        assert np.array_equal(ids,v['id'])
        m=pd.read_csv(S.F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[ids]
        pm=m.prev.eq(1).to_numpy(); unk=m.prev.isna().to_numpy()
        acc2,nrev,nemp=access_t2(t,v['anon']); acc2k,_,_=access_t2(t,v['anon'],True)
        y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.)
        h=S.haiku(t).reindex(v['anon']).to_numpy(); assert np.isfinite(h).all()
        FC={'haiku':h,'mech_t2_m':((pm|unk)&acc2).astype(float),'mech_t2_p':(pm&acc2).astype(float),
            'mech_t2_m_k':((pm|unk)&acc2k).astype(float),'mech_t2_p_k':(pm&acc2k).astype(float)}
        cols=np.column_stack([(FC[k]-y)*g*w for k in names]); point=cols.sum(0)
        sim=np.tile(point,(B,1)); col=S.KC[t]
        for hh in np.unique(groups):
            ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
            if n==N or n<2: continue
            sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
        sims[t]=np.abs(sim); pts[t]=np.abs(point)
        r=dict(year=t,missing_rev_t2=nrev,missing_emp_t2=nemp,prior_micro=int(pm.sum()),no_access_t2=int((pm&~acc2).sum()))
        for j,k in enumerate(names): r['err_'+k]=f(pts[t][j]); r['signed_'+k]=f(point[j])
        for j in range(1,5):
            gd=sims[t][:,j]-sims[t][:,0]; k=names[j]+'_less_haiku'; r[k]=f(pts[t][j]-pts[t][0]); r[k+'_lo']=f(np.quantile(gd,.025)); r[k+'_hi']=f(np.quantile(gd,.975))
        rows.append(r)
    for label,yrs in (('2018-2026',list(ALL)),('without 2022',[t for t in ALL if t!=2022]),('2023-2026',[2023,2024,2025,2026]),('2024-2026',[2024,2025,2026])):
        r=dict(year=label)
        for j,k in enumerate(names): r['err_'+k]=f(sum(pts[t][j] for t in yrs))
        for j in range(1,5):
            gd=sum(sims[t][:,j]-sims[t][:,0] for t in yrs); k=names[j]+'_less_haiku'; r[k]=f(sum(pts[t][j]-pts[t][0] for t in yrs)); r[k+'_lo']=f(np.quantile(gd,.025)); r[k+'_hi']=f(np.quantile(gd,.975))
        rows.append(r)
    df=pd.DataFrame(rows); df.to_csv(S.HERE/'nochange_t2_1215.csv',index=False); pd.set_option('display.width',300)
    print(df[['year','missing_rev_t2','missing_emp_t2','prior_micro','no_access_t2']].to_string(index=False))
    print(df[['year']+['err_'+k for k in names]].to_string(index=False))
    print(df[['year']+['signed_'+k for k in names]].to_string(index=False))
    for j in names[1:]: print(df[['year']+[c for c in df.columns if c.startswith(j+'_less')]].to_string(index=False))
if __name__=='__main__': main()
