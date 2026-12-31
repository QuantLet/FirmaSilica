"""The law with historical transition rates, rebuilt in the code of national_audit/lege_gemma_national.py, in four versions
on the accounts of t-2 (revenue, employees and the revenue projection): rates from the stored window (from 2024: years from 2023 on)
or pooled over all earlier years since 2017, with and without classes of their own for firms without accounts of t-2.
The projection is the median natural revenue of Baseline(t-1) on the frame of t-1 (information of t-2), against the same ceiling.
2023 keeps the fixed rates of the original in every version. Firm-level output stays on this machine; stdout is aggregate."""
import os, sys
from pathlib import Path
sys.path.insert(0,str(Path.home()/'c6mac/ft/national_audit'))
from verifica_gemma_national import bs, build, np, pd, registered
from firmsim.clones import sim
from firmsim.clones.common import load_X, SEED
HERE=Path(__file__).resolve().parent; FT=Path.home()/'c6mac/ft'
V=[(a,w) for a in ('tm2','tm2m') for w in ('stored','pooled')]; historic={v:{} for v in V}
prior=registered(2016); xprev=None
def median_above(model,x,rng,ceiling):
    ab=np.zeros(len(x),dtype=bool)
    for start in range(0,len(x),25000):
        block=x.iloc[start:start+25000]; ab[start:start+len(block)]=np.median(model.natural_draws(block,rng),axis=1)>ceiling
    return ab
for t in range(2017,2027):
    known=registered(t); f,_=build(t,prior,known); xa=load_X(t).set_index('cui'); x=xa.reindex(f.index); assert x.target_year.eq(t).all()
    ceiling=bs.TE.CEILING[t-1]; test=bs.TE.ELIGIBILITY_TEST.get(t-1,bs.TE.CEILING[t]); prev=f.prev.to_numpy(); y=f.next.to_numpy()
    ab2=np.zeros(len(f),dtype=bool)
    if xprev is not None:
        common=f.index.intersection(xprev.index); xb=xprev.loc[common]
        ab2[f.index.get_indexer(common)]=median_above(sim.Baseline(t-1),xb,np.random.default_rng(SEED+t-1),ceiling)
    inputs={'tm2':(x.rev_eur_tm2.to_numpy(float),x.emp_tm2.to_numpy(float),ab2)}
    inputs['tm2m']=inputs['tm2']  # as tm2, with firms without accounts of t-2 in classes of their own, with rates estimated like the others
    out={}
    for a,(rev,emp,ab) in inputs.items():
        old=rev<ceiling; new=(prev==0)&(rev>=ceiling)&(rev<test)
        if t>=2023:
            access=1_000_000 if t==2023 else bs.TE.CEILING[t]; forced=(prev==1)&((~(emp>=1))|(rev>=access))
        else: forced=(prev==1)&(rev>=test)
        miss=(np.isnan(rev)|np.isnan(emp)) if a=='tm2m' else np.zeros(len(rev),dtype=bool)
        forced=forced&~miss; old=old&~miss; new=new&~miss
        masks={'noacc1':(prev==1)&miss,'noacc0':(prev==0)&miss,'still':(prev==1)&~forced&~miss,'above':(prev==1)&~forced&ab&~miss,'below':(prev==1)&~forced&~ab&~miss,'forced':forced,'entry':(prev==0)&old,'new':new}
        for w in ('stored','pooled'):
            h=historic[(a,w)]
            if t>2017:
                if t==2023: above,below,forced_rate,entry,new_rate=1-.084,1-.046,0.,.058,0.
                else:
                    earlier=[u for u in h if u<t and (w=='pooled' or u>=2023 or t<2023)]
                    def rate(key,fallback=None):
                        count=sum(h[u][key][0] for u in earlier)
                        if fallback is not None and count<30: return rate(fallback)
                        return sum(h[u][key][1] for u in earlier)/count if count else 0.
                    above,below,forced_rate,entry=rate('above','still'),rate('below'),rate('forced'),rate('entry'); new_rate=rate('new','entry') if t<=2022 else 0.
                legal=np.where(prev==1,np.where(ab,above,below),np.where(prev==0,np.where(old,entry,np.where(new,new_rate,0.)),np.nan))
                if a=='tm2m':
                    e2=[u for u in h if u<t and (w=='pooled' or u>=2023 or t<=2023)]
                    def r2(key,fb):
                        c=sum(h[u][key][0] for u in e2); return sum(h[u][key][1] for u in e2)/c if c>=30 else fb
                    n1,n0=r2('noacc1',below),r2('noacc0',entry); legal[masks['noacc1']]=n1; legal[masks['noacc0']]=n0
                    print(t,a,w,'rates of firms without accounts of t-2: former micro %.3f, former profit %.3f; shares %.3f %.3f'%(n1,n0,masks['noacc1'].mean(),masks['noacc0'].mean()),flush=True)
                legal=np.where(np.isnan(legal),np.nanmean(legal),legal); legal[forced]=forced_rate
                assert np.isfinite(legal).all() and np.all((0<=legal)&(legal<=1)); out[f'{a}_{w}']=legal
                print(t,a,w,'rates above %.3f below %.3f forced %.3f entry %.3f new %.3f'%(above,below,forced_rate,entry,new_rate),'| shares above %.3f forced %.3f missing revenue %.3f'%(masks['above'].mean(),forced.mean(),np.isnan(rev).mean()),flush=True)
            h[t]={k:(int(m.sum()),int(y[m].sum())) for k,m in masks.items()}
    if t>2017:
        row=pd.read_csv(FT/f'p128c_1209/score_inputs/{t}.csv').set_index('id').sort_index()
        ids=pd.read_parquet(FT/f'efn/keys/{t}.parquet').set_index('id').loc[row.index,'cui']
        P={k:pd.Series(val,index=f.index).loc[ids].to_numpy() for k,val in out.items()}
        print(t,'frame',len(f),flush=True)
        xp=x.loc[ids]; np.savez(HERE/f'lawvar_{t}.npz',id=row.index.to_numpy(),rev2=xp.rev_eur_tm2.to_numpy(float),emp2=xp.emp_tm2.to_numpy(float),**P)
    prior,xprev=known,xa
