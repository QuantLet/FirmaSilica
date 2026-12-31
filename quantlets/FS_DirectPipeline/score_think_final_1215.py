"""Qwen 4 with reasoning, final run (job 332, 1,280 firms a year), next to the matched historical forecast (accounts of t-2, all earlier transitions, separate rates for missing accounts), Haiku and Qwen 4 without reasoning on the same firms. Multipliers linked by the stable firm key. Aggregates only.
Per year and stratum the weight is multiplied by panel firms / answered firms; stratified replicates with FPC on the answered firms."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import score as S
HERE=S.HERE; O=S.O; F=S.F; P=S.P; B=3000; ALL=list(S.ALL); D=HERE/'from_spark_final_1215'
def read(path,extra=None):
    d={t:{} for t in ALL}
    for p in ([extra] if extra else [])+[path]:
        for line in open(p):
            if not line.endswith('\n'): continue
            z=json.loads(line)
            if z['q'] is not None: d[z['year']][z['fid']]=z['q']
    return d
MODELS={'qwen':read(HERE/'qwen_answers.jsonl',HERE/'qwen_reused.jsonl'),'qwen_think':read(D/'qwen_think.jsonl')}
A=np.random.default_rng(121212).standard_normal((B,int(max(v.max() for v in S.KC.values()))+1))
base={}
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); z=np.load(O/f'review2-1214/lawvar_{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T
    assert np.array_equal(ids,v['id']); o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[ids].to_numpy()
    h=S.haiku(t).reindex(v['anon']).to_numpy(); assert np.isfinite(h).all()
    base[t]=dict(ids=ids,groups=groups,pop=pop,anon=v['anon'],y=v['y'],w=v['weight'],g=np.where(v['available'].astype(bool),v['combined'],0.),L=z['tm2m_pooled'][o],h=h)
f=lambda x:round(float(x)/1e6,1)
def run(name,subset=None):
    """subset: dict year -> set of fids to restrict to (for comparisons on common firms)."""
    pts={};sims={};rows=[]
    for t in ALL:
        b=base[t]; m=pd.Series(MODELS[name][t],dtype=float).reindex(b['anon']).to_numpy(); ok=np.isfinite(m)
        if subset is not None: ok&=np.isin(b['anon'],list(subset[t]))
        w=b['w'].copy(); lost=0.; one=0; col=S.KC[t]
        for hh in np.unique(b['groups']):
            ix=np.flatnonzero(b['groups']==hh); k=ok[ix].sum()
            if k==0: lost+=b['w'][ix].sum()
            else: w[ix]*=len(ix)/k
        cols=np.column_stack([(q-b['y'])*b['g']*w for q in (b['L'],b['h'],m)]); cols[~ok]=0; point=cols.sum(0); sim=np.tile(point,(B,1))
        for hh in np.unique(b['groups']):
            ix=np.flatnonzero((b['groups']==hh)&ok); k=len(ix); N=b['pop'][np.flatnonzero(b['groups']==hh)[0]]
            if k==N or k==0: continue
            if k<2: one+=1; continue
            sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-k/N)*k/(k-1)))
        pts[t]=np.abs(point); sims[t]=np.abs(sim)
        rows.append(dict(year=t,answered=int(ok.sum()),weight_not_covered_pct=round(100*lost/b['w'].sum(),2),strata_one_firm=one,mean_p_model=round(np.average(m[ok],weights=w[ok]),3),mean_p_haiku=round(np.average(b['h'][ok],weights=w[ok]),3),mean_register=round(np.average(b['y'][ok],weights=w[ok]),3)))
    def line(label,yrs):
        r=dict(year=label)
        for j,k in enumerate(('matched','haiku',name)): 
            e=sum(sims[t][:,j] for t in yrs); r['err_'+k]=f(sum(pts[t][j] for t in yrs)); r['se_'+k]=f(e.std())
        for j,k in ((0,'matched'),(1,'haiku')):
            gd=sum(sims[t][:,j]-sims[t][:,2] for t in yrs); r[f'gain_vs_{k}']=f(sum(pts[t][j]-pts[t][2] for t in yrs)); r[f'lo_{k}']=f(np.quantile(gd,.025)); r[f'hi_{k}']=f(np.quantile(gd,.975))
        return r
    out=[line(t,[t]) for t in ALL]+[line('2018-2026',ALL),line('without 2024-2025',[t for t in ALL if t not in (2024,2025)]),line('2023-2026',[2023,2024,2025,2026])]
    pd.set_option('display.width',250)
    print('\n=====',name,'' if subset is None else '(common firms)'); print(pd.DataFrame(rows).to_string(index=False)); df=pd.DataFrame(out); print(df.to_string(index=False)); return df
if __name__=='__main__':
    assert all(len(MODELS['qwen'][t])==12800 for t in ALL)
    run('qwen_think').to_csv(HERE/'final_1215_qwen_think.csv',index=False)
    common={t:set(MODELS['qwen_think'][t]) for t in ALL}
    run('qwen',common).to_csv(HERE/'final_1215_qwen_thinkfirms.csv',index=False)
