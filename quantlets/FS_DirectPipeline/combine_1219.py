"""19 Dec 2026. (a) Reassignment of the probabilities of Haiku and of Sol among comparable firms (within sampling stratum, prior regime and survey weight,
firms with both tax bills, 10,000 permutations a year). (b) Combinations of the stored answers of the language models, with paired confidence intervals.
Same panel, valuation, weights, replicates and seed as when_models_sol_1219.py. Stored answers only. Aggregates only.
usage: combine_1219.py OUT_PERM.csv OUT_COMB.csv"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path.home()/'c6mac/ft/owners12800/review2-1214'; O=HERE.parent; DA=O/'direct-allyears-1212'; sys.path.insert(0,str(DA))
import score as S
ALL=list(S.ALL); B=S.B; NP=10000; f=lambda x:round(float(x)/1e6,2)
def read(*paths):
    d={t:{} for t in ALL}
    for p in paths:
        for line in open(p):
            if not line.endswith('\n'): continue
            z=json.loads(line)
            if z['q'] is not None: d[z['year']][z['fid']]=z['q']
    return d
ANS=dict(qwen=read(DA/'qwen_reused.jsonl',DA/'qwen_answers.jsonl'),gptoss=read(DA/'from_spark_final_1215/gptoss.jsonl'),nemotron=read(DA/'nemotron_1218/answers_panel.jsonl'),sol=read(DA/'openai_sol_1215/answers.jsonl'))
HIST=['tm2m_pooled']; MOD=['haiku','sol','qwen','gptoss','nemotron']; COMB=['pair_equal','four_equal','median_five','pair_prior']
D={}
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); z=np.load(HERE/f'lawvar_{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T
    o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy(); a=v['available'].astype(bool)
    FC={k:z[k][o] for k in HIST}; FC['haiku']=S.haiku(t).reindex(v['anon']).to_numpy()
    for k in MOD[1:]:
        FC[k]=pd.Series(ANS[k][t],dtype=float).reindex(v['anon']).to_numpy(); assert np.isfinite(FC[k]).all() and len(ANS[k][t])==12800
    FC['pair_equal']=(FC['haiku']+FC['sol'])/2; FC['four_equal']=(FC['haiku']+FC['sol']+FC['qwen']+FC['gptoss'])/4; FC['median_five']=np.median(np.column_stack([FC[k] for k in MOD]),axis=1)
    prev=pd.read_csv(S.F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[v['id']].prev.fillna(-1).to_numpy()
    D[t]=dict(prev=prev,FC=FC,y=v['y'],w=v['weight'],a=a,g=np.where(a,v['combined'],0.),groups=groups,pop=pop,col=S.KC[t])
# (a) reassignment
rows=[]
for t in ALL:
    d=D[t]; a=d['a']; gw=(d['g']*d['w'])[a]; y=d['y'][a]; cell=pd.factorize(pd.MultiIndex.from_arrays([d['groups'][a],d['prev'][a],np.round(d['w'][a],9)]))[0]
    order=np.argsort(cell,kind='stable'); cs=cell[order]; starts=np.flatnonzero(np.r_[True,cs[1:]!=cs[:-1]]); ends=np.r_[starts[1:],len(cs)]
    for k in ('haiku','sol'):
        p=d['FC'][k][a]; orig=float(((p-y)*gw).sum()); rng=np.random.default_rng(1219+t); base=float((y*gw).sum()); out=np.empty(NP); po=p[order]; go=gw[order]
        for b in range(NP):
            key=rng.random(len(po)); perm=np.lexsort((key,cs)); out[b]=(po[perm]*go).sum()-base       # permutation within cells
        ab=np.abs(out); rows.append(dict(model=k,year=t,firms=int(a.sum()),cells=len(starts),original=f(abs(orig)),signed=f(orig),mean=f(ab.mean()),lo=f(np.quantile(ab,.025)),hi=f(np.quantile(ab,.975)),closer=int((ab<=abs(orig)).sum()),mean_signed=f(out.mean())))
    print(t,'reassigned',flush=True)
pm=pd.DataFrame(rows); pm.to_csv(sys.argv[1],index=False); pd.set_option('display.width',300); pd.set_option('display.max_columns',40); print(pm.to_string(index=False))
print(pm.groupby('model')[['original','mean']].sum().round(2))
# (b) combinations; weight of Haiku in the pair estimated on the years before t
sgn={t:{k:float(((D[t]['FC'][k]-D[t]['y'])*D[t]['g']*D[t]['w']).sum()) for k in ('haiku','sol')} for t in ALL}; grid=np.linspace(0,1,101); WT={}
for t in ALL:
    prev=[s for s in ALL if s<t]
    WT[t]=.5 if not prev else float(grid[np.argmin([sum(abs(x*sgn[s]['haiku']+(1-x)*sgn[s]['sol']) for s in prev) for x in grid])])
    D[t]['FC']['pair_prior']=WT[t]*D[t]['FC']['haiku']+(1-WT[t])*D[t]['FC']['sol']
print('weight of Haiku estimated on earlier years',WT)
names=HIST+MOD+COMB; allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); A=np.random.default_rng(121212).standard_normal((B,len(allids))); sims={};pts={};sg={}
for t in ALL:
    d=D[t]; cols=np.column_stack([(d['FC'][k]-d['y'])*d['g']*d['w'] for k in names]); point=cols.sum(0); sim=np.tile(point,(B,1))
    for hh in np.unique(d['groups']):
        ix=np.flatnonzero(d['groups']==hh); n=len(ix); N=d['pop'][ix[0]]
        if n==N or n<2: continue
        sim+=A[:,d['col'][ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    sims[t]=np.abs(sim);pts[t]=np.abs(point);sg[t]=point
J={k:j for j,k in enumerate(names)}; wo=lambda *x:[t for t in ALL if t not in x]
PER=tuple((str(t),[t]) for t in ALL)+(('2018-2026',ALL),('2019-2022',[2019,2020,2021,2022]),('2018,2023-2026',[2018,2023,2024,2025,2026]),('2023-2026',[2023,2024,2025,2026]),('2024-2026',[2024,2025,2026]),('without 2023',wo(2023)),('without 2024',wo(2024)))
rows=[]
for k in COMB+['haiku','sol']:
    for label,yrs in PER:
        r=dict(model=k,period=label,err=f(sum(pts[t][J[k]] for t in yrs)),signed=f(sg[yrs[0]][J[k]]) if len(yrs)==1 else np.nan)
        for h in HIST+['haiku','sol']:
            if h==k: continue
            gd=sum(sims[t][:,J[h]]-sims[t][:,J[k]] for t in yrs)
            r.update({'err_'+h:f(sum(pts[t][J[h]] for t in yrs)),'gain_'+h:f(sum(pts[t][J[h]]-pts[t][J[k]] for t in yrs)),'lo_'+h:f(np.quantile(gd,.025)),'hi_'+h:f(np.quantile(gd,.975))})
        rows.append(r)
df=pd.DataFrame(rows); df.to_csv(sys.argv[2],index=False)
print(df[['model','period','err','signed','gain_tm2m_pooled','lo_tm2m_pooled','hi_tm2m_pooled','gain_haiku','lo_haiku','hi_haiku','gain_sol','lo_sol','hi_sol']].round(1).to_string(index=False))
