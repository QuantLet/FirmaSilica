"""21 Dec 2026. (a) Five-group decomposition of the gain over the matched historical forecast, for Haiku (check against the paper) and Sol.
(b) Exposure rule with Haiku (check) and with Sol. Same panel, valuation, weights, replicates and seed as combine_1219.py. Stored answers only. Aggregates only.
usage: sol_groups_rule_1221.py OUT_GROUPS.csv OUT_RULE.csv"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path.home()/'c6mac/ft/owners12800/review2-1214'; O=HERE.parent; F=O.parent; P=F/'tsicl_pilot_20261209'; DA=O/'direct-allyears-1212'; sys.path.insert(0,str(DA))
import score as S
from firmsim import tax_engine as TE
ALL=list(S.ALL); B=S.B; f=lambda x:round(float(x)/1e6,2)
sol={t:{} for t in ALL}
for line in open(DA/'openai_sol_1215/answers.jsonl'):
    if line.endswith('\n'):
        z=json.loads(line)
        if z['q'] is not None: sol[z['year']][z['fid']]=z['q']
names=['tm2m_pooled','haiku','sol']; rows=[]; D={}
for t in ALL:
    v=np.load(O/f'valuation/{t}.npz'); z=np.load(HERE/f'lawvar_{t}.npz'); m=pd.read_csv(F/f'p128c_1209/score_inputs/{t}.csv')
    assert np.array_equal(m.id,v['id']); o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy()
    y=v['y'];w=v['weight'];g=np.where(v['available'].astype(bool),v['combined'],0.); prev=m.prev.to_numpy(); pm=prev==1
    FC={k:z[k][o] for k in names[:1]}; FC['haiku']=S.haiku(t).reindex(v['anon']).to_numpy(); FC['sol']=pd.Series(sol[t],dtype=float).reindex(v['anon']).to_numpy()
    assert np.isfinite(FC['sol']).all() and len(sol[t])==12800
    for acc,rev,emp in (('tm2',z['rev2'][o],z['emp2'][o]),):
        over=pm&(rev>TE.CEILING[t]); under=pm&(rev<=TE.CEILING[t])&(emp>=1); masks=[under,over,pm&~(over|under),prev==0,~(pm|(prev==0))]
        for k in names:
            e=np.array([((FC[k]-y)*g*w)[mk].sum() for mk in masks]); rows.append(dict(year=t,groups=acc,forecast=k,net_abs=abs(e.sum())/1e6,sum_abs_groups=np.abs(e).sum()/1e6,offset_index=round(1-abs(e.sum())/np.abs(e).sum(),3)))
    ids,groups,drawn,pop=S.design[str(t)].T; D[t]=dict(FC=FC,y=y,w=w,g=g,groups=groups,pop=pop,col=S.KC[t])
o=pd.DataFrame(rows); PER=(('2018-2022',[2018,2019,2020,2021,2022]),('2023',[2023]),('2024-2026',[2024,2025,2026]),('2018-2026',ALL)); out=[]
for acc in ('tm2',):
    for k in ('haiku','sol'):
        for lab,yrs in PER:
            q=o[(o.groups==acc)&o.year.isin(yrs)]; a=q[q.forecast=='tm2m_pooled'][['net_abs','sum_abs_groups']].sum(); b=q[q.forecast==k][['net_abs','sum_abs_groups']].sum()
            red=a.sum_abs_groups-b.sum_abs_groups; gain=a.net_abs-b.net_abs
            out.append(dict(groups=acc,model=k,period=lab,G_hist=round(a.sum_abs_groups,2),G_model=round(b.sum_abs_groups,2),reduction_G=round(red,2),cancels=round(gain-red,2),gain_total=round(gain,2),offset_model=round(1-b.net_abs/b.sum_abs_groups,3)))
og=pd.DataFrame(out); pd.set_option('display.width',250); print(og.to_string(index=False))
ann=o[o.forecast.isin(['haiku','sol'])].pivot_table(index=['groups','year'],columns='forecast',values=['sum_abs_groups','offset_index']).round(3); print(ann.to_string())
og.to_csv(sys.argv[1],index=False); o.round(3).to_csv(str(sys.argv[1]).replace('.csv','_annual.csv'),index=False)
# (b) exposure rule: model in the years chosen by exposure, historical forecast otherwise
allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); A=np.random.default_rng(121212).standard_normal((B,len(allids))); sims={};pts={}
for t in ALL:
    d=D[t]; cols=np.column_stack([(d['FC'][k]-d['y'])*d['g']*d['w'] for k in names]); point=cols.sum(0); sim=np.tile(point,(B,1))
    for hh in np.unique(d['groups']):
        ix=np.flatnonzero(d['groups']==hh); n=len(ix); N=d['pop'][ix[0]]
        if n==N or n<2: continue
        sim+=A[:,d['col'][ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    sims[t]=np.abs(sim);pts[t]=np.abs(point)
J={k:j for j,k in enumerate(names)}; USE=[2018,2023,2024,2025,2026]; rr=[]
for k in ('haiku','sol'):
    for alt in ('tm2m_pooled',):
        pick=lambda t:J[k] if t in USE else J[alt]
        rule=sum(pts[t][pick(t)] for t in ALL); rs=sum(sims[t][:,pick(t)] for t in ALL); r=dict(model=k,alternative=alt,err_rule=f(rule),err_model=f(sum(pts[t][J[k]] for t in ALL)),err_alt=f(sum(pts[t][J[alt]] for t in ALL)))
        for nm,j in (('alt',J[alt]),('model',J[k])):
            gd=sum(sims[t][:,j] for t in ALL)-rs; r.update({'gain_vs_'+nm:f(sum(pts[t][j] for t in ALL)-rule),'lo_'+nm:f(np.quantile(gd,.025)),'hi_'+nm:f(np.quantile(gd,.975))})
        for t in ALL: r[f'rule_{t}']=f(pts[t][pick(t)])
        rr.append(r)
rr=pd.DataFrame(rr); rr.to_csv(sys.argv[2],index=False); print(rr.iloc[:,:11].to_string(index=False)); print(rr[['model','alternative']+[f'rule_{t}' for t in ALL]].to_string(index=False))
