"""Regression and boosting with the information of the owner's prompt: accounts of t-2 (no accounts of t-1), register of t-1.
History: the year t-1 keeps its regime and loses turnover, margin, employees and the filing flag. Fiscal variables: the two tax
bills and the revenue relative to the ceiling are recomputed on the accounts of t-2 with the calculator given to the owner
(rules of year t); subscribed capital is dropped. Training years are built the same way (2017 has no prompt: fiscal variables missing).
Scored like direct-allyears-1212/score.py. Aggregates only."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent; O=HERE.parent; F=O.parent; P=F/'tsicl_pilot_20261209'
sys.path.insert(0,str(O/'direct-allyears-1212')); sys.path.insert(0,str(O/'reviewed-forward-2025-26')); sys.path.insert(0,str(P))
import score as S
from pilot import numeric
from firmsim.clones import c6p_llm as llm
from firmsim.clones.c6_rules_text import Arm
from firmsim.clones.c6_llm import CEILING
ARM=Arm('anon'); ALL=list(S.ALL); B=S.B
def prompt_vars(t):
    p=O/f'revised-{t}-full-pair/inputs.jsonl' if t in (2024,2025) else O/f'direct-allyears-1212/inputs_{t}.jsonl'
    out={}
    for r in map(json.loads,p.open()):
        v=r['values']; rev,pr,emp=v.get('revenue'),v.get('profit'),v.get('employees'); m=pp=ratio=np.nan
        if rev is not None and pr is not None and emp is not None:
            d={'revenue':rev,'margin':pr/rev if rev else 0,'employees':emp}
            try: pp=llm.tax_tool_p(r['year'],ARM,r['activity'],d,'profit',profit=pr)['tax_paid_by_firm']
            except (ValueError,TypeError,KeyError): pass
            try:
                if r['activity']: m=llm.tax_tool_p(r['year'],ARM,r['activity'],d,'micro',profit=pr)['tax_paid_by_firm']
            except (ValueError,TypeError,KeyError): pass
        if rev is not None: ratio=ARM.to_eur(float(rev))/CEILING[t]
        out[r['fid']]=(m,pp,ratio)
    assert len(out)==12800; return out
def t2(d,pv,anon):
    d=dict(d); h=d['history'].copy(); h[:,-1,[0,1,2,4]]=np.nan; d['history']=h
    s=d['static'].copy(); s[:,:4]=np.nan
    if pv is not None: s[:,:3]=np.array([pv[int(a)] for a in anon])
    d['static']=s; return d
def fit_logit(data,t):
    yrs=[s for s in data if s<t]; w=np.concatenate([data[s]['weight']/np.mean(data[s]['weight']) for s in yrs]); y=np.concatenate([data[s]['label'] for s in yrs])
    z=np.concatenate([numeric(data[s]) for s in yrs]); sc=StandardScaler().fit(z,sample_weight=w); act=sc.var_>1e-10
    clf=LogisticRegression(C=1.,max_iter=600,tol=1e-5).fit(np.clip(sc.transform(z)[:,act],-12,12),y,sample_weight=w)
    return clf.predict_proba(np.clip(sc.transform(numeric(data[t]))[:,act],-12,12))[:,1]
def fit_boost(data,t):
    past=[data[y] for y in range(2017,t)]
    z=np.concatenate([numeric(d) for d in past]);y=np.concatenate([d['label'] for d in past]);w=np.concatenate([d['weight']/d['weight'].mean() for d in past])
    sc=StandardScaler().fit(z,sample_weight=w);act=sc.var_>1e-10
    model=HistGradientBoostingClassifier(max_iter=200,learning_rate=.1,early_stopping=False,random_state=0).fit(np.clip(sc.transform(z)[:,act],-12,12),y,sample_weight=w)
    return model.predict_proba(np.clip(sc.transform(numeric(data[t]))[:,act],-12,12))[:,1]
data={t:dict(np.load(P/f'input/{t}.npz')) for t in range(2017,2027)}
val={t:np.load(O/f'valuation/{t}.npz') for t in ALL}
d2={2017:t2(data[2017],None,None)}; cover=[]
for t in ALL:
    assert np.array_equal(val[t]['id'],data[t]['id']); pv=prompt_vars(t); d2[t]=t2(data[t],pv,val[t]['anon'])
    s=d2[t]['static']; cover.append(dict(year=t,micro_bill=int(np.isfinite(s[:,0]).sum()),profit_bill=int(np.isfinite(s[:,1]).sum()),revenue_ratio=int(np.isfinite(s[:,2]).sum())))
print(pd.DataFrame(cover).to_string(index=False),flush=True)
allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); pos={int(v):j for j,v in enumerate(allids)}
A=np.random.default_rng(121212).standard_normal((B,len(allids))); sims={};pts={};rows=[];f=lambda x:round(float(x)/1e6,2)
for t in ALL:
    v=val[t]; ids,groups,drawn,pop=S.design[str(t)].T
    y=v['y'];w=v['weight'];a=v['available'].astype(bool);g=np.where(a,v['combined'],0.)
    h=S.haiku(t).reindex(v['anon']).to_numpy(); assert np.isfinite(h).all()
    FC={'regression_t2':fit_logit(d2,t),'boosting_t2':fit_boost(d2,t),'haiku':h}; names=list(FC)
    cols=np.column_stack([(FC[k]-y)*g*w for k in FC]); point=cols.sum(0); sim=np.tile(point,(B,1)); col=S.KC[t]
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    sims[t]=np.abs(sim); pts[t]=np.abs(point); r=dict(year=t)
    for j,k in enumerate(names):
        r['err_'+k]=f(pts[t][j]); r['signed_'+k]=f(point[j])
        if k!='haiku': gd=sims[t][:,j]-sims[t][:,2]; r['gain_vs_'+k]=f(pts[t][j]-pts[t][2]); r['lo_'+k]=f(np.quantile(gd,.025)); r['hi_'+k]=f(np.quantile(gd,.975))
    rows.append(r); print(t,'scored',flush=True)
for label,yrs in (('2018-2026',ALL),('without 2024-2025',[t for t in ALL if t not in (2024,2025)])):
    r=dict(year=label)
    for j,k in enumerate(names):
        r['err_'+k]=f(sum(pts[t][j] for t in yrs))
        if k!='haiku': gd=sum(sims[t][:,j]-sims[t][:,2] for t in yrs); r['gain_vs_'+k]=f(sum(pts[t][j]-pts[t][2] for t in yrs)); r['lo_'+k]=f(np.quantile(gd,.025)); r['hi_'+k]=f(np.quantile(gd,.975))
    rows.append(r)
df=pd.DataFrame(rows); df.to_csv(HERE/'info_t2_scores.csv',index=False); pd.set_option('display.width',260)
print(df[['year']+['err_'+k for k in names]].to_string(index=False))
for k in ('regression_t2','boosting_t2'): print(df[['year','gain_vs_'+k,'lo_'+k,'hi_'+k]].to_string(index=False))
old=pd.read_csv(O/'direct-allyears-1212/allyears_scores.csv')
assert np.allclose(old['err_haiku'][:9],df['err_haiku'][:9])
print('Claude Haiku 5.5 identical to allyears_scores.csv')
