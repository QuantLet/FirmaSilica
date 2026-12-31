"""The comparisons made so far for Claude Haiku 5.5 only, for the five language models and for the equal-weight average of Claude Haiku 5.5 and GPT-6 Sol:
four versions of the historical forecast and regression and boosting, all on the accounts of t-2.
Same panel, valuation, weights, stable firm key, replicates and seed as score_lawvar.py and info_t2.py. Stored answers only, no model call.
Aggregates only, totals over the years named, million lei. 22 Dec 2026.
The second file has microenterprise tax alone: signed and absolute error by year, as in sol_extra_1219.py.
usage: all_models_1222.py OUT_COMPARISONS.csv OUT_MICRO.csv"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
O=Path.home()/'c6mac/ft/owners12800'; DA=O/'direct-allyears-1212'; LV=O/'review2-1214'; IT=O/'info-t2-1214/info_t2.py'
src=IT.read_text().split('allids=np.unique')[0]; N={'__file__':str(IT),'__name__':'info_t2'}; exec(compile(src,str(IT),'exec'),N)   # data and refits of info_t2.py, unchanged
S=N['S']; ALL=list(S.ALL); B=S.B; f=lambda x:round(float(x)/1e6,4)
def read(*paths):
    d={t:{} for t in ALL}
    for p in paths:
        for line in open(p):
            if not line.endswith('\n'): continue
            z=json.loads(line)
            if z['q'] is not None: d[z['year']][z['fid']]=z['q']
    return d
ANS=dict(sol=read(DA/'openai_sol_1215/answers.jsonl'),qwen=read(DA/'qwen_reused.jsonl',DA/'qwen_answers.jsonl'),gptoss=read(DA/'from_spark_final_1215/gptoss.jsonl'),nemotron=read(DA/'nemotron_1218/answers_panel.jsonl'))
LAW=['tm2_stored','tm2_pooled','tm2m_stored','tm2m_pooled']; REF=LAW+['regression_t2','boosting_t2']; MOD=['haiku','sol','qwen','gptoss','nemotron','pair']
allids=np.unique(np.concatenate([S.design[str(t)][:,0] for t in ALL])); A=np.random.default_rng(121212).standard_normal((B,len(allids)))
D={}
for t in ALL:
    v=N['val'][t]; z=np.load(LV/f'lawvar_{t}.npz'); o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy(); a=v['available'].astype(bool)
    FC={k:z[k][o] for k in LAW}; FC['regression_t2']=N['fit_logit'](N['d2'],t); FC['boosting_t2']=N['fit_boost'](N['d2'],t); FC['haiku']=S.haiku(t).reindex(v['anon']).to_numpy()
    for k in ANS: FC[k]=pd.Series(ANS[k][t],dtype=float).reindex(v['anon']).to_numpy(); assert len(ANS[k][t])==12800
    FC['pair']=(FC['haiku']+FC['sol'])/2; assert all(np.isfinite(x).all() for x in FC.values())
    D[t]=dict(FC=FC,y=v['y'],w=v['weight'],g=np.where(a,v['combined'],0.),mi=np.where(a,v['micro'],0.)); print(t,'read and fitted',flush=True)
sims={};pts={};ms={};mp={}
for t in ALL:
    d=D[t]; names=list(d['FC']); ids,groups,drawn,pop=S.design[str(t)].T; col=S.KC[t]
    def rep(bill):
        cols=np.column_stack([(d['FC'][k]-d['y'])*d[bill]*d['w'] for k in names]); point=cols.sum(0); sim=np.tile(point,(B,1))
        for hh in np.unique(groups):
            ix=np.flatnonzero(groups==hh); n=len(ix); M=pop[ix[0]]
            if n==M or n<2: continue
            sim+=A[:,col[ix]]@((cols[ix]-cols[ix].mean(0))*np.sqrt((1-n/M)*n/(n-1)))
        return point,sim
    point,sim=rep('mi'); ms[t]={k:np.abs(sim[:,j]) for j,k in enumerate(names)}; mp[t]={k:point[j] for j,k in enumerate(names)}
    point,sim=rep('g')
    sims[t]={k:np.abs(sim[:,j]) for j,k in enumerate(names)}; pts[t]={k:abs(point[j]) for j,k in enumerate(names)}
def gain(a,b,yrs):                                   # error of a less error of b
    d=sum(sims[t][a]-sims[t][b] for t in yrs); return f(sum(pts[t][a]-pts[t][b] for t in yrs)),f(np.quantile(d,.025)),f(np.quantile(d,.975))
err=lambda k,yrs:f(sum(pts[t][k] for t in yrs))
PER=[(str(t),[t]) for t in ALL]+[('2018-2026',ALL),('2024-2026',[2024,2025,2026])]; rows=[]
for k in MOD:
    for label,yrs in PER:
        r=dict(model=k,period=label,err=err(k,yrs))
        for h in REF: r['err_'+h]=err(h,yrs); r['gain_'+h],r['lo_'+h],r['hi_'+h]=gain(h,k,yrs)
        rows.append(r)
a=pd.DataFrame(rows); a.to_csv(sys.argv[1],index=False)
rows=[]
for k in MOD:
    for label,yrs in PER:
        rows.append(dict(model=k,period=label,signed=f(mp[yrs[0]][k]) if len(yrs)==1 else np.nan,err=f(sum(abs(mp[t][k]) for t in yrs))))
b=pd.DataFrame(rows); b.to_csv(sys.argv[2],index=False)
# the Claude Haiku 5.5 rows must reproduce the stored results
R=Path(__file__).resolve().parents[4]/'date_firmsim_v2/results/budget_sim/direct_owner_panel_20261211'; rd=lambda n,k='year':pd.read_csv(R/n,dtype={k:str}).set_index(k)
h=a[a.model=='haiku'].set_index('period'); l=rd('law_variants_20261214.csv'); i=rd('info_t2_20261214.csv')
for p in h.index:
    for v in LAW:
        for x in ('gain_','lo_','hi_'): assert abs(h.loc[p,x+v]-l.loc[p,x+v])<.0051,(p,x+v)
    if p in i.index:
        for v in ('regression_t2','boosting_t2'):
            for x,y in (('gain_','gain_vs_'),('lo_','lo_'),('hi_','hi_')): assert abs(h.loc[p,x+v]-i.loc[p,y+v])<.0051,(p,x+v,h.loc[p,x+v],i.loc[p,y+v])
u=rd('combine_20261219.csv','period'); u=u[u.model=='pair_equal']
assert abs(a[(a.model=='pair')&(a.period=='2018-2026')].iloc[0].gain_tm2m_pooled-u.loc['2018-2026','gain_tm2m_pooled'])<.006
x=pd.read_csv(R/'sol_extra_20261219.csv',dtype={'period':str}).set_index(['model','period']); lv=rd('level_check_collections_20261212.csv'); qw=rd('qwen4_micro_20261214.csv')
for _,z in b.iterrows():
    if z.model in ('haiku','sol'):
        for u1,u2 in (('err','micro_abs'),): assert abs(z[u1]-x.loc[(z.model,z.period),u2])<.0002,(z.model,z.period,u1)
    if z.model=='qwen' and z.period in qw.index: assert abs(lv.loc[z.period,'panel_register']+z.signed-qw.loc[z.period,'panel_qwen'])<.06,(z.period,lv.loc[z.period,'panel_register']+z.signed,qw.loc[z.period,'panel_qwen'])
print('stored results reproduced')
