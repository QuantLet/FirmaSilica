"""Offsetting index between five groups for every version of the law and the owner, groups on the accounts of t-2. Aggregates only."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE=Path(__file__).resolve().parent; O=HERE.parent; F=O.parent; P=F/'tsicl_pilot_20261209'
sys.path.insert(0,str(O/'direct-allyears-1212'))
import score as S
from firmsim import tax_engine as TE
names=['tm2_stored','tm2_pooled','tm2m_stored','tm2m_pooled','haiku']; rows=[]; f=lambda x:round(float(x)/1e6,2)
for t in S.ALL:
    v=np.load(O/f'valuation/{t}.npz'); z=np.load(HERE/f'lawvar_{t}.npz'); m=pd.read_csv(F/f'p128c_1209/score_inputs/{t}.csv')
    assert np.array_equal(m.id,v['id']); o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[v['id']].to_numpy()
    y=v['y'];w=v['weight'];g=np.where(v['available'].astype(bool),v['combined'],0.); prev=m.prev.to_numpy(); pm=prev==1
    FC={k:z[k][o] for k in names[:4]}; FC['haiku']=S.haiku(t).reindex(v['anon']).to_numpy()
    for acc,rev,emp in (('tm2',z['rev2'][o],z['emp2'][o]),):
        over=pm&(rev>TE.CEILING[t]); under=pm&(rev<=TE.CEILING[t])&(emp>=1); masks=[under,over,pm&~(over|under),prev==0,~(pm|(prev==0))]
        for k in names:
            e=np.array([((FC[k]-y)*g*w)[mk].sum() for mk in masks]); rows.append(dict(year=t,groups=acc,forecast=k,net_abs=f(abs(e.sum())),sum_abs_groups=f(np.abs(e).sum()),offset_index=round(1-abs(e.sum())/np.abs(e).sum(),3)))
o=pd.DataFrame(rows); o.to_csv(HERE/'offsetting_lawvar.csv',index=False); pd.set_option('display.width',250)
for acc in ('tm2',):
    q=o[o.groups==acc]; print(acc); print(q.pivot(index='year',columns='forecast',values='offset_index')[names].to_string()); print(q.pivot(index='year',columns='forecast',values='sum_abs_groups')[names].to_string())
    s=q.groupby('forecast')[['net_abs','sum_abs_groups']].sum().loc[names]; s['pooled']=(1-s.net_abs/s.sum_abs_groups).round(3); print(s.to_string())
