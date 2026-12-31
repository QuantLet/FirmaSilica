"""Share of firms affected (Table 9, Table 27): how much of it is firms that the calculator excludes under both sets of rules,
and the share among firms that at least one set of rules admits. Same definition as ai_use_indicator.exposed (micro tax alone).
Aggregates only; a count under five is not written."""
import json, os, sys, numpy as np, pandas as pd
from pathlib import Path
W=Path.home()/'c6mac/ft/owners12800/direct-allyears-1212'; sys.path.insert(0,str(W))
import score as S
PR=Path.home()/'Documents/2026 Digital Clone'; os.environ.setdefault('FIRMSIM_DATA',str(PR/'date_firmsim_v2')); sys.path.insert(0,str(PR))
from firmsim.clones import c6p_llm as llm
from firmsim.clones.c6_rules_text import Arm
ARM=Arm('anon'); R=PR/'date_firmsim_v2/results/budget_sim/direct_owner_panel_20261211'
def flags(t,rows):
    cols={k:[] for k in ('ex','both','both_ceiling','both_employee','admitted','blank')}
    for r in rows:
        v=r['values']
        if 'revenue' not in v or not r['activity']:
            for k in cols: cols[k].append(np.nan)
            continue
        rev=v['revenue']; pr=v.get('profit',0); d=dict(revenue=rev,margin=pr/rev if rev else 0,employees=v.get('employees',0)); res=[]
        for y in (t,t-1):
            z=llm.tax_tool_p(y,ARM,r['activity'],d,regime='micro'); w=z.get('warning',''); res.append((z['tax_paid_by_firm'],z.get('micro_rate'),'ceiling' in w,'employee' in w))
        e=res[0]!=res[1]; ce=res[0][2] and res[1][2]; em=res[0][3] and res[1][3]; out_both=(res[0][2] or res[0][3]) and (res[1][2] or res[1][3])
        for k,x in zip(cols,(e,e and out_both,e and ce,e and out_both and not ce,not out_both,'employees' not in v)): cols[k].append(float(x))
    return {k:np.array(x) for k,x in cols.items()}
ind=pd.read_csv(R/'ai_use_indicator_annual_20261219.csv').set_index('year'); out=[]
for t in S.ALL:
    v=np.load(S.O/f'valuation/{t}.npz'); path=S.O/f'revised-{t}-full-pair/inputs.jsonl' if t in (2024,2025) else W/f'inputs_{t}.jsonl'
    rows={r['fid']:r for r in map(json.loads,path.open())}; c=flags(t,[rows[int(i)] for i in v['anon']]); w=v['weight']; k=~np.isnan(c['ex'])
    sh=lambda x,m: 100*float(np.average(x[m],weights=w[m])); n=lambda x: (int(np.nansum(x)) if np.nansum(x)>=5 or np.nansum(x)==0 else np.nan)
    assert abs(sh(c['ex'],k)/100-ind.loc[t,'Em_firms'])<5e-5, t
    out.append(dict(year=t,firms_with_revenue_and_activity=int(k.sum()),share_affected=round(sh(c['ex'],k),4),
        points_excluded_under_both=round(sh(c['both'],k),4),points_excluded_ceiling_both=round(sh(c['both_ceiling'],k),4),points_excluded_employee_both=round(sh(c['both_employee'],k),4),
        n_affected=n(c['ex']),n_affected_excluded_under_both=n(c['both']),share_admitted_by_one_set=round(sh(c['admitted'],k),4),
        share_affected_among_admitted=round(sh(c['ex'],k&(c['admitted']==1)),4),share_no_employee_number=round(sh(c['blank'],k),4)))
df=pd.DataFrame(out); pd.set_option('display.width',260); print(df.to_string(index=False)); df.to_csv(R/'exposure_admitted_20261219.csv',index=False)
