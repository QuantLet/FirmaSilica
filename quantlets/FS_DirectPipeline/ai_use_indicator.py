"""Exposure of firms to a change of rules, known before the forecast (docs/AI_USE_INDICATOR_20261212.md). Aggregates only."""
import json, os, sys, numpy as np, pandas as pd
from pathlib import Path
import score as S
PR=Path.home()/'Documents/2026 Digital Clone'; os.environ.setdefault('FIRMSIM_DATA',str(PR/'date_firmsim_v2')); sys.path.insert(0,str(PR))
from firmsim.clones import c6p_llm as llm
from firmsim.clones.c6_rules_text import Arm
ARM=Arm('anon'); B=S.B; ALL=list(S.ALL); f=lambda x:round(float(x)/1e6,2)
def exposed(t,rows,micro_only=False):
    """Calculator in the micro regime on the prompt's accounts, rules of t against rules of t-1. Firms without revenue in the prompt: not computable (nan)."""
    out=[]
    for r in rows:
        v=r['values']
        if 'revenue' not in v or not r['activity']: out.append(np.nan); continue
        rev=v['revenue']; pr=v.get('profit',0); d=dict(revenue=rev,margin=pr/rev if rev else 0,employees=v.get('employees',0)); res=[]
        for y in (t,t-1):
            z=llm.tax_tool_p(y,ARM,r['activity'],d,regime='micro'); res.append((z['tax_paid_by_firm'] if micro_only else z['total_tax'],z.get('micro_rate'),'ceiling' in z.get('warning',''),'employee' in z.get('warning','')))   # which conditions fail, not the wording (the text names the ceiling amount)
        out.append(float(res[0]!=res[1]))
    return np.array(out)
def load(t):
    v=np.load(S.O/f'valuation/{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T
    m=pd.read_csv(S.F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[ids]
    path=S.O/f'revised-{t}-full-pair/inputs.jsonl' if t in (2024,2025) else S.HERE/f'inputs_{t}.jsonl'
    rows={r['fid']:r for r in map(json.loads,path.open())}; rows=[rows[int(i)] for i in v['anon']]
    a=v['available'].astype(bool); prior=np.where(m.prev.eq(1),0,np.where(m.prev.eq(0),1,2)); ex=exposed(t,rows); exm=exposed(t,rows,True)
    return dict(ids=ids,groups=groups,pop=pop,y=v['y'],w=v['weight'],g=np.where(a,v['combined'],0.),a=a,prior=prior,ex=ex,exm=exm)
D={t:load(t) for t in ALL}
rows=[]
for t in ALL:
    d=D[t]; wg=d['w']*d['g']; known=~np.isnan(d['ex'])
    E_firms=np.average(d['ex'][known],weights=d['w'][known]); E_stake=np.average(d['ex'][known],weights=np.abs(wg[known]))   # stake taken in absolute value (it has a sign)
    Em_firms=np.average(d['exm'][known],weights=d['w'][known]); Em_stake=np.average(d['exm'][known],weights=np.abs(wg[known]))
    r=dict(year=t,share_firms_calculable=round(float(np.average(known,weights=d['w'])),3),E_firms=round(float(E_firms),4),E_stake=round(float(E_stake),4),Em_firms=round(float(Em_firms),4),Em_stake=round(float(Em_stake),4),micro_rule_uses='AI' if Em_firms>0.005 else 'law')
    r['exposure_rule_uses']='AI' if E_firms>0.005 else 'law'
    rows.append(r)
df=pd.DataFrame(rows); pd.set_option('display.width',260); print(df.to_string(index=False))
df.to_csv(S.HERE/'indicator_annual.csv',index=False)
