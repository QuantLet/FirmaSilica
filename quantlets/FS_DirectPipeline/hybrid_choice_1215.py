"""Rules where the rules decide, AI owner where the firm chooses (rule in docs/STATUS.md, 15 Dec 2026, written before this script ran).
A microenterprise of t-1 that the rules of year t exclude on the values shown in the prompt gets probability 0; every other firm keeps
the model's answer. Employees not reported: A keeps the answer, B excludes. Scoring of score_think_final_1215.py. Aggregates only.
usage: hybrid_choice_1215.py [luna] [sol]"""
import json, sys
import numpy as np, pandas as pd
import score as S
import score_think_final_1215 as T
from firmsim import legal as TE
from firmsim.clones.c6_rules_text import Arm
ARM=Arm('anon'); O=S.O
T.MODELS['gptoss']=T.read(T.D/'gptoss.jsonl')
for name in sys.argv[1:]: T.MODELS[name]=T.read(T.HERE/f'openai_{name}_1215'/'answers.jsonl')
T.MODELS['haiku']={t:dict(zip(T.base[t]['anon'].tolist(),T.base[t]['h'].tolist())) for t in T.ALL}
def excluded(t):
    b=T.base[t]; p=O/f'revised-{t}-full-pair/inputs.jsonl' if t in (2024,2025) else O/f'direct-allyears-1212/inputs_{t}.jsonl'; d={}
    for r in map(json.loads,p.open()):
        v=r['values']; rev,emp=v.get('revenue'),v.get('employees')
        d[int(r['fid'])]=(np.nan if rev is None else ARM.to_eur(float(rev)), np.nan if emp is None else float(emp))
    a=np.array([d[int(x)] for x in b['anon']]); rev,emp=a[:,0],a[:,1]
    pm=pd.read_csv(S.F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[b['ids']].prev.eq(1).to_numpy()
    if t>=2023: over=rev>=(1_000_000 if t==2023 else TE.CEILING[t]); A=pm&(over|(emp<1)); Bv=pm&(over|~(emp>=1))
    else: A=Bv=pm&(rev>=TE.ELIGIBILITY_TEST.get(t-1,TE.CEILING[t]))
    return dict(zip(b['anon'].tolist(),A.tolist())),dict(zip(b['anon'].tolist(),Bv.tolist())),int(A.sum()),int(Bv.sum())
EX={t:excluded(t) for t in T.ALL}
print('firms excluded by the rule (A, B):',{t:(EX[t][2],EX[t][3]) for t in T.ALL})
out=[]
for name in [k for k in ('haiku','qwen','gptoss','qwen_think','luna','sol') if k in T.MODELS]:
    for v,j in (('A',0),('B',1)):
        T.MODELS[f'{name}_{v}']={t:{fid:(0.0 if EX[t][j][fid] else q) for fid,q in T.MODELS[name][t].items()} for t in T.ALL}
    for key in (name,name+'_A',name+'_B'):
        df=T.run(key); df.insert(0,'forecast',key); df=df.rename(columns={c:c.replace(key,'model') for c in df.columns}); out.append(df)
res=pd.concat(out); res.to_csv(T.HERE/'hybrid_choice_1215.csv',index=False)
pd.set_option('display.width',300)
print('\n\nSUMMARY, mn lei'); print(res[res.year.isin(['2018-2026','2023-2026','without 2024-2025'])][['forecast','year','err_matched','err_haiku','err_model','gain_vs_matched','lo_matched','hi_matched']].to_string(index=False))
print('\nBY YEAR, error of each forecast'); print(res[~res.year.isin(['2018-2026','2023-2026','without 2024-2025'])].pivot(index='year',columns='forecast',values='err_model').to_string())
