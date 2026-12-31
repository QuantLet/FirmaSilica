"""Where each model parts from Haiku, by group of firms (15 Dec 2026). Diagnostic, aggregates only; cells under 5 firms not printed.
Groups from the prior regime (register) and from the values shown in the prompt (accounts of t-2): employees reported >=1, zero or
not reported; revenue at or above the ceiling of the access test. For each forecast: weighted mean probability of micro status,
registered share, and the signed contribution to the error in combined tax (mn lei). Models with answers for a subsample are
compared with Haiku on the same firms, with the group weight rescaled to the full group."""
import json, sys
import numpy as np, pandas as pd
import score as S
import score_think_final_1215 as T
from firmsim import legal as TE
from firmsim.clones.c6_rules_text import Arm
ARM=Arm('anon'); O=S.O
T.MODELS['gptoss']=T.read(T.D/'gptoss.jsonl')
for name in sys.argv[1:]: T.MODELS[name]=T.read(T.HERE/f'openai_{name}_1215'/'answers.jsonl')
def prompt_values(t,anon):
    p=O/f'revised-{t}-full-pair/inputs.jsonl' if t in (2024,2025) else O/f'direct-allyears-1212/inputs_{t}.jsonl'
    d={}
    for r in map(json.loads,p.open()):
        v=r['values']; rev,emp=v.get('revenue'),v.get('employees')
        d[int(r['fid'])]=(np.nan if rev is None else ARM.to_eur(float(rev)), np.nan if emp is None else float(emp))
    a=np.array([d[int(x)] for x in anon]); return a[:,0],a[:,1]
rows=[]
for t in (2023,2024,2025,2026):
    b=T.base[t]; m=pd.read_csv(S.F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[b['ids']]
    pm=m.prev.eq(1).to_numpy(); unk=m.prev.isna().to_numpy(); rev,emp=prompt_values(t,b['anon'])
    over=rev>=(1_000_000 if t==2023 else TE.CEILING[t])
    G={'micro, employees >=1, below ceiling':pm&(emp>=1)&~over,'micro, employees reported zero':pm&(emp<1),'micro, employees not reported':pm&np.isnan(emp),
       'micro, employees >=1, at or above ceiling':pm&(emp>=1)&over,'profit tax':~pm&~unk,'prior regime unknown':unk}
    assert sum(g.sum() for g in G.values())==len(pm)
    FC={'matched':b['L'],'haiku':b['h']}
    for k in T.MODELS: FC[k]=pd.Series(T.MODELS[k][t],dtype=float).reindex(b['anon']).to_numpy()
    for gname,g in G.items():
        r=dict(year=t,group=gname,firms=int(g.sum()),weighted_firms=round(b['w'][g].sum()),registered_share=round(np.average(b['y'][g],weights=b['w'][g]),3) if g.sum()>=5 else None)
        for k,q in FC.items():
            ok=g&np.isfinite(q); n=int(ok.sum()); r['n_'+k]=n
            if n<5: r['p_'+k]=r['err_'+k]=None; continue
            scale=b['w'][g].sum()/b['w'][ok].sum()
            r['p_'+k]=round(np.average(q[ok],weights=b['w'][ok]),3); r['err_'+k]=round(((q[ok]-b['y'][ok])*b['g'][ok]*b['w'][ok]).sum()*scale/1e6,1)
            if n<int(g.sum()):      # subsample: Haiku and register on the same firms
                r['p_haiku_same_'+k]=round(np.average(b['h'][ok],weights=b['w'][ok]),3); r['share_same_'+k]=round(np.average(b['y'][ok],weights=b['w'][ok]),3)
                r['err_haiku_same_'+k]=round(((b['h'][ok]-b['y'][ok])*b['g'][ok]*b['w'][ok]).sum()*scale/1e6,1)
        rows.append(r)
df=pd.DataFrame(rows); df.to_csv(T.HERE/'group_split_1215.csv',index=False); pd.set_option('display.width',320); pd.set_option('display.max_columns',60)
full=[k for k in FC if df['n_'+k].eq(df.firms).all()]
print('FULL PANEL: weighted mean probability'); print(df[['year','group','firms','registered_share']+['p_'+k for k in full]].to_string(index=False))
print('\nFULL PANEL: signed error in combined tax, mn lei'); print(df[['year','group']+['err_'+k for k in full]].to_string(index=False))
for k in FC:
    if k in full: continue
    print(f'\nSUBSAMPLE {k}: same firms'); print(df[['year','group','n_'+k,'share_same_'+k,'p_haiku_same_'+k,'p_'+k,'err_haiku_same_'+k,'err_'+k]].to_string(index=False))
