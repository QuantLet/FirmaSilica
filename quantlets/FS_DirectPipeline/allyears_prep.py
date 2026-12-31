"""Direct owner prompts, enacted law, panel years 2018-2023 and 2026, on the template of 2024-2025. No model call."""
import os, sys, json, hashlib, re
from pathlib import Path
import numpy as np, pandas as pd
os.umask(0o077)
HERE=Path(__file__).resolve().parent; O=HERE.parent; F=O.parent
P=Path.home()/'Documents/2026 Digital Clone'; D=P/'date_firmsim_v2'
os.environ['FIRMSIM_DATA']=str(D)
sys.path[:0]=[str(O/'prompt-candidates'),str(P)]
import owner_prompt_all_firms as reviewed
from firmsim.clones import c6_llm, c6p_llm as llm, c6p_context
from firmsim.clones.c6_rules_text import Arm
ARM=Arm('anon'); YEARS=(2018,2019,2020,2021,2022,2023,2026)
SNAP={2018:'August',2019:'July',2020:'May',2021:'June',2022:'June',2023:'June',2024:'June',2025:'June',2026:'June'}
FDATE={t:f'1 January {t}' for t in YEARS}; FDATE[2018]='1 April 2018'
PUBLISHED={2023:'7 July 2022',2026:'30 June 2025'}          # dates recorded by Codex for these two vintages
REGDATE={2023:'28 July 2022',2026:'25 July 2025'}
VINT={2023:('situatii_financiare_2021',['d0a42232','15e36a41','d9411926']),2026:('situatii_financiare_2024',['f89140dc','a800aa00','25098618'])}
def capital(t): return ARM.money(45000/c6_llm.FX[t-1])
MAND='the regime was generally mandatory below the ceiling, with an opt-out for firms meeting both the staffing and paid-up capital conditions; the micro tax was 1% with employees and 3% without.'
PRIOR={2019:'During that transition the revenue ceiling rose from 1,350,000 to 2,700,000 kora and the regime was mandatory below it. From the second quarter firms meeting both the staffing and paid-up capital conditions could opt for profit tax. The micro tax was 1% with employees and 3% without.',
       2020:'During that transition '+MAND, 2021:'During that transition '+MAND,
       2022:'The June 2021 fiscal snapshot is partial. This rate concerns only firms observed in both source snapshots. During that transition '+MAND,
       2023:'The June 2021 fiscal snapshot is partial. This rate concerns only firms observed in both source snapshots. During that transition '+MAND,   # text of Codex
       2026:'During that transition the revenue ceiling fell from 1,350,000 to 675,000 kora including linked enterprises. The consulting-revenue restriction was removed. The micro rate was 1% or 3% depending on revenue and activity.'}  # text of Codex
COMMON=' The ceiling includes linked enterprises. At least one employee or a qualifying paid management contract is required. Conditions include timely accounts and a single designated microenterprise per owner with a stake above 25%. The standard profit tax is 16% of taxable profit. A qualified incumbent may remain micro or opt for profit tax for the year by declaration. A mandatory exit follows loss of eligibility.'
def law(t):
    if t==2018:   # text of Codex (reviewed-direct-2018/build18.py)
        return ('From 1 January 2018 the microenterprise tax ordinarily applies below 2,700,000 kora of revenue, subject to statutory conditions. '
                'The tax is 1% of revenue with at least one employee, 3% without employees. The profit tax is 16% of taxable profit. '
                f'From the second quarter a microenterprise with subscribed capital of at least {capital(t)} and at least two employees may opt once to pay profit tax starting in the quarter when both conditions are met. Staying under the default regime requires no such election.')
    if t<=2022:   # same rules as 2018, option in force for the whole year
        return (f'From 1 January {t} the microenterprise tax ordinarily applies below 2,700,000 kora of revenue, subject to statutory conditions. '
                'The tax is 1% of revenue with at least one employee, 3% without employees. The profit tax is 16% of taxable profit. '
                f'A microenterprise with subscribed capital of at least {capital(t)} and at least two employees may opt once to pay profit tax starting in the quarter when both conditions are met. Staying under the default regime requires no such election.')
    if t==2023:   # text of Codex (reviewed-retrospective-2023/forward.py)
        return ('From 1 January 2023 the microenterprise tax is optional for qualifying companies and is 1% of qualifying revenue. '
                'The year-end 2022 revenue test for access uses a ceiling of 2,700,000 kora; the lower ceiling of 1,350,000 kora applies to revenue earned during 2023. '
                'Ordinary eligibility requires an employee or qualifying paid management contract, compliance with the consulting and management revenue test subject to the statutory tax-advisory exception, '
                'and the restriction of at most three designated micro firms per owner holding more than 25%. Specific excluded sectors do not qualify. '
                'Qualifying designated hotel, lodging, restaurant, bar and catering activities have a special option for the micro regime or profit tax, independent of the ordinary eligibility conditions. '
                'The profit tax is 16% of taxable profit. A qualified incumbent may remain micro or opt for profit tax by declaration. A mandatory exit follows loss of eligibility.')
    if t==2026:   # text of Codex (reviewed-forward-2025-26/forward.py)
        return 'From 1 January 2026 the revenue ceiling is 270,000 kora. For the entry test use the income items included in the statutory micro tax base, at the end of 2025. All qualifying microenterprises pay a single rate of 1% of taxable revenue.'+COMMON
def register(y):
    a=pd.read_parquet(D/'anaf/fiscal_vector.parquet',columns=['cui','micro_tax','profit_tax'],filters=[('snapshot_year','=',y)]).set_index('cui')
    assert a.index.is_unique; return a
def rates(t):
    """Stay rate of microenterprises and entry rate of profit-tax firms in the last recorded transition, as text; None where not recorded."""
    if t==2018: return None,None,{}
    if t==2019:   # no 2017 snapshot: design-weighted shares from the 2018 panel (regime of 2017 from registration dates)
        m=pd.read_csv(F/'p128c_1209/score_inputs/2018.csv'); out=[]; info={}
        for pv,what in ((1.0,'as microenterprises'),(0.0,'for profit tax')):
            s=m[m.prev==pv]; r=100*np.average(s.y,weights=s.weight); info[what]=(len(s),round(r,2))
            out.append(f'Historical comparison (tax records for 2017 and the August 2018 tax register). In a probability sample of the register, among {len(s):,} firms recorded {what} in 2017, an estimated {r:.2f}% of such firms were registered as microenterprises in August 2018 (weighted to the register). '+PRIOR[t]+' Consider how those rules and firms compare with this scenario.')
        return out[0],out[1],info
    old,new=register(t-2),register(t-1); one=new.index[new.micro_tax ^ new.profit_tax]; out=[];info={}
    avail=f', available by {REGDATE[t]}' if t in REGDATE else ''
    for mask,what in ((old.micro_tax & ~old.profit_tax,'as microenterprises'),(old.profit_tax & ~old.micro_tax,'for profit tax')):
        pairs=old.index[mask].intersection(one); r=100*new.loc[pairs,'micro_tax'].mean(); info[what]=(len(pairs),round(r,2))
        out.append(f'Historical comparison ('+('June tax registers' if SNAP[t-2]==SNAP[t-1]=='June' else f'{SNAP[t-2]} {t-2} and {SNAP[t-1]} {t-1} tax registers')+f'{avail}). Among {len(pairs):,} firms registered solely {what} in {SNAP[t-2]} {t-2} and observed in exactly one of the two regimes in {SNAP[t-1]} {t-1}, {r:.2f}% were registered as microenterprises in {SNAP[t-1]} {t-1} (unweighted). '+PRIOR[t]+' Consider how those rules and firms compare with this scenario.')
    return out[0],out[1],info
def prepare(t):
    v=np.load(O/f'valuation/{t}.npz'); m=pd.read_csv(F/f'p128c_1209/score_inputs/{t}.csv').set_index('id').loc[v['id']]
    keys=pd.read_parquet(F/f'efn/keys/{t}.parquet',columns=['id','cui']).set_index('id').loc[v['id'],'cui']; assert keys.is_unique and len(keys)==12800
    link=pd.read_parquet(O/f'bundles/match_{t}.parquet').set_index('id').loc[v['id']]; assert np.array_equal(link.fid,v['anon'])
    b=pd.read_parquet(D/'panel/firm_panel.parquet',filters=[('year','=',t-2),('filer_type','in',['UU','IR','BL_BS_SL'])],columns=['cui','caen','total_revenue','gross_profit','gross_loss','employees','subscribed_capital','eur_ron'])
    b=b.drop_duplicates('cui',keep=False).set_index('cui').reindex(keys.values)
    if t in VINT:   # public files of the vintage recorded by Codex, read as in its forward.py
        package,prefixes=VINT[t]; src=[]
        for prefix in prefixes:
            paths=list((D/'mf'/package).glob(prefix+'*.txt')); assert len(paths)==1
            for chunk in pd.read_csv(paths[0],usecols=['CUI','CAEN','I14','I16','I17','I20'],chunksize=100000,encoding='latin-1',dtype=str):
                chunk['CUI']=pd.to_numeric(chunk.CUI,errors='coerce'); src.append(chunk.loc[chunk.CUI.isin(keys.values)])
        acc=pd.concat(src).drop_duplicates('CUI',keep=False).set_index('CUI').reindex(keys.values).apply(pd.to_numeric,errors='coerce')
        fx=pd.read_parquet(D/'panel/firm_panel.parquet',columns=['eur_ron'],filters=[('year','=',t-2)]).eur_ron.dropna().unique(); assert len(fx)==1
        b=pd.DataFrame(dict(caen=acc.CAEN,total_revenue=acc.I14,gross_profit=acc.I16,gross_loss=acc.I17,employees=acc.I20,subscribed_capital=np.nan,eur_ron=np.where(acc.notna().any(axis=1),fx[0],np.nan)),index=acc.index)
    head='1. THE ECONOMY (latest figures published by the end of each year)'
    macro=c6p_context.economy_text(t,ARM,head).strip()
    macro=re.sub(r'Year (\d+)',lambda z:str(2008+int(z[1])),macro)
    assert str(t-1) in macro and 'Year' not in macro
    stay,entry,info=rates(t); rules=law(t); rows=[]; kinds={}
    earlier=np.full(len(keys),np.nan)
    if t==2022:   # the June 2021 register is partial: for firms it does not list, the last complete register (May 2020) is shown
        e=register(2020).reindex(keys.values)
        earlier=np.where(e.micro_tax.eq(True)&~e.profit_tax.eq(True),1.,np.where(e.profit_tax.eq(True)&~e.micro_tax.eq(True),0.,np.nan))
    for fid,pv,ev,row in zip(v['anon'],m.prev.to_numpy(),earlier,b.itertuples()):
        when='Tax records for 2017' if t==2018 else f'The {SNAP[t-1]} {t-1} tax register'
        if pv==1: start=when+' listed the company as a microenterprise.'; ref=stay
        elif pv==0: start=when+' listed the company under the standard profit tax.'; ref=entry
        elif ev==1: start='The June 2021 tax register is a partial list and does not include the company. The May 2020 tax register listed the company as a microenterprise.'; ref=stay
        elif ev==0: start='The June 2021 tax register is a partial list and does not include the company. The May 2020 tax register listed the company under the standard profit tax.'; ref=entry
        else: start='Its prior registration is uncertain.'; ref=None
        fields=[]; vals={}
        code=str(int(row.caen)) if pd.notna(row.caen) else ''
        if code: fields.append(f'Activity code: {code}.')
        if pd.notna(row.employees): vals['employees']=int(row.employees); fields.append(f"Average employees: {vals['employees']}.")
        ok=pd.notna(row.eur_ron) and row.eur_ron>0
        items=[('revenue','Revenue',row.total_revenue),('profit','Accounting profit before tax',row.gross_profit-row.gross_loss)]
        if t<=2022: items.append(('capital','Subscribed capital',row.subscribed_capital))
        for key,label,x in items:
            if pd.notna(x) and ok:
                vals[key]=float(f'{x/row.eur_ron*2.7:.3g}'); fields.append(f'{label}: {vals[key]:,.0f} kora.')
        pub=f', published {PUBLISHED[t]}' if t in PUBLISHED else ''
        facts='YOUR FIRM\n'+start+'\n'+(f'Accounts for {t-2}{pub}.\n'+'\n'.join(fields) if fields else 'No dated company accounts are available.')
        q=reviewed.QUESTION.format(target=f'the {SNAP[t]} {t} registry snapshot')+'\n'+reviewed.INSTRUCTION+'\n'+reviewed.OUTPUT
        body='\n\n'.join([f'Forecast date: {FDATE[t]}.',macro,'Tax rules for this scenario\n'+rules,facts]+([ref] if ref else [])+[q])
        assert not re.search(r'\d{6,}',body[body.index('YOUR FIRM'):].split('\n\n')[0])
        k=(pv if pv==pv else 'unknown',bool(ref),bool(fields)); kinds[k]=kinds.get(k,0)+1
        rows.append(dict(fid=int(fid),on=body,values={k:x for k,x in vals.items() if k!='capital'},activity=code,year=t))
    buf=''.join(json.dumps(r)+'\n' for r in rows).encode(); p=HERE/f'inputs_{t}.jsonl'
    if p.exists(): assert p.read_bytes()==buf,'inputs changed'
    else: p.write_bytes(buf)
    for rev,emp in [(20000,2),(90000,1),(600000,1)]:
        for regime in ('micro','profit'): llm.tax_tool_p(t,ARM,'4711',dict(revenue=rev*2.7,margin=.1,employees=emp),regime=regime)
    print(t,len(rows),'sha',hashlib.sha256(buf).hexdigest()[:12],'rates',info,'kinds (prior, rate shown, accounts):',kinds,flush=True)
    return rows
if __name__=='__main__':
    for t in YEARS:
        rows=prepare(t)
        if '--show' in sys.argv:
            s=next(r['on'] for r in rows if 'Historical comparison' in r['on'] or t==2018)
            s=re.sub(r'(Activity code|Average employees|Revenue|Accounting profit before tax|Subscribed capital): [^\n]*',r'\1: <X>',s)
            print('\n'.join(l for l in s.split('\n') if not re.match(r'^[A-Z].*\s{2,}[-+0-9]',l) ),'\n')
