"""Count unknown prior regimes on the previous balance-sheet frame, without joining the target register."""
import csv,sys
from pathlib import Path
import pandas as pd
root=Path.home()/'Documents/2026 Digital Clone/date_firmsim_v2'
tasks=root/'clones/tasks'
out=csv.writer(sys.stdout);out.writerow(['year','account_firms','prior_unknown','prior_unknown_share'])
for t in range(2018,2027):
    y=t-1
    ids=pd.read_parquet(root/'panel/firm_panel.parquet',columns=['cui'],filters=[('year','==',y)]).cui.dropna().unique()
    if y==2017:
        prior=pd.read_csv(tasks/'regime_dates_2017.csv',usecols=['cui','R4_dates']).rename(columns={'R4_dates':'state'})
    elif y==2021:
        prior=pd.read_csv(tasks/'regime_imputed_2021.csv',usecols=['cui','source','R4_imp']).query("source=='snapshot_2021'").rename(columns={'R4_imp':'state'})
    else:
        prior=pd.read_parquet(tasks/f'Y_{y}.parquet',columns=['cui','R4_micro']).rename(columns={'R4_micro':'state'})
    known=prior.loc[prior.state.isin([0,1]),'cui'].unique()
    missing=(~pd.Index(ids).isin(known)).sum()
    out.writerow([t,len(ids),missing,missing/len(ids)])
