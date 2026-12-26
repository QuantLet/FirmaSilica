"""Runs assemble.py from end to end on invented statements and an invented register, to show the layout of its two input
tables and of the firm-level tables it writes. The tables are drawn from a random number generator (15,000 invented
firms, 2,400 drawn a year) and are written to a temporary folder; no firm of the register is used and the figures say
nothing about the firms of the paper. With the public files in a folder ROOT, run instead
    python public_sources.py build ROOT TABLES
    python assemble.py TABLES
which write the tables that reproduce.py of FS_Reproduce reads."""
import sys
sys.dont_write_bytecode = True
import os, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
import assemble as A

rng = np.random.default_rng(2026); N = 15000; firm = np.arange(1, N + 1) * 7 + 1000
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp); out = tmp / "tables"; size = rng.normal(12.6, 1.5, N); first = rng.integers(2010, 2022, N); micro = rng.random(N) < 0.8
    activity = rng.choice(["4711", "6201", "4120", "5610", "0111", "6920"], N); rows = []; reg = []
    for y in range(2014, 2026):                                      # invented accounts of year y
        on = (first <= y) & (rng.random(N) > 0.06); n = int(on.sum()); rev = np.round(np.exp(size[on] + rng.normal(0, 0.35, n))); gross = np.round(rev * rng.normal(0.1, 0.12, n))
        tax = np.round(np.where(micro[on], 0.01 * rev, 0.16 * np.clip(gross, 0, None)))
        rows.append(pd.DataFrame(dict(firm=firm[on], year=y, filer_type="UU", activity=activity[on], activity_rev2=activity[on], turnover=np.round(rev * 0.97), total_revenue=rev,
                                      gross_profit=np.clip(gross, 0, None), gross_loss=np.clip(-gross, 0, None), net_profit=np.clip(gross - tax, 0, None), net_loss=np.clip(tax - gross, 0, None),
                                      employees=rng.poisson(1.3, n).astype(float), eur_ron=A.V.FX[y])))
        if y >= 2017:                                                # invented register of year y + 1
            micro = np.where(rng.random(N) < np.where(micro, 0.92 if y < 2022 else 0.75, 0.05), True, False); listed = on & (rng.random(N) < (0.55 if y + 1 == 2021 else 0.97))
            date = pd.to_datetime("2012-01-01") + pd.to_timedelta(rng.integers(0, 2300, N), unit="D")
            reg.append(pd.DataFrame(dict(firm=firm[listed], year=y + 1, micro_tax=micro[listed], profit_tax=~micro[listed],
                                         micro_tax_date=np.where(micro[listed] & (y + 1 <= 2021), date[listed], np.datetime64("NaT")), profit_tax_date=np.where(~micro[listed] & (y + 1 <= 2021), date[listed], np.datetime64("NaT")))))
    s = pd.concat(rows, ignore_index=True); s.to_parquet(tmp / "statements.parquet", index=False); pd.concat(reg, ignore_index=True).to_parquet(tmp / "register.parquet", index=False)
    for y in (2021, 2023, 2024):                                     # statements as first published: nine firms in ten
        d = s[s.year == y]; d[rng.random(len(d)) < 0.9][["firm", "activity", "total_revenue", "gross_profit", "gross_loss", "employees"]].to_parquet(tmp / f"first_release_{y}.parquet", index=False)
    A.run(tmp, out, size=2400, first=600, certain=10, minimum=3); rows = []
    for t in range(2018, 2027):
        f = pd.read_parquet(out / f"frame_{t}.parquet"); p = pd.read_parquet(out / f"panel_{t}.parquet")
        rows.append(dict(year=t, invented_firms_in_frame=len(f), registered_share_frame=round(f.registered.mean(), 4), drawn=len(p), strata=p.stratum.nunique(), sum_of_weights=round(p.weight.sum(), 1),
                         registered_share_weighted=round(np.average(p.registered, weights=p.weight), 4), accounts_shown=int(p.revenue_kora.notna().sum())))
pd.DataFrame(rows).to_csv("example_frame_and_sample.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
