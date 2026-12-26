"""Prints the aggregate tables of this Quantlet and saves them rounded to three decimals. Amounts are in million lei.
In the files named in TOTALS the rows for a period hold totals over its years; for them the script also gives the means per year,
which are the figures of the paper."""
import glob
import json
import os
import re
from pathlib import Path
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
TOTALS = ['law_variants_20261214.csv', 'law_variants_periods_20261219.csv', 'sol_extra_20261219.csv']
DIVIDE = ("err", "gain", "lo", "hi", "signed", "micro", "profit", "G_", "reduction", "cancels", "haiku", "fixed", "annual", "mech_")


def years(label):
    """Number of panel years in a period label such as 2018-2026, 2018,2023-2026, without 2024-2025 or omit 2023."""
    text = str(label); s = set()
    for a, b in re.findall(r"(20[0-9][0-9])(?:-(20[0-9][0-9]))?", text):
        s |= set(range(int(a), int(b or a) + 1))
    return 9 - len(s) if re.search("without|omit", text) else len(s)


for f in sorted(glob.glob("*.csv")):
    if f.endswith(("_table.csv", "_means_per_year.csv", "_annual_mean.csv")):
        continue
    d = pd.read_csv(f)
    d.round(3).to_csv(f.replace(".csv", "_table.csv"), index=False)
    print("==", f); print(d.round(3).to_string(index=False))
    key = next((k for k in ("year", "period", "years") if k in d.columns), None)
    if f in TOTALS and key:
        m = d[[years(x) > 1 for x in d[key]]].copy(); num = [c for c in m.columns if c.startswith(DIVIDE) and pd.api.types.is_numeric_dtype(m[c])]
        if len(m) and num:
            m[num] = m[num].div([years(x) for x in m[key]], axis=0)
            m = m[[c for c in m.columns if c in num or not pd.api.types.is_numeric_dtype(m[c])]].round(3)
            m.to_csv(f.replace(".csv", "_means_per_year.csv"), index=False); print("-- means per year"); print(m.to_string(index=False))
    if key == "year" and pd.api.types.is_numeric_dtype(d.year) and d.year.is_unique and len(d) == 9:
        a = d.drop(columns="year").select_dtypes("number"); a = pd.concat([a, a[[c for c in a.columns if "signed" in c]].abs().add_suffix("_abs")], axis=1)   # absolute errors from the signed ones
        a = a.mean().to_frame().T.round(3); a.insert(0, "years", "mean of the nine years")
        a.to_csv(f.replace(".csv", "_annual_mean.csv"), index=False); print("-- mean of the nine years"); print(a.to_string(index=False))
for f in sorted(glob.glob("*.json")):
    print("==", f); print(json.dumps(json.load(open(f)), indent=1)[:6000])
