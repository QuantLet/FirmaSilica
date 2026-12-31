"""Prints the aggregate tables behind this part of the paper, in million lei, and saves them rounded to one decimal.
Rows for a period hold totals over its years; the second print and the file _means_per_year.csv divide them by the number of years, as in the paper."""
import glob
import re
import pandas as pd


def years(label):
    """Number of panel years in a period label such as 2018-2026, 2018,2023-2026 or without 2024-2025."""
    text = re.sub(r"[(].*?[)]", "", str(label)); s = set()
    for a, b in re.findall(r"(20[0-9][0-9])(?:-(20[0-9][0-9]))?", text):
        s |= set(range(int(a), int(b or a) + 1))
    return 9 - len(s) if "without" in text else 9 if "all" in text else len(s)


OTHER = ("brier", "exits", "B", "valued", "share", "n_", "firms", "replicates", "seed", "year")

RENAME = {'tm2m': 'accounts_t2_missing_rate', 'tm2': 'accounts_t2'}
for f in sorted(glob.glob("*.csv")):
    if f.endswith("_table.csv"):
        continue
    d = pd.read_csv(f)
    for a, b in RENAME.items():
        d.columns = [c.replace(a, b) for c in d.columns]
    d.round(1).to_csv(f.replace(".csv", "_table.csv"), index=False)
    print("==", f); print(d.round(1).to_string(index=False))
    key = next((k for k in ("year", "period", "years") if k in d.columns), None)
    if key:
        m = d[[years(x) > 1 for x in d[key]]].copy(); num = [c for c in m.columns if pd.api.types.is_numeric_dtype(m[c]) and not c.startswith(OTHER)]
        if len(m) and num:
            m[num] = m[num].div([years(x) for x in m[key]], axis=0); m = m[[c for c in m.columns if c in num or not pd.api.types.is_numeric_dtype(m[c])]].round(1)
            m.to_csv(f.replace(".csv", "_means_per_year.csv"), index=False); print("-- means per year"); print(m.to_string(index=False))
