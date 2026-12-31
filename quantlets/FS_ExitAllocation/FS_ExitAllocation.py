"""Prints the aggregate tables behind this part of the paper in million lei and saves them as CSV, with the means per year."""
import glob
import pandas as pd

MONEY = ("gain", "lower", "upper", "abs_error", "p025", "p975", "forecast", "observed", "selected", "law", "regression", "gain_law", "gain_regression", "past_gain")
for f in sorted(glob.glob("*.csv")):
    if f.endswith("_mn_lei.csv"):
        continue
    raw = pd.read_csv(f)
    money = [c for c in raw.columns if c.endswith("_lei") or c in MONEY]
    for c in money:
        raw[c] = pd.to_numeric(raw[c], errors="coerce") / 1e6
    raw = raw.rename(columns={c: c.replace("_lei", "_mn_lei") for c in raw.columns}); money = [c.replace("_lei", "_mn_lei") for c in money]
    d = raw.copy(); d[money] = d[money].round(2)
    d.to_csv(f.replace(".csv", "_mn_lei.csv"), index=False)
    print("==", f); print(d.to_string(index=False))
    num = [c for c in money if c not in ("lower", "upper", "p025", "p975", "forecast", "observed", "past_gain")]
    if "year" in raw.columns and pd.api.types.is_numeric_dtype(raw.year) and num:   # means per year, from the unrounded values
        keys = [c for c in raw.columns if raw[c].dtype == object]
        parts = [raw.groupby(keys)[num].mean().reset_index()] if keys else [raw[num].mean().to_frame().T]
        if len(keys) > 1:
            t = (raw.groupby(keys[0])[num].sum().div(raw.groupby(keys[0]).year.nunique(), axis=0)).reset_index()
            for k in keys[1:]: t[k] = "all"
            parts.append(t)
        t = pd.concat(parts); t[num] = t[num].round(2)
        t.to_csv(f.replace(".csv", "_means_mn_lei.csv"), index=False)
        print("-- means per year"); print(t.to_string(index=False))
