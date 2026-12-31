"""Offsetting of signed errors between groups of firms: annual tables and totals over the years."""
import pandas as pd

rows = []
for f, keys in (("offsetting_groups_accounts_t2.csv", ["forecast"]), ("offsetting_law_versions.csv", ["groups", "forecast"])):
    d = pd.read_csv(f); print("==", f); print(d.round(3).to_string(index=False))
    for label, sel in (("2018-2026", d.year > 0), ("without 2023", d.year != 2023)):
        t = d[sel].groupby(keys)[["net_abs", "sum_abs_groups"]].sum().reset_index()
        t["share_offset"] = (1 - t.net_abs / t.sum_abs_groups).round(3); t.insert(0, "years", label); t.insert(0, "file", f); rows.append(t)
t = pd.concat(rows); t[["net_abs", "sum_abs_groups"]] = t[["net_abs", "sum_abs_groups"]].round(1)
t.to_csv("offsetting_totals.csv", index=False); print(t.to_string(index=False))
print("== decomposition of the gain over the matched historical forecast, Claude Haiku 5.5 and GPT-6 Sol"); print(pd.read_csv("offsetting_sol_periods.csv").to_string(index=False))
