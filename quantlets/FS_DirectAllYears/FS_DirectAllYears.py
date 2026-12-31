"""AI owner (Claude Haiku 5.5) in the nine panel years: absolute error in combined tax and exits from the microenterprise regime, from the aggregate file."""
import pandas as pd

d = pd.read_csv("haiku_allyears_20261212.csv")
ny = d.year.astype(str).map({"2018-2026": 9, "2023-2026": 4, "without 2024-2025": 7}).fillna(1)
t = pd.DataFrame({"year": d.year, "AI owner (Claude Haiku 5.5)": (d.err_haiku.astype(float) / ny).round(2)})   # rows for a period: means per year, as in the paper
t.to_csv("direct_allyears_table.csv", index=False); print(t.round(1).to_string(index=False))
x = d[["year", "exits_register", "exits_haiku"]].dropna().copy()   # weighted exits from the microenterprise regime
x["abs_error_ai_owner"] = (x.exits_haiku - x.exits_register).abs()
x.to_csv("exits_table.csv", index=False); print(x.round(0).to_string(index=False))
