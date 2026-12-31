"""Forecast of the AI owner without calendar years in the prompt, 2024 to 2026."""
import pandas as pd

d = pd.concat([pd.read_csv("haiku_masked_years_20261212.csv"), pd.read_csv("haiku_masked_2026_20261214.csv")])
keep = d[d.item.str.startswith(("abs_error", "gain"))].copy()
keep["item"] = keep.item.str.replace("haiku_original", "owner_dated_prompt").str.replace("haiku_masked", "owner_masked_years").str.replace("gain_of_masked", "reduction_of_masked_owner")
keep = keep[["year", "item", "mn_lei", "low95", "high95"]]
keep.to_csv("masked_years_table.csv", index=False)
print(keep.to_string(index=False))
