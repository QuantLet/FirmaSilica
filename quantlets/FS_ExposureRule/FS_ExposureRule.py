"""Exposure to a change of rules and the rule it defines."""
import pandas as pd

a = pd.read_csv("ai_use_indicator_annual_20261212.csv")
t = pd.DataFrame({"year": a.year, "exposed firms, micro tax (%)": (100 * a.Em_firms).round(1), "exposed firms, with dividend tax (%)": (100 * a.E_firms).round(1),
                  "forecast used": a.micro_rule_uses.map({"AI": "AI owner", "law": "matched historical forecast"})})
t.to_csv("exposure_table.csv", index=False); print(t.to_string(index=False))
print("== exposure among firms admitted to the regime"); print(pd.read_csv("exposure_admitted.csv").to_string(index=False))
print("== the rule with Claude Haiku 5.5 and with GPT-6 Sol against the matched historical forecast, sums over the nine years, paired 95% confidence intervals")
print(pd.read_csv("exposure_rule_sol.csv").iloc[:, :11].to_string(index=False))
