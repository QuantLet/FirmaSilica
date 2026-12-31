"""Firm-level and group-level use of the AI owner response: absolute errors in million lei and the gain from the firm's own response."""
import pandas as pd

d = pd.read_csv("owner_groups.csv"); d["abs_error"] = (d.abs_error / 1e6).round(2)
t = d.pivot_table(index=["year", "target"], columns="method", values="abs_error").reset_index()
t["gain_from_own_response"] = (t["cell"] - t["firm"]).round(2)
t.to_csv("owner_groups_mn_lei.csv", index=False); print(t.to_string(index=False))
