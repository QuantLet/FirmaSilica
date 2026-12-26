"""Microenterprise tax of the panel under the registered regime next to the cash receipts of the tax and to the programme
of the annual budget law, million lei. Ratio divides the panel total by collections; the difference is the programme less
collections, as a percentage of collections."""
import os
from pathlib import Path
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
d = pd.read_csv("level_check_collections_20261212.csv")
d["ratio_panel_to_collections"] = (d.panel_register / d.collected).round(2)
d["programme_less_collections_pct"] = (100 * (d.programme / d.collected - 1)).round(1)
d.round(3).to_csv("collections_table.csv", index=False)
print(d.round(3).to_string(index=False))
