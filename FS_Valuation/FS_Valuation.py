"""Shows the valuation of registration on invented firms: for each year 2018 to 2026 and each of six invented
firms, the microenterprise tax the firm owes as a microenterprise and the difference in microenterprise tax plus profit tax
between the two regimes, in lei, on invented accounts of the year before. valuation_examples.csv holds the table. No firm
of the register is used."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
import valuation as V

firms = pd.DataFrame(dict(invented_case=["small shop, one employee", "small shop, no employee", "software firm, one employee", "trader above EUR 60,000", "firm above the ceiling of 2026", "firm with a loss"],
                          base_lei=[200000., 200000., 250000., 900000., 1500000., 400000.], gross_profit_lei=[30000., 30000., 120000., 60000., 150000., np.nan],
                          gross_loss_lei=[np.nan, np.nan, np.nan, np.nan, np.nan, 20000.], employees=[1., 0., 1., 2., 3., 1.], activity=["4711", "4711", "6201", "4690", "4690", "4711"]))
rows = []
for t in range(2018, 2027):
    micro, combined, valued = V.valuation(t, firms.base_lei, firms.gross_profit_lei, firms.gross_loss_lei, firms.employees, firms.activity)
    rows.append(firms[["invented_case"]].assign(year=t, tax_base=V.tax_base(t), micro_tax_lei=micro.round(2), micro_less_profit_regime_lei=combined.round(2)))
d = pd.concat(rows)[["year", "invented_case", "tax_base", "micro_tax_lei", "micro_less_profit_regime_lei"]]; d.to_csv("valuation_examples.csv", index=False)
print(d.pivot(index="invented_case", columns="year", values="micro_less_profit_regime_lei").to_string())
