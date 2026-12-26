"""Shows the forecasts that use no language model on invented cases; needs scikit-learn besides pandas.
mechanical_examples.csv: the mechanical rule for a firm registered as a microenterprise the year before, by year, revenue of
t-2 and employees (1 the firm stays a microenterprise, 0 it moves to profit tax). fiscal_variables_examples.csv: the two tax
bills and the revenue relative to the ceiling that enter the statistical forecasts, for an invented firm with revenue of
486,000 kora, profit of 54,000 kora and one employee. The last lines fit logistic regression and gradient boosting on an
invented panel drawn from a random number generator, to show the input they expect; that panel holds no firm of the register."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
import benchmark_forecasts as BF

rows = []
for year in range(2018, 2027):
    for revenue in (50000, 150000, 300000, 600000, 1200000):
        for label, emp in (("none", 0.), ("one", 1.), ("not reported", np.nan)):
            rows.append(dict(year=year, revenue_eur=revenue, employees=label, stays_micro=int(BF.mechanical(year, [1.], [revenue], [emp])[0]),
                             stays_micro_keeping_unreported=int(BF.mechanical(year, [1.], [revenue], [emp], keep_unknown_employees=True)[0])))
m = pd.DataFrame(rows); m.to_csv("mechanical_examples.csv", index=False)
f = pd.DataFrame([dict(year=t, **dict(zip(("micro_bill_kora", "profit_bill_kora", "revenue_to_ceiling"), BF.fiscal_variables(t, "4711", 486000., 54000., 1)))) for t in range(2018, 2027)]).round(4)
f.to_csv("fiscal_variables_examples.csv", index=False)
print(m.pivot_table(index=["year", "employees"], columns="revenue_eur", values="stays_micro").to_string()); print(f.to_string(index=False))

rng = np.random.default_rng(3); past = []   # invented panel: 300 firms a year, history of four years, five variables
for _ in range(3):
    history = rng.normal(0, 1, (300, 4, 5)).astype(np.float32); history[:, :, 3] = rng.random((300, 4)) < 0.6; history[:, :, 4] = 1
    static = np.column_stack([rng.lognormal(8, 1, 300), rng.lognormal(8, 1, 300), rng.random(300), np.full(300, np.nan), np.ones(300), np.zeros(300)])
    y = (rng.random(300) < 0.2 + 0.6 * history[:, -1, 3]).astype(int); h, s = BF.on_accounts_of_t2(history, static, static[:, :3]); past.append((h, s, y, np.ones(300)))
now = past.pop()[:2]
print("invented panel, mean probability: logistic regression %.2f, gradient boosting %.2f" % (BF.logistic(past, now).mean(), BF.boosting(past, now).mean()))
