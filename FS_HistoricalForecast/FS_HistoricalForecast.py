"""Shows the historical forecasts on an invented sampling frame drawn from a random number generator: 5,000 firms a
year, 2019 to 2022, with invented prior regimes, revenues, employees and registered outcomes. No firm of the register is used.
historical_example.csv gives, by year and forecast, the mean probability of microenterprise registration next to the invented
registered share; the two choices are the earlier years used for the rates and separate rates for firms with missing accounts.
Before 2024 the first choice makes no difference, as in the paper."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
import historical_forecast as HF

rng = np.random.default_rng(7); N = 5000; CEILING = 1_000_000
F = {(a, s): HF.HistoricalForecast(a, s) for a in (True, False) for s in (True, False)}; rows = []
for t in range(2019, 2023):
    prior = (rng.random(N) < 0.7).astype(float); prior[rng.random(N) < 0.02] = np.nan
    revenue = rng.lognormal(11.5, 1.6, N); revenue[rng.random(N) < 0.15] = np.nan; employees = rng.poisson(1.2, N).astype(float); employees[np.isnan(revenue)] = np.nan
    lei = np.nan_to_num(revenue) * 4.8; nxt = lei * np.exp(rng.normal(0.05, 0.4, N)); filed = (~np.isnan(revenue)).astype(int)
    proj = HF.RevenueProjection(revenue, employees == 0, filed, lei, nxt)             # growth by cell, here from the same invented year
    above = proj.above(revenue, employees == 0, CEILING, np.random.default_rng(t))
    stay = np.where(prior == 1, np.where(np.isnan(revenue), 0.6, np.where(above, 0.5, 0.93)), np.where(np.isnan(revenue), 0.02, 0.06))
    y = (rng.random(N) < np.nan_to_num(stay, nan=0.3)).astype(float)
    for (a, s), f in F.items():
        p = f.forecast(t, prior, revenue, employees, above, CEILING, CEILING, y)
        if p is not None: rows.append(dict(year=t, earlier_years="all" if a else "since 2023 from 2024", missing_accounts="separate rates" if s else "with the others", mean_probability=round(float(p.mean()), 4), registered_share=round(float(y.mean()), 4)))
d = pd.DataFrame(rows); d.to_csv("historical_example.csv", index=False); print(d.to_string(index=False))
