"""Shows the derived analyses on an invented panel of 600 firms for one year, drawn from a random number generator: the
equal average and the median of invented model probabilities, the reassignment of one model's probabilities among comparable
firms (1,000 draws), the five groups with the offsetting index, and the firms affected by the change of rules for four invented
cases. derived_example.csv and affected_examples.csv hold the results. No firm of the register is used."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
import derived_analyses as DA

rng = np.random.default_rng(11); N = 600; t = 2024
prior = (rng.random(N) < 0.7).astype(float); prior[rng.random(N) < 0.03] = np.nan; revenue = rng.lognormal(11.3, 1.4, N); employees = rng.poisson(1.0, N).astype(float)
stratum = rng.integers(0, 12, N); weight = np.repeat(80., N); stake = rng.normal(-2000, 9000, N); valued = rng.random(N) < 0.95
y = (rng.random(N) < np.where(prior == 1, 0.8, 0.05)).astype(float)
model_a = np.clip(np.where(prior == 1, 0.75, 0.08) + rng.normal(0, 0.1, N), 0, 1); model_b = np.clip(np.where(prior == 1, 0.85, 0.04) + rng.normal(0, 0.15, N), 0, 1); model_c = np.clip(model_a + rng.normal(0, 0.2, N), 0, 1)
group = DA.five_groups(t, prior, revenue, employees); rows = []
for name, p in (("model a", model_a), ("model b", model_b), ("equal average of a and b", DA.equal_average(model_a, model_b)), ("median of a, b and c", DA.median(model_a, model_b, model_c))):
    o = DA.offsetting(p, y, np.where(valued, stake, 0.), weight, group); rows.append(dict(forecast=name, net_abs_lei=round(o["net_abs"]), sum_abs_groups_lei=round(o["sum_abs_groups"]), offset_index=round(o["offset_index"], 3)))
original, draws, cells = DA.reassign(model_a, y, stake, weight, stratum, prior, valued, draws=1000, seed=1)
d = pd.DataFrame(rows); d["reassigned_mean_abs_lei"] = [round(draws.mean())] + [np.nan] * 3; d["draws_at_least_as_close"] = [int((draws <= abs(original)).sum())] + [np.nan] * 3
d.to_csv("derived_example.csv", index=False); print(d.to_string(index=False))
cases = [("shop with one employee", "4711", dict(revenue=400000., profit=40000., employees=1)), ("shop with no employee", "4711", dict(revenue=400000., profit=40000., employees=0)),
         ("software firm", "6201", dict(revenue=300000., profit=90000., employees=2)), ("revenue above both ceilings", "4690", dict(revenue=4000000., profit=200000., employees=5))]
e = pd.DataFrame([dict(invented_case=n, year=yr, **{k: int(v) for k, v in DA.exposure(yr, a, v).items()}) for n, a, v in cases for yr in (2023, 2024, 2025, 2026)])
e.to_csv("affected_examples.csv", index=False); print(e.to_string(index=False))
