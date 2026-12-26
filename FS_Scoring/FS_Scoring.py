"""Runs the scoring of the paper on an invented panel, to show the input that panel_scoring.py expects and what it returns.
The panel is drawn here from a random number generator: three years, five strata, 150 firms a year, two forecasts named a and b.
It holds no firm of the register, and its results say nothing about the forecasts of the paper. example_years.csv gives the
signed errors, exits and Brier scores by year; example_gains.csv gives the mean annual absolute errors and the gain of forecast
a over forecast b with the paired 95% interval, for each quantity."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
import panel_scoring as PS

rng = np.random.default_rng(7); YEARS = (2001, 2002, 2003); tables = {}
frame = pd.DataFrame(dict(key=np.arange(400), stratum=np.repeat(np.arange(5), 80), size=rng.lognormal(11, 1, 400)))   # invented firms
POP = {0: 4000, 1: 2500, 2: 1200, 3: 600, 4: 80}                                   # firms of the sampling frame by stratum
for t in YEARS:
    d = pd.concat([g.sample(30, random_state=t + int(h)) for h, g in frame.groupby("stratum")]).reset_index(drop=True)
    d["population"] = d.stratum.map(POP); d["weight"] = d.population / 30
    chance = 1 / (1 + np.exp((np.log(d["size"]) - 11.5) * 1.5)); d["y"] = (rng.random(len(d)) < chance).astype(int)
    d["prior_micro"] = (rng.random(len(d)) < 0.2 + 0.6 * d.y).astype(int); d["valued"] = (rng.random(len(d)) < 0.95).astype(int)
    d["micro"] = 0.01 * d["size"]; d["combined"] = d.micro - 0.16 * 0.12 * d["size"]
    d["p_a"] = np.clip(chance + rng.normal(0, 0.10, len(d)), 0, 1); d["p_b"] = np.clip(0.3 + 0.5 * d.prior_micro + rng.normal(0, 0.05, len(d)), 0, 1)
    tables[t] = d.drop(columns="size")
names = ["a", "b"]
S = PS.score(tables, names)
years = PS.by_year(S, names).round(4); years.to_csv("example_years.csv", index=False)
gains = PS.gains(S, names, [("a", "b")], {str(t): [t] for t in YEARS} | {"2001-2003": list(YEARS)}).round(4); gains.to_csv("example_gains.csv", index=False)
print("Invented panel; the figures illustrate the layout only.")
print(years.to_string(index=False)); print(gains.to_string(index=False))
