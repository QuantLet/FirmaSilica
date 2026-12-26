"""Runs reproduce.py from end to end on invented firm-level tables, to show the layout of the input and of the results.
The tables are drawn from a random number generator (4,000 invented firms, a frame of 3,000 and a panel of 300 a year, 300
replicates, 200 reassignments) and are written to a temporary folder; no firm of the register is used and the figures say
nothing about the forecasts of the paper. With the firm-level data of the paper in a folder, run instead
    python reproduce.py FOLDER
which redoes the aggregate files and compares them with the published files kept in this folder."""
import sys
sys.dont_write_bytecode = True
import json, os, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
import reproduce as RP

rng = np.random.default_rng(2026); N = 4000; FACTOR = 2.7
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp); micro = rng.random(N) < 0.7; size = rng.normal(11.3, 1.3, N); rev = {}; emp = {}
    for s in range(2014, 2026):                                    # invented accounts of year s
        r = np.exp(size + rng.normal(0, 0.3, N)); r[rng.random(N) < 0.12] = np.nan; e = rng.poisson(1.1, N).astype(float); e[np.isnan(r)] = np.nan; rev[s] = r; emp[s] = e
    for s in range(2016, 2026):
        pd.DataFrame(dict(frame_key=np.arange(N), revenue_eur=rev[s - 1], employees=emp[s - 1], filed=(~np.isnan(rev[s])).astype(float), revenue_lei=rev[s] * 4.9)).to_csv(tmp / f"tasks_{s}.csv", index=False)
    stratum = rng.integers(0, 6, N); regime = {2016: micro.astype(float)}
    for t in range(2017, 2027):
        stay = np.where(regime[t - 1] == 1, 0.9, 0.06); regime[t] = (rng.random(N) < stay).astype(float)
        fr = np.sort(rng.choice(N, 3000, replace=False)); prior = regime[t - 1][fr].copy(); prior[rng.random(3000) < 0.03] = np.nan
        frame = pd.DataFrame(dict(frame_key=fr, prior=prior, registered=regime[t][fr], revenue_eur_t2=rev[t - 2][fr], employees_t2=emp[t - 2][fr])); frame.to_csv(tmp / f"frame_{t}.csv", index=False)
        frame["stratum"] = stratum[fr]; frame["population"] = frame.groupby("stratum").stratum.transform("size")
        p = frame.groupby("stratum", group_keys=False).head(50).reset_index(drop=True) if t > 2017 else frame.head(300).reset_index(drop=True); k = p.frame_key.to_numpy(); n = len(p)
        years = np.arange(2016, t); h = np.stack([np.column_stack([rev[y][k] * 4.9, rng.normal(0.1, 0.1, n), emp[y][k], regime[y][k], (~np.isnan(rev[y][k])).astype(float)]) for y in years], axis=1).astype(np.float32)
        weight = (p.population / p.groupby("stratum").stratum.transform("size")).to_numpy(float); np.savez_compressed(tmp / f"history_{t}.npz", history=h, registered=p.registered.to_numpy(int), weight=weight)
        if t == 2017: continue
        base = rev[t - 1][k] * 4.9; profit = base * rng.normal(0.1, 0.1, n); noise = lambda sd: np.clip(np.where(p.prior.fillna(0.5) == 1, 0.85, 0.07) + rng.normal(0, sd, n), 0, 1)
        shown = np.round(rev[t - 2][k] * FACTOR, -2)
        p = p.assign(key=k, weight=weight, base_lei=base, gross_profit_lei=np.where(profit >= 0, profit, np.nan), gross_loss_lei=np.where(profit < 0, -profit, np.nan), employees_t1=emp[t - 1][k], activity_t1=np.where(k % 9 == 0, "6201", "4711"),
                     activity=np.where(k % 9 == 0, "6201", "4711"), revenue_kora=shown, profit_kora=np.round(shown * 0.1, -1), employees_shown=emp[t - 2][k],
                     p_haiku=noise(0.08), p_sol=noise(0.10), p_qwen=noise(0.15), p_gptoss=noise(0.15), p_nemotron=np.round(noise(0.3)))
        p.drop(columns=["revenue_eur_t2", "employees_t2"]).to_csv(tmp / f"panel_{t}.csv", index=False)
    (tmp / "settings.json").write_text(json.dumps({"multiplier_columns": N}))
    RP.run(tmp, out=HERE, replicates=300, draws=200, compare=False, prefix="example")
print(pd.read_csv("example_years.csv").query("year == 2024").to_string(index=False))
