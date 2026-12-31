"""Shared interface for all clones (PROTOCOL_clones.md §2, §8–§10).

A clone predicts, for target year t and every firm in X_t:
  p_R1        probability of filing in t
  p_R3        probability of hiring 0→1 (NaN for firms with ≥1 employee in t−1)
  p_R4        probability of micro-tax registration in t
  R2_d00..R2_d19   20 draws of revenue in t, conditional on filing, in LEI — the reporting currency in which the
                   thresholds bind (EUR ceiling × BNR rate of 31 Dec t−1). Clones therefore need no exchange-rate
                   forecast; reality is compared in lei too (PROTOCOL_clones.md v1.3).
Predictions go to date_firmsim/clones/predictions/<clone>/<t>.parquet.

The information set is enforced here, not in the clones. ROLLING ORIGIN PER TEST (v1.4): outcomes may be used only up
to last_outcome_year(t) = the year BEFORE the announcement of the reform tested in t (test 2023, announced Jul 2022:
≤ 2021; 2024, Oct 2023: ≤ 2022; 2025 and 2026, Dec 2024: ≤ 2023; 2018, Nov 2017: ≤ 2016), and t−1 otherwise. So the
2022 response to the announced 2023 reform never enters a model evaluated on 2023. Every clone reads the cutoff here.
"""
import numpy as np
import pandas as pd

from firmsim.inventory import DATA

ANNOUNCED = {2018: 2017, 2023: 2022, 2024: 2023, 2025: 2024, 2026: 2024}   # test year → year of the announcement


def last_outcome_year(t):
    """Last year whose outcomes a clone for target year t may use (training, calibration, baselines)."""
    return ANNOUNCED[t] - 1 if t in ANNOUNCED else t - 1


FX = pd.read_csv(DATA / "bnr" / "eur_ron_bnr.csv").set_index("year")["eur_ron_year_end"]

TASKS = DATA / "clones" / "tasks"
PRED = DATA / "clones" / "predictions"
YEARS = range(2016, 2027)
N_DRAWS = 20
DRAW_COLS = [f"R2_d{k:02d}" for k in range(N_DRAWS)]
SEED = 20260926
SECTOR_GROUP = {**{d: "services" for d in [*range(58, 64), 68, *range(69, 76), *range(77, 83), *range(86, 89)]},
                **{d: "trade_transport" for d in [*range(45, 48), *range(49, 54)]}}
BOOL = ["micro_tax_tm1", "profit_tax_tm1", "wage_tax_tm1", "vat_tm1"]


def features(X):
    """Derived features used by several clones; relative to the legal parameters wherever possible."""
    X = X.copy()
    for c in BOOL:
        X[c] = X[c].map({True: 1.0, False: 0.0}).astype(float)
    X["rev_lei_tm1"] = X.rev_eur_tm1 * X.target_year.map(lambda t: FX[t - 1])
    X["log_rev_tm1"] = np.log1p(X.rev_eur_tm1.clip(lower=0))
    X["log_rev_tm2"] = np.log1p(X.rev_eur_tm2.clip(lower=0))
    X["growth_tm1"] = X.log_rev_tm1 - X.log_rev_tm2
    X["log_emp_tm1"] = np.log1p(X.emp_tm1)
    X["emp0"] = (X.emp_tm1 == 0).astype(float)
    X["margin_tm1"] = (X.net_result_eur_tm1 / X.rev_eur_tm1.where(X.rev_eur_tm1 > 0)).clip(-2, 2)
    X["div"] = pd.to_numeric(X.nace_division, errors="coerce")
    X["sector_group"] = X["div"].map(SECTOR_GROUP).fillna("other")
    X["log_x_t"] = np.log(X.x_t.clip(lower=1e-4))
    X["log_x_elig"] = np.log(X.x_elig.clip(lower=1e-4))
    X["log_x_tp1"] = np.log(X.x_tp1.clip(lower=1e-4))
    X["rate_threshold_rel"] = (X.rate_threshold_t / X.ceiling_t).fillna(0)
    return X


def load_X(t):
    return features(pd.read_parquet(TASKS / f"X_{t}.parquet"))


def load_Y(s):
    Y = pd.read_parquet(TASKS / f"Y_{s}.parquet")
    Y["R1"] = Y.R1_files.astype(float)
    Y["R2_rev_lei"] = Y.R2_rev_eur * FX[s] if s in FX.index else np.nan
    Y["R4"] = Y.R4_micro.map({True: 1.0, False: 0.0}).astype(float)
    return Y


def training(t, first=2016):
    """(X_s joined with Y_s) for first ≤ s ≤ last_outcome_year(t) — the only outcomes a clone for t may see."""
    out = []
    for s in range(first, last_outcome_year(t) + 1):
        out.append(load_X(s).merge(load_Y(s)[["cui", "R1", "R2_rev_lei", "R3_hire", "R4", "emp_t"]], on="cui"))
    return pd.concat(out, ignore_index=True) if out else None


def save(clone, t, X, p_R1, p_R3, p_R4, draws):
    draws = np.asarray(draws, float)
    assert draws.shape == (len(X), N_DRAWS), draws.shape
    out = pd.DataFrame({"cui": X.cui.values, "target_year": t, "p_R1": p_R1, "p_R3": p_R3, "p_R4": p_R4})
    out["p_R3"] = np.where(X.emp_tm1.values == 0, out.p_R3, np.nan)
    out = pd.concat([out, pd.DataFrame(draws, columns=DRAW_COLS)], axis=1)
    (PRED / clone).mkdir(parents=True, exist_ok=True)
    out.to_parquet(PRED / clone / f"{t}.parquet", index=False)
    return out
