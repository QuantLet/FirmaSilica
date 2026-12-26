"""Analyses built on the probabilities of the forecasts and on the valuation of the firms: averages of models, the
reassignment of a model's probabilities among comparable firms, the decomposition of the error into five groups of firms with
the offsetting index, and the share of firms affected by the change of rules with the rule that uses a model only in the years
with a change. The errors, gains and intervals of the averages and of the rule come from panel_scoring.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tax_calculator import tax_calculator

C = json.loads((Path(__file__).resolve().parent / "consts.json").read_text()); CEILING = {int(k): v for k, v in C["CEILING"].items()}
YEARS_WITH_CHANGE = [2018, 2023, 2024, 2025, 2026]


# averages of models -------------------------------------------------------------------------------------------------------
def equal_average(*probabilities): return np.mean(np.column_stack(probabilities), axis=1)
def median(*probabilities): return np.median(np.column_stack(probabilities), axis=1)


def weight_from_earlier_years(signed_a, signed_b, year):
    """Weight of model a in the pair, chosen on a grid of 101 values to minimise the sum of the absolute errors of the weighted
    pair in the years before `year`; one half in the first year. signed_a, signed_b: signed error by year, in lei."""
    earlier = [s for s in sorted(signed_a) if s < year]; grid = np.linspace(0, 1, 101)
    return .5 if not earlier else float(grid[np.argmin([sum(abs(x * signed_a[s] + (1 - x) * signed_b[s]) for s in earlier) for x in grid])])


# reassignment -------------------------------------------------------------------------------------------------------------
def reassign(p, y, stake, weight, stratum, prior, valued, draws=10000, seed=0):
    """Absolute error in lei of the forecast after its probabilities are shuffled among comparable valued firms: firms of the
    same sampling stratum, prior regime and sampling weight. Returns the original signed error, the absolute errors of the
    draws, and the number of cells. If the match between probabilities and tax differences carries no information, the
    original error looks like one of the draws."""
    a = np.asarray(valued, bool); gw = (np.asarray(stake, float) * np.asarray(weight, float))[a]; yy = np.asarray(y, float)[a]; pp = np.asarray(p, float)[a]
    prior = np.nan_to_num(np.asarray(prior, float), nan=-1.)
    cell = pd.factorize(pd.MultiIndex.from_arrays([np.asarray(stratum)[a], prior[a], np.round(np.asarray(weight, float)[a], 9)]))[0]
    order = np.argsort(cell, kind="stable"); cs = cell[order]; po = pp[order]; go = gw[order]; base = float((yy * gw).sum())
    rng = np.random.default_rng(seed); out = np.empty(draws)
    for b in range(draws): out[b] = (po[np.lexsort((rng.random(len(po)), cs))] * go).sum() - base
    return float(((pp - yy) * gw).sum()), np.abs(out), int(len(np.unique(cs)))


# five groups and offsetting -----------------------------------------------------------------------------------------------
GROUPS = ["former microenterprise under the ceiling with an employee", "former microenterprise above the ceiling", "other former microenterprise",
          "former profit taxpayer", "prior regime unknown"]


def five_groups(t, prior, revenue_eur, employees):
    """Group of each firm (0 to 4, as in GROUPS) on the regime of the year before and the accounts of t-2."""
    prior = np.asarray(prior, float); rev = np.asarray(revenue_eur, float); emp = np.asarray(employees, float); pm = prior == 1
    over = pm & (rev > CEILING[t]); under = pm & (rev <= CEILING[t]) & (emp >= 1)
    return np.select([under, over, pm, prior == 0], [0, 1, 2, 3], 4)


def offsetting(p, y, stake, weight, group):
    """Net absolute error, sum of the absolute errors of the groups, and the offsetting index 1 - net / sum: the share of the
    errors of the groups that cancels between groups. Lei."""
    e = (np.asarray(p, float) - y) * stake * weight; by = np.array([e[group == k].sum() for k in range(5)])
    return dict(net_abs=abs(by.sum()), sum_abs_groups=np.abs(by).sum(), offset_index=1 - abs(by.sum()) / np.abs(by).sum())


# firms affected by the change of rules -------------------------------------------------------------------------------------
def exposure(t, activity, values):
    """For one firm, from the facts shown to the AI owner (values holds revenue, profit, employees in kora where reported):
    affected (the calculator gives a different microenterprise tax, rate or warning under the rules of t and of t-1), excluded
    under both sets of rules (and whether by the ceiling), admitted by at least one set, and no reported number of employees.
    None when revenue or activity is missing."""
    if "revenue" not in values or not activity: return None
    rev = values["revenue"]; pr = values.get("profit", 0); d = dict(revenue=rev, margin=pr / rev if rev else 0, employees=values.get("employees", 0)); res = []
    for year in (t, t - 1):
        z = tax_calculator(year, activity, d, regime="micro"); w = z.get("warning", ""); res.append((z["tax_paid_by_firm"], z.get("micro_rate"), "ceiling" in w, "employee" in w))
    affected = res[0] != res[1]; ceiling_both = res[0][2] and res[1][2]; out_both = (res[0][2] or res[0][3]) and (res[1][2] or res[1][3])
    return dict(affected=affected, excluded_both=affected and out_both, excluded_ceiling_both=affected and ceiling_both, excluded_employee_both=affected and out_both and not ceiling_both,
                admitted=not out_both, no_employee_number="employees" not in values)


def exposure_rule(year, p_model, p_historical):
    """The rule that uses the model in the years with a change of rules and the historical forecast in the other years."""
    return p_model if year in YEARS_WITH_CHANGE else p_historical
