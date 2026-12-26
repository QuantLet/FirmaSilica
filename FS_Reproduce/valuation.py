"""Valuation of a firm's registration in lei: the tax it owes in year t as a microenterprise less the tax it owes as a profit
taxpayer, computed on its accounts of the year before (t-1) under the rules of year t. The forecast error of a method in lei
is the sum over firms of (probability - registered outcome) x this difference x the sampling weight.

As a microenterprise the firm pays the microenterprise rate on its tax base (total revenue; turnover from 2026) until the
quarter in which its revenue, spread evenly over the year, passes the ceiling, and 16% profit tax on the share of its gross
profit earned from that quarter. In 2024 and 2025 the rate is 1% until the quarter in which revenue passes EUR 60,000 and 3%
after, and 3% all year for the listed activities. As a profit taxpayer it pays 16% of its gross profit. A loss counts as zero
profit; losses carried forward are not used. Euro amounts use the exchange rate of the end of year t-1.

A firm is valued when its accounts of t-1 report the tax base and a gross profit or a gross loss."""
import json
from pathlib import Path

import numpy as np

C = json.loads((Path(__file__).resolve().parent / "consts.json").read_text())
CEILING = {int(k): v for k, v in C["CEILING"].items()}; FX = {int(k): v for k, v in C["FX"].items()}
RATE_THRESHOLD = {int(k): v for k, v in C["RATE_THRESHOLD"].items()}; CAEN_3PCT = list(C["CAEN_3PCT"]); PROFIT_TAX = 0.16


def tax_base(t):
    """Name of the tax base of the microenterprise tax in year t."""
    return "turnover" if t >= 2026 else "total_revenue"


def before_quarter(revenue_eur, limit):
    """Share of the year before the quarter in which cumulative revenue first exceeds the limit; 1 if it never does."""
    r = np.asarray(revenue_eur, float)
    return np.where(r > limit, np.clip(np.floor(4 * limit / np.where(r > 0, r, np.inf)), 0, 4) / 4, 1.0)


def micro_rate(t, employees, revenue_eur, activity):
    """Rate of the microenterprise tax in year t (2016 to 2026)."""
    emp = np.asarray(employees, float); rev = np.asarray(revenue_eur, float)
    if t == 2016: return np.select([emp >= 2, emp >= 1], [.01, .02], .03)
    if t <= 2022: return np.where(emp >= 1, .01, .03)
    if t in RATE_THRESHOLD: return np.where((rev > RATE_THRESHOLD[t]) | np.isin(np.asarray(activity, str), CAEN_3PCT), .03, .01)
    return np.full(rev.shape, .01)


def valuation(t, base_lei, gross_profit_lei, gross_loss_lei, employees, activity):
    """Returns (micro, combined, valued) for arrays of firms: the microenterprise tax of the firm as a microenterprise, the
    difference in microenterprise tax plus profit tax between the two regimes, and whether the firm is valued. Amounts in lei
    from the accounts of t-1, missing where not reported; activity is the four-digit code. Firms not valued receive zero."""
    b = np.asarray(base_lei, float); gp = np.asarray(gross_profit_lei, float); gl = np.asarray(gross_loss_lei, float)
    valued = ~np.isnan(b) & (~np.isnan(gp) | ~np.isnan(gl))
    base = np.clip(np.nan_to_num(b), 0, None); profit = np.clip(np.nan_to_num(gp) - np.nan_to_num(gl), 0, None)
    emp = np.nan_to_num(np.asarray(employees, float)); rev = base / FX[t - 1]
    low = micro_rate(t, emp, np.zeros(rev.shape), activity); high = micro_rate(t, emp, rev, activity)
    s_rate = np.where(high > low, before_quarter(rev, RATE_THRESHOLD[t]), 1.0) if t in RATE_THRESHOLD else 1.0
    s_micro = before_quarter(rev, CEILING[t])
    micro = (np.minimum(s_rate, s_micro) * low + np.clip(s_micro - s_rate, 0, None) * high) * base
    combined = micro - PROFIT_TAX * s_micro * profit
    return np.where(valued, micro, 0.), np.where(valued, combined, 0.), valued
