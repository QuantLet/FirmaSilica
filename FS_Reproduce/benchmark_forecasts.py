"""Forecasts of registration that use no language model, on the information given to the AI owner: the regime of the year
before from the tax register and the accounts of two years before (t-2).

Mechanical rule. No model and no fitted rate: a microenterprise that the rules of year t no longer admit moves to profit tax,
every other firm keeps its regime, and no firm enters. A firm is not admitted when its revenue of t-2 is at or above the ceiling
that applies to year t or, from 2023, when it reports no employee.

Logistic regression and gradient boosting. Fitted each year on the panels of the earlier years, weighted by the sampling
weights, and applied to the panel of year t. The variables of a firm are its history since 2016 (turnover, margin, employees,
regime, a flag for filed accounts; in the year before the forecast year only the regime is known), the change between the last
two years, the two tax bills and the revenue relative to the ceiling computed on the accounts of t-2 with the calculator given
to the AI owner, two indicators of the rules in force, and the number of years with filed accounts. A missing value is set to
zero and flagged by an indicator of its own."""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tax_calculator import tax_calculator

C = json.loads((Path(__file__).resolve().parent / "consts.json").read_text())
CEILING = {int(k): v for k, v in C["CEILING"].items()}; FACTOR = C["FACTOR"]


def access_ceiling(t):
    """Revenue ceiling, in euro, that the revenue of the accounts is tested against for the status of year t. The lower ceiling of
    2023 applied to the revenue earned during 2023; access in 2023 was tested against the ceiling of 2022."""
    return 1_000_000 if t == 2023 else CEILING[t]


def mechanical(t, prior, revenue_eur, employees, unknown_prior_as_micro=True, keep_unknown_employees=False):
    """Probability, 1 or 0, that the firm is a microenterprise in year t. prior is 1 for a microenterprise in the register of the
    year before, 0 for a profit taxpayer, missing when unknown. A missing revenue passes the ceiling test. From 2023 a firm with
    no reported number of employees moves to profit tax, or keeps its regime with keep_unknown_employees."""
    prior = np.asarray(prior, float); rev = np.asarray(revenue_eur, float); emp = np.asarray(employees, float)
    lose = rev >= access_ceiling(t)
    if t >= 2023: lose = lose | ((emp < 1) if keep_unknown_employees else ~(emp >= 1))
    micro = (prior == 1) | (np.isnan(prior) if unknown_prior_as_micro else False)
    return (micro & ~lose).astype(float)


def fiscal_variables(t, activity, revenue, profit, employees):
    """Microenterprise tax and profit tax of the firm on its accounts of t-2 under the rules of year t, in kora, and its revenue
    relative to the ceiling of year t. Amounts in kora as shown to the AI owner; None where the accounts do not report them."""
    micro = prof = ratio = np.nan
    if revenue is not None and profit is not None and employees is not None:
        d = {"revenue": revenue, "margin": profit / revenue if revenue else 0, "employees": employees}
        prof = tax_calculator(t, activity, d, "profit", profit=profit)["tax_paid_by_firm"]
        if activity: micro = tax_calculator(t, activity, d, "micro", profit=profit)["tax_paid_by_firm"]
    if revenue is not None: ratio = float(revenue) / FACTOR / CEILING[t]
    return micro, prof, ratio


def signedlog(x): return np.sign(x) * np.log1p(np.abs(x))


def on_accounts_of_t2(history, static, fiscal=None):
    """The variables with the information of the forecast date. history has one row per firm, one column per year from 2016 to
    t-1 and the five variables turnover, margin, employees, regime and filed; static holds the micro bill, the profit bill, the
    revenue relative to the ceiling, subscribed capital and the two indicators of the rules. In the year t-1 only the regime is
    kept; the bills and the ratio are replaced by those on the accounts of t-2 (fiscal); subscribed capital is left out."""
    h = np.array(history, dtype=np.float32); h[:, -1, [0, 1, 2, 4]] = np.nan
    s = np.array(static, dtype=float); s[:, :4] = np.nan
    if fiscal is not None: s[:, :3] = fiscal
    return h, s


def variables(history, static):
    """Matrix of the variables of the two statistical forecasts."""
    h = np.array(history[:, :, :4]); h[:, :, 0] = signedlog(h[:, :, 0]); h[:, :, 2] = signedlog(h[:, :, 2])
    lags = [h[:, -lag, :] if lag <= h.shape[1] else np.full_like(h[:, 0, :], np.nan) for lag in range(1, 11)]
    current = h[:, -1, :]; previous = h[:, -2, :] if h.shape[1] > 1 else np.full_like(current, np.nan)
    s = np.array(static, dtype=float); s[:, :4] = signedlog(s[:, :4])
    a = np.column_stack([*lags, current - previous, s, np.nansum(history[:, :, 4], axis=1)])
    return np.column_stack([np.nan_to_num(a), ~np.isfinite(a)])


def _fit(model, past, now):
    """past: list of (history, static, y, weight) of the earlier years; now: (history, static) of year t."""
    z = np.concatenate([variables(h, s) for h, s, _, _ in past]); y = np.concatenate([y for _, _, y, _ in past])
    w = np.concatenate([w / np.mean(w) for _, _, _, w in past])
    sc = StandardScaler().fit(z, sample_weight=w); act = sc.var_ > 1e-10
    model.fit(np.clip(sc.transform(z)[:, act], -12, 12), y, sample_weight=w)
    return model.predict_proba(np.clip(sc.transform(variables(*now))[:, act], -12, 12))[:, 1]


def logistic(past, now):
    return _fit(LogisticRegression(C=1., max_iter=600, tol=1e-5), past, now)


def boosting(past, now):
    return _fit(HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, early_stopping=False, random_state=0), past, now)
