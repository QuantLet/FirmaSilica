"""Scoring of forecasts of registration on the panel, in lei, with paired intervals from stratified replicates.

A forecast gives each firm of the panel a probability p of being registered as a microenterprise in year t. The register gives
the outcome y (1 or 0). Each firm has two liabilities valued on its accounts, the microenterprise tax and the profit tax.
Moving a firm between the regimes changes
  the microenterprise tax by   micro      (its liability as a microenterprise),
  the profit tax by            profit     (minus its liability as a profit taxpayer),
  the combined liability by    combined = micro + profit.
The error of a forecast in a quantity is the weighted sum over firms of (p - y) times that amount: the forecast liability less
the liability under the registered regimes. The error in exits is the weighted number of former microenterprises that the
register no longer lists as such, less the number that the forecast expects. Firms whose liabilities could not be valued count
with zero in the three amounts.

Sampling uncertainty: the panel is a stratified sample without replacement. A replicate adds to each total the stratum sums of
the centred firm contributions times a standard normal multiplier of the firm, scaled by the finite population correction. A
firm keeps its multiplier in every year and for every forecast, so differences between forecasts and sums over years are paired.
The interval of a gain is the 2.5% to 97.5% range of the replicates of the difference in absolute errors.

A table of a year has one row per firm with the columns
  key         index of the firm, the same in every year in which the firm is drawn
  stratum     sampling stratum
  population  number of firms of the sampling frame in the stratum
  weight      sampling weight
  y           1 if the register lists the firm as a microenterprise in year t, else 0
  valued      1 if both liabilities are valued
  combined, micro   the amounts above, in lei
  prior_micro 1 if the firm was registered as a microenterprise the year before
and one column p_<name> for each forecast."""
import numpy as np
import pandas as pd

QUANTITIES = ("combined", "micro", "profit", "exits")


def multipliers(columns, replicates=3000, seed=121212):
    """Standard normal multipliers, one row per replicate and one column per firm key."""
    return np.random.default_rng(seed).standard_normal((replicates, columns))


def totals(cols, table, A):
    """Totals of the columns of firm contributions, and their replicates."""
    point = cols.sum(0); sim = np.tile(point, (len(A), 1))
    stratum = table["stratum"].to_numpy(); population = table["population"].to_numpy(); key = table["key"].to_numpy()
    for h in np.unique(stratum):
        ix = np.flatnonzero(stratum == h); n = len(ix); N = population[ix[0]]
        if n == N or n < 2: continue   # a stratum taken in full adds no sampling variance
        sim += A[:, key[ix]] @ ((cols[ix] - cols[ix].mean(0)) * np.sqrt((1 - n / N) * n / (n - 1)))
    return point, sim


def score_year(table, names, A):
    """Errors of the forecasts in one year: for each quantity the signed totals and their replicates, with the Brier scores
    and the exits from the microenterprise regime."""
    y = table["y"].to_numpy(float); w = table["weight"].to_numpy(float); a = table["valued"].to_numpy(bool); pm = table["prior_micro"].to_numpy(bool)
    g = np.where(a, table["combined"].to_numpy(float), 0.); mi = np.where(a, table["micro"].to_numpy(float), 0.)
    p = {k: table["p_" + k].to_numpy(float) for k in names}
    assert all(np.isfinite(p[k]).all() for k in names), "a forecast has no probability for some firm"
    out = {"combined": totals(np.column_stack([(p[k] - y) * g * w for k in names]), table, A),
           "micro": totals(np.column_stack([(p[k] - y) * mi * w for k in names]), table, A),
           "profit": totals(np.column_stack([(p[k] - y) * (g - mi) * w for k in names]), table, A),
           "exits": totals(np.column_stack([w * (y - p[k]) * pm for k in names]), table, A)}
    out["brier"] = np.array([(w * (p[k] - y) ** 2).sum() / w.sum() for k in names])
    out["exits_register"] = float((w * (1 - y) * pm).sum()); out["exits_forecast"] = np.array([(w * (1 - p[k]) * pm).sum() for k in names])
    return out


def score(tables, names, columns=None, replicates=3000, seed=121212):
    """Scores of every year. tables maps the year to its table; columns is the number of multiplier columns (by default the
    number of firm keys)."""
    if columns is None: columns = 1 + max(int(t["key"].max()) for t in tables.values())
    A = multipliers(columns, replicates, seed)
    return {t: score_year(tables[t], names, A) for t in tables}


def by_year(S, names):
    """Signed errors by year and forecast (million lei), exits and Brier scores."""
    rows = []
    for t in S:
        for j, k in enumerate(names):
            rows.append(dict(year=t, forecast=k, signed_combined=S[t]["combined"][0][j] / 1e6, signed_micro=S[t]["micro"][0][j] / 1e6, signed_profit=S[t]["profit"][0][j] / 1e6,
                             exits_register=S[t]["exits_register"], exits=S[t]["exits_forecast"][j], brier=S[t]["brier"][j]))
    return pd.DataFrame(rows)


def gain(S, names, model, against, years, quantity="combined"):
    """Mean annual absolute error of a forecast and of the one it is compared with over the years named, and the gain of the
    forecast (error of the other less its own) with its 95% interval. Million lei; firms for exits."""
    j, h = names.index(model), names.index(against); m = len(years); sc = 1. if quantity == "exits" else 1e6
    d = sum(np.abs(S[t][quantity][1][:, h]) - np.abs(S[t][quantity][1][:, j]) for t in years) / m / sc
    e = lambda i: sum(abs(S[t][quantity][0][i]) for t in years) / m / sc
    return dict(quantity=quantity, model=model, against=against, years=m, err_model=e(j), err_against=e(h), gain=e(h) - e(j), lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)))


def gains(S, names, pairs, periods):
    """Table of gains for the pairs (model, against) and the periods {label: years}, for the four quantities."""
    return pd.DataFrame([dict(gain(S, names, k, h, yrs, q), period=per) for q in QUANTITIES for k, h in pairs for per, yrs in periods.items()])
