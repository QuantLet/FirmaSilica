"""The historical forecasts of registration: every firm of the sampling frame receives the share of firms of its class that
were registered as microenterprises in earlier years.

Classes, on the regime of the year before (prior) and the accounts of two years before (t-2):
  a former microenterprise that the rules of year t no longer admit (revenue at or above the ceiling that applies to year t
  or, from 2023, no employee) is forced out;
  another former microenterprise is above or below, by whether its projected revenue of the year before exceeds the ceiling of
  that year;
  a former profit taxpayer is an entry candidate when its revenue is under the ceiling of the year before, and a new entrant
  when it lies between that ceiling and the ceiling that applies to year t;
  with separate_missing, firms whose accounts of t-2 report no revenue or no employees form two classes of their own, by
  prior regime.
The rate of a class is the number of its firms registered as microenterprises in year u divided by the number of its firms,
summed over the earlier years u. The four forecasts differ in two choices: the earlier years used from 2024 (all, or those
since 2023, when the employee condition came into force) and separate_missing. A class with fewer than 30 earlier firms takes
the rate of a broader class. For 2023 the rates are those of the transitions of 2019, 2020 and 2022, given in RATES_2023.

Projected revenue: the revenue of t-2 times a growth factor drawn from the growth observed, in the last year whose outcomes
were known, among firms of the same revenue decile with or without employees; a firm is above when the median of 20 draws
exceeds the ceiling."""
import numpy as np

DRAWS = 20; BLOCK = 25000; MIN_FIRMS = 30
RATES_2023 = dict(above=1 - .084, below=1 - .046, forced=0., entry=.058, new=0.)


class RevenueProjection:
    """Growth of revenue by cell, from the firms of one year: log revenue of the year before, an indicator of no employee,
    an indicator of filed accounts, and the revenue in lei of the year before and of the year."""
    def __init__(self, revenue_eur, no_employee, filed, revenue_lei, next_revenue_lei):
        log_rev = np.log1p(np.clip(np.asarray(revenue_eur, float), 0, None))
        self.edges = np.quantile(log_rev[~np.isnan(log_rev)], np.linspace(0.1, 0.9, 9))
        cell = self.cells(revenue_eur, no_employee); nxt = np.asarray(next_revenue_lei, float); lei = np.asarray(revenue_lei, float)
        keep = (np.asarray(filed) == 1) & (lei > 0) & ~np.isnan(nxt)
        g = np.log1p(np.clip(nxt[keep], 0, None)) - np.log1p(lei[keep])
        self.growth = {k: g[cell[keep] == k] for k in np.unique(cell[keep])}; self.growth_all = g

    def cells(self, revenue_eur, no_employee):
        log_rev = np.nan_to_num(np.log1p(np.clip(np.asarray(revenue_eur, float), 0, None)))
        return np.searchsorted(self.edges, log_rev) * 2 + np.asarray(no_employee).astype(int)

    def above(self, revenue_eur, no_employee, ceiling, rng):
        """True where the median projected revenue exceeds the ceiling; firms are processed in blocks, in their order."""
        rev = np.asarray(revenue_eur, float); emp0 = np.asarray(no_employee); out = np.zeros(len(rev), dtype=bool)
        for start in range(0, len(rev), BLOCK):
            r = rev[start:start + BLOCK]; c = self.cells(r, emp0[start:start + BLOCK]); g = np.empty((len(r), DRAWS))
            for k in np.unique(c):
                idx = np.where(c == k)[0]; g[idx] = rng.choice(self.growth.get(k, self.growth_all), size=(len(idx), DRAWS))
            base = np.log1p(np.nan_to_num(np.clip(r, 0, None)))[:, None]
            out[start:start + len(r)] = np.median(np.expm1(base + g).clip(min=0), axis=1) > ceiling
        return out


def classes(t, prior, revenue_eur, employees, above, ceiling_before, ceiling_access, separate_missing):
    """Indicators of the classes of year t. ceiling_before is the ceiling of year t-1 and ceiling_access the one that the
    revenue is tested against for the status of year t, in euro."""
    prior = np.asarray(prior, float); rev = np.asarray(revenue_eur, float); emp = np.asarray(employees, float)
    old = rev < ceiling_before; new = (prior == 0) & (rev >= ceiling_before) & (rev < ceiling_access)
    forced = (prior == 1) & (((~(emp >= 1)) | (rev >= ceiling_access)) if t >= 2023 else (rev >= ceiling_access))
    miss = (np.isnan(rev) | np.isnan(emp)) if separate_missing else np.zeros(len(rev), dtype=bool)
    forced = forced & ~miss; old = old & ~miss; new = new & ~miss
    return dict(missing_micro=(prior == 1) & miss, missing_profit=(prior == 0) & miss, still=(prior == 1) & ~forced & ~miss, above=(prior == 1) & ~forced & above & ~miss,
                below=(prior == 1) & ~forced & ~above & ~miss, forced=forced, entry=(prior == 0) & old, new=new, old=old)


class HistoricalForecast:
    """One of the four forecasts. Call forecast() for the years in order, from 2017; each call returns the probabilities of
    the year and then adds the year to the history with its registered outcomes."""
    def __init__(self, all_earlier_years=True, separate_missing=True):
        self.pooled = all_earlier_years; self.separate = separate_missing; self.history = {}

    def _rate(self, years, key, fallback=None):
        count = sum(self.history[u][key][0] for u in years)
        if fallback is not None and count < MIN_FIRMS: return self._rate(years, fallback)
        return sum(self.history[u][key][1] for u in years) / count if count else 0.

    def forecast(self, t, prior, revenue_eur, employees, above, ceiling_before, ceiling_access, registered_micro):
        prior = np.asarray(prior, float); y = np.asarray(registered_micro, float); above = np.asarray(above, bool)
        m = classes(t, prior, revenue_eur, employees, above, ceiling_before, ceiling_access, self.separate); p = None
        if self.history:
            h = self.history
            if t == 2023: r = dict(RATES_2023)
            else:
                yrs = [u for u in h if u < t and (self.pooled or u >= 2023 or t < 2023)]
                r = dict(above=self._rate(yrs, "above", "still"), below=self._rate(yrs, "below"), forced=self._rate(yrs, "forced"), entry=self._rate(yrs, "entry"), new=self._rate(yrs, "new", "entry") if t <= 2022 else 0.)
            p = np.where(prior == 1, np.where(above, r["above"], r["below"]), np.where(prior == 0, np.where(m["old"], r["entry"], np.where(m["new"], r["new"], 0.)), np.nan))
            if self.separate:
                yrs = [u for u in h if u < t and (self.pooled or u >= 2023 or t <= 2023)]
                def own(key, broader):
                    c = sum(h[u][key][0] for u in yrs); return sum(h[u][key][1] for u in yrs) / c if c >= MIN_FIRMS else broader
                p[m["missing_micro"]] = own("missing_micro", r["below"]); p[m["missing_profit"]] = own("missing_profit", r["entry"])
            p = np.where(np.isnan(p), np.nanmean(p), p); p[m["forced"]] = r["forced"]   # a firm of unknown prior regime takes the mean
        self.history[t] = {k: (int(v.sum()), int(y[v].sum())) for k, v in m.items() if k != "old"}
        return p
