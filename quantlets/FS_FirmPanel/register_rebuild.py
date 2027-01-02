"""Register entries for the county-years whose published file does not hold the entries of that year: Mures 2018 and Maramures 2019.
The Mures file of 2019 is stored in the package of 2018 and is used for 2019.

A missing county-year is rebuilt from the file of the same county one year later, which records the date from which each tax runs.
1. A tax that runs from on or before the date of the missing snapshot was in force then.
2. Otherwise, only for a firm with accounts for the year before: a tax that starts after that date means the other regime;
   failing that, the regime implied by the tax expense in the accounts of the year.
3. A firm left unclassified has no row.

Applied to the other counties, the rule classifies 95.8% of firms in 2018 and 96.8% in 2019 and agrees with the register for 99.5% and
99.6% of them. It understates moves from profit tax to the microenterprise regime. The data are public; firm-level files are not distributed."""
import numpy as np
import pandas as pd

SNAPSHOT = {2018: pd.Timestamp("2018-08-08"), 2019: pd.Timestamp("2019-07-05")}   # latest starting date in the intact counties


def rebuild(later, year, booked, had_accounts):
    """later: rows of the following snapshot for the firms of the county (cui, micro_tax, profit_tax, micro_tax_date, profit_tax_date).
    booked: regime implied by the accounts of `year` (1 microenterprise, 0 profit tax), indexed by cui.
    had_accounts: identifiers of the firms with accounts for year - 1."""
    cut = SNAPSHOT[year]
    b = later.cui.map(booked).to_numpy(float)
    before = later.cui.isin(had_accounts).to_numpy()
    m = ((later.micro_tax == 1) & (later.micro_tax_date <= cut)).to_numpy()
    p = ((later.profit_tax == 1) & (later.profit_tax_date <= cut)).to_numpy()
    late_m = ((later.micro_tax == 1) & (later.micro_tax_date > cut)).to_numpy()
    late_p = ((later.profit_tax == 1) & (later.profit_tax_date > cut)).to_numpy()
    s = np.full(len(later), np.nan)
    s[p] = 0
    s[m] = 1
    other = np.where(late_p & ~late_m, 1.0, np.where(late_m & ~late_p, 0.0, np.nan))
    for v in (np.where(before, other, np.nan), np.where(before, b, np.nan)):
        fill = np.isnan(s) & ~np.isnan(v)
        s[fill] = v[fill]
    out = later.assign(snapshot_year=year, micro_tax=s == 1, profit_tax=(s == 0) | p,
                       micro_tax_date=later.micro_tax_date.where(m), profit_tax_date=later.profit_tax_date.where(p))
    return out[~np.isnan(s)]
