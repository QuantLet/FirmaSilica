"""Builds the firm-level tables that reproduce.py reads, from two tables that public_sources.py builds from the public files:
the published financial statements, one row per firm and year, and the register of taxpayers, one row per firm and
snapshot. The steps are those of the paper: the sampling frame of each year, the registration known for the years
without a complete register, the valuation of each firm in lei, the coordinated draw of 12,800 firms a year, the
accounts shown to the AI owner and the history of each sampled firm.

usage: python assemble.py FOLDER [--out FOLDER]

FOLDER holds
  statements.parquet     firm, year (2014 to 2025), filer_type, activity, activity_rev2, turnover, total_revenue,
                         gross_profit, gross_loss, net_profit, net_loss, employees, eur_ron
  register.parquet       firm, year (2018 to 2026), micro_tax, profit_tax, micro_tax_date, profit_tax_date
  first_release_<y>.parquet   for y = 2021, 2023 and 2024: firm, activity, total_revenue, gross_profit, gross_loss, employees,
                         the statements of year y as first published, which are the accounts available at the forecast
                         dates of 2023, 2025 and 2026
  answers.parquet        optional: firm, year, p_haiku, p_sol, p_qwen, p_gptoss, p_nemotron, the probabilities returned
                         by the language models (FS_OwnerPrompt builds the prompts)
and receives tasks_<s>.parquet, frame_<t>.parquet, panel_<t>.parquet, history_<t>.npz and settings.json in the layout
that reproduce.py states. The tables hold data on individual firms and stay with the user.

The order of the firms in the frame follows a sort by revenue in which firms with equal revenue keep no fixed order
across versions of numpy; the revenue projection of the historical forecasts draws by position, so the last decimals of
those forecasts can differ between machines."""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import valuation as V  # noqa: E402

C = json.loads((HERE / "consts.json").read_text())
CEILING = {int(k): v for k, v in C["CEILING"].items()}; FACTOR = C["FACTOR"]
ACCESS = {**{y: CEILING[y + 1] for y in range(2014, 2026)}, 2022: 1_000_000}   # ceiling tested on the revenue of the year, for the regime of the next
EMPLOYEE_RULE_FROM = 2023; TURNOVER_BASE_FROM = 2026; PARTIAL = 2021; OUTLIER_LEI = 1e11
RELEASE = ("UU", "IR", "BL_BS_SL"); FIRST_RELEASE = {2023: 2021, 2025: 2023, 2026: 2024}
SEED_ID = 20261206; SEED_DRAW = [20261206, 3200, 1]
DESIGN = dict(size=12800, first=3200, certain=50, minimum=30)   # firms a year; size of the first allocation; firms taken with certainty; least per stratum
FIELDS = ["prior", "employees", "sector", "position", "stake_tier"]


class Data:
    """The two tables, with the accounts of each year in the order used throughout."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.s = pd.read_parquet(self.folder / "statements.parquet"); self.r = pd.read_parquet(self.folder / "register.parquet")
        assert not self.s.duplicated(["firm", "year"]).any() and not self.r.duplicated(["firm", "year"]).any()
        self.s = self.s.sort_values(["firm", "year"]).reset_index(drop=True)
        self.by = {y: g for y, g in self.s.groupby("year")}; self._reg = {}

    def accounts(self, y, ordered=True):
        """Accounts of year y; ordered by revenue, largest first, as the frame lists the firms."""
        d = self.by[y]
        return d.sort_values("total_revenue", ascending=False) if ordered else d

    def snapshot(self, y):
        return self.r[self.r.year == y].set_index("firm")

    def from_accounts(self, y):
        """Regime read from the tax booked in the accounts of y: between 0.75% and 3.25% of revenue, microenterprise;
        between 10% and 17% of gross profit, profit tax."""
        p = self.accounts(y).set_index("firm"); z = lambda c: p[c].fillna(0)
        tax = (z("gross_profit") - z("gross_loss")) - (z("net_profit") - z("net_loss"))
        on_revenue = (tax / p.total_revenue.where(p.total_revenue > 0)).between(.0075, .0325)
        on_profit = tax / p.gross_profit.where(p.gross_profit > 0)
        out = pd.Series(np.nan, index=p.index)
        out[on_revenue & ~on_profit.between(.14, .18)] = 1.; out[on_profit.between(.10, .17) & ~on_revenue] = 0.
        return out.dropna()

    def registered(self, y):
        """Registration as a microenterprise in year y, 1 or 0, for the firms where it is known. 2018 to 2020 and 2022
        to 2026: the register of that year, for the firms with accounts of y-1. 2021: the same, from the partial
        register of 2021 (firms listed under one of the two taxes). 2016 and 2017, before the first register: the date
        from which the tax in force runs in the register of 2018 (on or before 15 June of y), then the tax booked in
        the accounts of y, for the firms with accounts of y; a firm that neither source classifies is not in the frame."""
        if y in self._reg: return self._reg[y]
        if y <= 2017:
            n = self.snapshot(2018); n = n[(n.micro_tax == 1) | (n.profit_tax == 1)]; cut = pd.Timestamp(f"{y}-06-15")
            date = pd.Series(np.nan, index=n.index)
            date[(n.micro_tax == 1) & (n.micro_tax_date <= cut)] = 1; date[(n.profit_tax == 1) & (n.profit_tax_date <= cut)] = 0
            out = pd.Series(np.nan, index=np.sort(self.accounts(y, False).firm.to_numpy()))
            for source in (date.dropna(), self.from_accounts(y)):
                left = out.index[out.isna() & out.index.isin(source.index)]; out[left] = source.reindex(left).to_numpy()
            out = out.dropna()
        else:
            n = self.snapshot(y)
            if y == PARTIAL: n = n[(n.micro_tax == 1) | (n.profit_tax == 1)]
            firms = self.accounts(y - 1, False).firm.to_numpy(); firms = firms[np.isin(firms, n.index)]
            out = (n.micro_tax.reindex(firms) == 1).astype(float)
        self._reg[y] = out
        return out


def regime_taxes(t, d):
    """Tax of each firm on its accounts under the rules of t, as a microenterprise and as a profit taxpayer, and whether
    its revenue passes the test of access. The difference is the valuation of FS_Valuation without the condition on
    reported items."""
    fx = d.eur_ron.to_numpy(); base_name = V.tax_base(t)
    base = np.clip(d[base_name].fillna(0).to_numpy(), 0, None); profit = np.clip((d.gross_profit.fillna(0) - d.gross_loss.fillna(0)).to_numpy(), 0, None)
    emp = d.employees.fillna(0).to_numpy(); activity = d.activity_rev2.astype(str).str[:4].to_numpy(); rev = base / fx
    low = V.micro_rate(t, emp, np.zeros(rev.shape), activity); high = V.micro_rate(t, emp, rev, activity)
    s_rate = np.where(high > low, V.before_quarter(rev, V.RATE_THRESHOLD[t]), 1.0) if t in V.RATE_THRESHOLD else 1.0
    s_micro = V.before_quarter(rev, CEILING[t])
    micro = (np.minimum(s_rate, s_micro) * low + np.clip(s_micro - s_rate, 0, None) * high) * base
    as_micro = micro + V.PROFIT_TAX * (1 - s_micro) * profit; as_profit = V.PROFIT_TAX * profit
    under = (d[base_name] / d.eur_ron).fillna(0).to_numpy() < ACCESS[t - 1]
    return as_micro, as_profit, under


def frame(D, t):
    """Sampling frame of year t: the firms with accounts of t-1 and a known registration in t, in the order of the
    accounts, with the registration of t-1, the difference in tax between the two regimes on the accounts of t-1 and a
    number of the year drawn at random."""
    d = D.accounts(t - 1); z = lambda c: d[c].fillna(0)
    booked = np.clip((z("gross_profit") - z("gross_loss")) - (z("net_profit") - z("net_loss")), 0, None)
    known = D.registered(t); d = d[(booked <= OUTLIER_LEI).to_numpy() & d.firm.isin(known.index).to_numpy()].reset_index(drop=True)
    prior = D.registered(t - 1) if t in (2017, 2018, 2022) else D.snapshot(t - 1).micro_tax.astype(float)
    as_micro, as_profit, under = regime_taxes(t, d)
    two = D.accounts(t - 2, False).set_index("firm").reindex(d.firm.to_numpy())
    f = pd.DataFrame(dict(firm=d.firm.to_numpy(), prior=prior.reindex(d.firm.to_numpy()).to_numpy(float), registered=known.reindex(d.firm.to_numpy()).to_numpy(float),
                          revenue_eur_t2=(two.total_revenue / two.eur_ron).to_numpy(float), employees_t2=two.employees.fillna(0).where(two.eur_ron.notna()).to_numpy(float),
                          stake=np.where(under, as_micro - as_profit, 0.), revenue_eur=(d.total_revenue / d.eur_ron).to_numpy(float), turnover_eur=(d.turnover / d.eur_ron).to_numpy(float),
                          employees=d.employees.fillna(0).to_numpy(float), division=d.activity_rev2.str[:2].to_numpy()))
    f["id"] = np.random.default_rng(SEED_ID + t).permutation(len(f)) + 1
    return f


def strata(t, f, certain):
    """Design strata: registration of t-1, employees, sector, position against the ceiling and size of the difference in
    tax. The fifty largest differences form a stratum taken whole, numbered -1."""
    d = f.sort_values("id").reset_index(drop=True); div = pd.to_numeric(d.division, errors="coerce")
    d["prior"] = np.where(d.prior == 1, "micro", np.where(d.prior == 0, "profit", "unknown"))
    d["sector"] = np.select([div.between(1, 39), div.between(41, 43), div.between(45, 47), div.between(49, 56), div.between(58, 75), div.notna()],
                            ["production", "construction", "trade", "transport_hospitality", "business_services", "other"], default="missing")
    d["employees"] = np.where(d.employees > 0, "positive", "zero")
    ratio = (d.turnover_eur if t >= TURNOVER_BASE_FROM else d.revenue_eur) / ACCESS[t - 1]
    d["position"] = np.select([ratio.isna(), ratio.lt(.8), ratio.le(1.2)], ["missing", "below_80pct", "near_ceiling"], default="over_120pct")
    d["abs_stake"] = np.round(d.stake).abs(); p90, p99 = d.loc[d.abs_stake.gt(0), "abs_stake"].quantile([.9, .99])
    d["stake_tier"] = np.select([d.abs_stake.eq(0), d.abs_stake.le(p90), d.abs_stake.le(p99)], ["zero", "positive_to_p90", "p90_to_p99"], default="above_p99")
    d["stratum"] = d.groupby(FIELDS, sort=True, observed=True).ngroup()
    d.loc[d.nlargest(certain, "abs_stake", keep="first").index, "stratum"] = -1
    return d


def allocation(cells, size, first, certain, minimum):
    """Firms drawn per stratum, with the design of the paper. First 3,150: two per stratum, then by a priority of 0.8 times the share of firms plus 0.2
    times the share of the absolute difference in tax, with largest remainders. Then to 12,750: at least thirty per
    stratum, the rest in proportion to the first allocation."""
    N = cells.size_h.to_numpy(); a = np.minimum(N, 2); target = first - certain
    priority = (.8 * N / N.sum() + .2 * cells.exposure / cells.exposure.sum()).to_numpy()

    def fill(a, weight, target):
        while target > a.sum():
            gap = int(target - a.sum()); score = weight * (a < N); quota = gap * score / score.sum()
            extra = np.minimum(N - a, np.floor(quota).astype(int))
            if not extra.any():
                open_ = np.flatnonzero(a < N); extra[open_[np.argsort(-quota[open_], kind="stable")][:gap]] = 1
            a = a + extra
        return a
    base = fill(a, priority, target)
    return fill(np.maximum(base, np.minimum(minimum, N)), base, size - certain)


def as_stored(x):
    """The weights of the paper were stored as text and read back, which moves the sixteenth digit of some of them. The same
    is done here: gradient boosting is sensitive to that digit."""
    return pd.read_csv(io.StringIO(pd.DataFrame(dict(x=np.asarray(x, float))).to_csv(index=False))).x.to_numpy()


def draw(D, years=range(2017, 2027), size=12800, first=3200, certain=50, minimum=30):
    """Coordinated draw: every firm receives one random number when it first enters a frame and keeps it; each year the
    firms with the smallest numbers of each stratum are drawn. Returns the frame and the sample of each year."""
    rng = np.random.default_rng(np.random.SeedSequence(SEED_DRAW)); number = pd.Series(dtype="float64"); frames, samples = {}, {}
    for t in years:
        f = frame(D, t); d = strata(t, f, certain); rest = d[d.stratum.ne(-1)]
        cells = rest.groupby("stratum", sort=True).agg(size_h=("id", "size"), exposure=("abs_stake", "sum")); cells["sample_h"] = allocation(cells, size, first, certain, minimum)
        cells.loc[-1, ["size_h", "sample_h"]] = [certain, certain]
        new = pd.Index(d.firm).difference(number.index); number = pd.concat([number, pd.Series(rng.random(len(new)), index=new)])
        d["number"] = d.firm.map(number); o = d.sort_values(["stratum", "number"])
        s = o.loc[o.groupby("stratum").cumcount().lt(o.stratum.map(cells.sample_h))].sort_values("id").copy()
        s["population"] = s.stratum.map(cells.size_h).astype(int); s["weight"] = as_stored(1 / (s.stratum.map(cells.sample_h).astype(int) / s.population))
        assert len(s) == size and s.firm.is_unique and np.isclose(s.weight.sum(), len(d))
        frames[t], samples[t] = f, s.reset_index(drop=True); print("drawn", t, len(f), flush=True)
    return frames, samples


def shown(D, t, firms):
    """Accounts of t-2 shown to the AI owner, from the statements as published; for 2023, 2025 and 2026 from the first release
    of the statements of t-2. Amounts in the unit of the prompt, to three significant figures."""
    if t in FIRST_RELEASE:
        b = pd.read_parquet(D.folder / f"first_release_{FIRST_RELEASE[t]}.parquet").drop_duplicates("firm", keep=False).set_index("firm").reindex(firms)
        b["eur_ron"] = np.where(b.notna().any(axis=1), D.accounts(t - 2, False).eur_ron.iloc[0], np.nan)
    else:
        b = D.accounts(t - 2, False); b = b[b.filer_type.isin(RELEASE)].set_index("firm").reindex(firms)
    ok = b.eur_ron.notna() & (b.eur_ron > 0); unit = lambda x: np.array([float(f"{v:.3g}") if k and v == v else np.nan for v, k in zip(x / b.eur_ron * FACTOR, ok)])
    act = pd.to_numeric(b.activity, errors="coerce")
    return dict(activity=[str(int(a)) if a == a else "" for a in act], revenue_kora=unit(b.total_revenue), profit_kora=unit(b.gross_profit - b.gross_loss), employees_shown=np.floor(b.employees).to_numpy(float))


def history(D, t, firms):
    """For each sampled firm and each year from 2016 to t-1: turnover, gross margin, employees, registration and whether
    it filed accounts."""
    out = []
    for y in range(2016, t):
        b = D.accounts(y, False).set_index("firm").reindex(firms)
        gross = (b.gross_profit.fillna(0) - b.gross_loss.fillna(0)).where(b.gross_profit.notna() | b.gross_loss.notna())
        margin = (gross / b.total_revenue.replace(0, np.nan)).clip(-10, 10)
        out.append(np.column_stack([b.turnover, margin, b.employees, D.registered(y).reindex(firms), b.eur_ron.notna().astype(float).where(b.eur_ron.notna())]).astype("float32"))
    return np.stack(out, axis=1)


def run(folder, out, **design):
    D = Data(folder); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    allfirms = np.unique(D.s.firm.to_numpy()); code = lambda c: np.searchsorted(allfirms, np.asarray(c))
    for s in range(2016, 2026):   # outcomes of year s for the firms with accounts of s-1: filed, and revenue in lei
        a = D.accounts(s - 1, False); now = D.accounts(s, False).set_index("firm").reindex(a.firm.to_numpy())
        pd.DataFrame(dict(frame_key=code(a.firm), revenue_eur=(a.total_revenue / a.eur_ron).to_numpy(float), employees=a.employees.fillna(0).to_numpy(float), filed=now.eur_ron.notna().to_numpy(float),
                          revenue_lei=(now.total_revenue / now.eur_ron * now.eur_ron).to_numpy(float))).to_parquet(out / f"tasks_{s}.parquet", index=False)
    frames, samples = draw(D, **{**DESIGN, **design})
    for t, f in frames.items():
        pd.DataFrame(dict(frame_key=code(f.firm), prior=f.prior, registered=f.registered, revenue_eur_t2=f.revenue_eur_t2, employees_t2=f.employees_t2)).to_parquet(out / f"frame_{t}.parquet", index=False)
    test = [t for t in samples if t >= 2018]; panel = np.unique(np.concatenate([samples[t].firm.to_numpy() for t in test]))
    (out / "settings.json").write_text(json.dumps({"multiplier_columns": int(len(np.unique(np.concatenate([samples[t].id.to_numpy() for t in test]))))}))
    ans = pd.read_parquet(D.folder / "answers.parquet") if (D.folder / "answers.parquet").exists() else None
    for t, s in samples.items():
        firms = s.firm.to_numpy(); np.savez_compressed(out / f"history_{t}.npz", history=history(D, t, firms), registered=s.registered.to_numpy(), weight=s.weight.to_numpy())
        if t < 2018: continue
        a = D.accounts(t - 1, False).set_index("firm").reindex(firms)
        d = pd.DataFrame(dict(key=np.searchsorted(panel, firms), frame_key=code(firms), stratum=s.stratum, population=s.population, weight=s.weight, registered=s.registered, prior=f_prior(frames[t], firms),
                              base_lei=a[V.tax_base(t)].to_numpy(float), gross_profit_lei=a.gross_profit.to_numpy(float), gross_loss_lei=a.gross_loss.to_numpy(float), employees_t1=a.employees.to_numpy(float),
                              activity_t1=a.activity_rev2.astype(str).str[:4].to_numpy(), **shown(D, t, firms)))
        for k in ("haiku", "sol", "qwen", "gptoss", "nemotron"):
            d["p_" + k] = np.nan if ans is None else ans[ans.year == t].set_index("firm")["p_" + k].reindex(firms).to_numpy()
        d.to_parquet(out / f"panel_{t}.parquet", index=False)
    print("written to", out)


def f_prior(f, firms):
    return f.set_index("firm").prior.reindex(firms).to_numpy(float)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("folder"); a.add_argument("--out", default=None); a = a.parse_args()
    run(a.folder, a.out or a.folder)
