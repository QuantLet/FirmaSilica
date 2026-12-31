"""Tax engine: the rules of 2014–2026 as one parameter set per year, applied to every filer with no behaviour.

Module B of the "Economy in Silico" grant concept (DECISIONS_LOG 3 Nov 2026). A reform is a modified parameter set:
    r = reform(2026, ceiling=250_000, vat=0.19)
    cost(r, data_year=2025)            # static costing on the statements of 2025

Corporate taxes follow impact.tax (micro rate until the quarter revenue passes the rate threshold or the ceiling,
profit tax after; profit tax 16% on gross profit; dividend tax on after-tax profit at full payout) with every rule a
parameter, plus the minimum turnover tax of large firms (IMCA, Law 296/2023: 1% of total revenue for profit-tax payers
with turnover above EUR 50 mn, if higher than profit tax; 0.5% in 2026; the deductions from its base are not observed).
Losses carried forward (loss_pools): accounting gross losses of profit-tax years, 7 years, FIFO, up to 70% of taxable
profit from 2024 (DECISIONS_LOG 3 Nov 2026).
VAT is a PROXY, reported apart: the statements have no purchases or wages, so the base is the gross result plus
employees × the sector's average gross monthly earnings × 12 (INS/Eurostat, last year available), taxed at the
standard rate for VAT-registered firms (ANAF registration from 2018; turnover above the threshold before). Exports,
reduced rates, exempt activities and employer contributions are ignored.
Sources of the parameters: firmsim.legal, clones/rules.py (verified as noted there) and
date_firmsim/macro/parallel_policies.csv (VAT rates, IMCA).

Usage: python -m firmsim.tax_engine   → date_firmsim/results/tax_engine/{check,scenarios,eurostat}.csv (aggregates)
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from firmsim.clones import rules
from firmsim.clones.common import DATA, FX
from firmsim.clones.impact import before_quarter
from firmsim.clones.tasks import PARTIAL_SNAPSHOTS
from firmsim.legal import CEILING, ELIGIBILITY_TEST, RATE_THRESHOLD, VAT_THRESHOLD_LEI

OUT = DATA / "results" / "tax_engine"
YEARS = range(2014, 2027)
VAT_RATE = {2014: .24, 2015: .24, 2016: .20, **{y: .19 for y in range(2017, 2025)},
            2025: (7 * .19 + 5 * .21) / 12, 2026: .21}                 # 21% from 1 Aug 2025 (Law 141/2025)
IMCA = {2024: .01, 2025: .01, 2026: .005}                              # Law 296/2023; OUG 89/2025
IMCA_TURNOVER_EUR = 50_000_000
OUTLIER_LEI = 1e11                                # booked tax above 100 bn lei = data error (one firm, 2020)


@dataclass(frozen=True)
class Rules:
    year: int
    ceiling: float                        # EUR; in-year test and eligibility test on revenue of the previous year
    micro_low: float                      # micro rate (with employees where emp_rates is set)
    micro_high: float                     # rate above rate_threshold or for high_caen activities
    rate_threshold: float = np.inf        # EUR
    high_caen: frozenset = frozenset()
    emp_rates: tuple = ()                 # ((min employees, rate), ...) highest first; 2016–2022 schedules
    employee_rule: bool = False           # >= 1 employee required for the micro regime
    optional: bool = False                # eligible firms may opt for profit tax
    micro_base: str = "total_revenue"     # "turnover" from 2026 (OUG 8/2026)
    profit_tax: float = rules.PROFIT_TAX
    dividend_tax: float = 0.0
    imca: float = 0.0
    vat: float = 0.19
    vat_threshold_lei: float = 300_000
    note: str = field(default="", compare=False)


def rules_of(t):
    """The law of fiscal year t as a parameter set."""
    if t <= 2015:
        sched = dict(micro_low=.03, micro_high=.03)
    elif t == 2016:
        sched = dict(micro_low=.03, micro_high=.03, emp_rates=((2, .01), (1, .02), (0, .03)))
    elif t <= 2022:
        sched = dict(micro_low=.03, micro_high=.03, emp_rates=((1, .01), (0, .03)))
    elif t in RATE_THRESHOLD:
        sched = dict(micro_low=.01, micro_high=.03, rate_threshold=RATE_THRESHOLD[t], high_caen=frozenset(rules.CAEN_3PCT))
    else:
        sched = dict(micro_low=.01, micro_high=.01)
    return Rules(year=t, ceiling=CEILING[t], employee_rule=t >= rules.EMPLOYEE_RULE_FROM, optional=t >= 2023,
                 micro_base="turnover" if t >= 2026 else "total_revenue", dividend_tax=rules.DIVIDEND_TAX[t],
                 imca=IMCA.get(t, 0.0), vat=VAT_RATE[t], vat_threshold_lei=max(VAT_THRESHOLD_LEI.get(t, [395_000] if t >= 2026 else [300_000])),
                 note=f"law of {t}", **sched)


def reform(t, note="", **changes):
    """The law of t with some parameters changed, e.g. reform(2026, ceiling=250_000)."""
    return replace(rules_of(t), note=note or ", ".join(f"{k}={v}" for k, v in changes.items()), **changes)


def micro_rate(r, emp, rev, caen4):
    """Micro rate of each firm (arrays; rev in EUR) under the parameter set r."""
    emp, rev = np.asarray(emp, float), np.asarray(rev, float)
    if r.emp_rates:
        return np.select([emp >= k for k, _ in r.emp_rates], [v for _, v in r.emp_rates], r.emp_rates[-1][1])
    high = (rev > r.rate_threshold) | np.isin(np.asarray(caen4, str), list(r.high_caen))
    return np.where(high, r.micro_high, r.micro_low)


def check_rates():
    """micro_rate(rules_of(t)) equals clones.rules.micro_rate on a grid of employees, revenue and activities."""
    emp, rev, caen = np.meshgrid([0, 1, 2, 5], [0, 30_000, 59_999, 60_000, 60_001, 200_000, 2e6], ["6201", "4711", "nan"])
    emp, rev, caen = emp.ravel(), rev.ravel(), caen.ravel()
    return {t: bool(np.allclose(micro_rate(rules_of(t), emp, rev, caen), rules.micro_rate(t, emp, rev, caen)))
            for t in YEARS}


def corporate(r, micro, base_lei, rev_lei, profit_lei, emp, caen4, turnover_eur, fx, losses=0.0):
    """Corporate-level tax (lei), split by instrument; fx = EUR/RON of the previous year-end (in-year tests);
    losses = fiscal losses available for carry-forward at the start of the year (lei)."""
    rev_eur = np.clip(rev_lei, 0, None) / fx
    base = np.clip(base_lei, 0, None)
    p = np.clip(profit_lei, 0, None)
    lo = micro_rate(r, emp, np.zeros(rev_eur.shape), caen4)
    hi = micro_rate(r, emp, rev_eur, caen4)
    s_rate = np.where(hi > lo, before_quarter(rev_eur, r.rate_threshold), 1.0) if np.isfinite(r.rate_threshold) else 1.0
    s_micro = before_quarter(rev_eur, r.ceiling) if np.isfinite(r.ceiling) else 1.0
    rate = np.minimum(s_rate, s_micro) * lo + np.clip(s_micro - s_rate, 0, None) * hi
    micro_tax = np.where(micro, rate * base, 0.0)
    taxable = np.where(micro, (1 - s_micro) * p, p)
    losses = np.where(micro, 0.0, np.clip(losses, 0, None))     # micro years neither add nor use losses
    taxable = taxable - np.minimum(losses, loss_cap(r.year) * taxable)
    profit_tax = r.profit_tax * taxable
    imca = np.where(~micro & (turnover_eur > IMCA_TURNOVER_EUR),
                    np.clip(r.imca * np.clip(rev_lei, 0, None) - profit_tax, 0, None), 0.0)
    div = r.dividend_tax * np.clip(p - micro_tax - profit_tax - imca, 0, None)
    return dict(micro_tax=micro_tax, profit_tax=profit_tax, imca=imca, dividend_tax=div)


LOSS_YEARS = 7                                        # Fiscal Code art. 31 (Law 227/2015; Law 571/2003 alike)


def loss_cap(t):
    """Share of taxable profit that losses carried forward may offset: 70% from 2024 (Law 296/2023)."""
    return 0.7 if t >= 2024 else 1.0


_POOLS = {}


def loss_pools(last):
    """Fiscal losses available at the start of each year 2015..last+1, per firm (lei), by replaying 2014..last:
    the gross loss of a year under profit tax is a new vintage; profit-tax years use the oldest vintages first, up to
    loss_cap of taxable profit; vintages expire after LOSS_YEARS; micro years neither add nor use (pool ages).
    Fiscal losses are proxied by accounting losses; history starts in 2014, so early pools are lower bounds."""
    if last in _POOLS:
        return _POOLS[last]
    pools, vint = {}, pd.DataFrame(columns=range(LOSS_YEARS), dtype=float)      # column k = vintage of age k+1
    for y in range(2014, last + 1):
        pools[y] = vint.sum(axis=1)
        r, d = rules_of(y), firms(y)
        prof = ~regime(r, d, y, observed=True)
        v = vint.reindex(d.cui[prof]).fillna(0.0)
        use_left = loss_cap(y) * np.clip(d.gross_result[prof].to_numpy(), 0, None)
        for k in reversed(range(LOSS_YEARS)):                               # oldest first
            take = np.minimum(v[k].to_numpy(), use_left)
            v[k] = v[k].to_numpy() - take
            use_left = use_left - take
        both = v.index.intersection(vint.index)                              # firms not filing keep their pool
        vint.loc[both] = v.loc[both].to_numpy()
        new = pd.Series(np.clip(-d.gross_result[prof].to_numpy(), 0, None), index=d.cui[prof].to_numpy())
        vint = vint.shift(1, axis=1)                                         # age one year; oldest drops out
        vint = vint.reindex(vint.index.union(new.index)).fillna(0.0)
        vint[0] = new.reindex(vint.index).fillna(0.0).to_numpy()
        vint = vint[vint.sum(axis=1) > 0]
    pools[last + 1] = vint.sum(axis=1)
    _POOLS[last] = pools
    return pools


SECTIONS = [(3, "A"), (9, "B"), (33, "C"), (35, "D"), (39, "E"), (43, "F"), (47, "G"), (53, "H"), (56, "I"), (63, "J"),
            (66, "K"), (68, "L"), (75, "M"), (82, "N"), (84, "O"), (85, "P"), (88, "Q"), (93, "R"), (96, "S"), (99, "T")]


def section(caen):
    """NACE Rev. 2 section of a 4-digit CAEN code (division ranges)."""
    div = pd.to_numeric(pd.Series(caen, dtype=str).str[:2], errors="coerce").to_numpy()
    out = np.full(div.shape, None, object)
    for hi, s in reversed(SECTIONS):
        out[div <= hi] = s
    return np.where(np.isnan(div), None, out)


def firms(year):
    """Filers of `year` with what the engine needs; regime and VAT registration from the ANAF snapshot of `year`."""
    cols = ["cui", "caen_rev2", "turnover", "total_revenue", "gross_profit", "gross_loss", "net_profit", "net_loss",
            "employees", "eur_ron"]
    d = (pd.read_parquet(DATA / "panel" / "firm_panel.parquet", columns=cols, filters=[("year", "==", year)])
         .sort_values("total_revenue", ascending=False).drop_duplicates("cui"))
    if year not in PARTIAL_SNAPSHOTS:
        a = pd.read_parquet(DATA / "anaf" / "fiscal_vector.parquet", columns=["cui", "snapshot_year", "micro_tax", "vat"],
                            filters=[("snapshot_year", "==", year)]).drop_duplicates("cui")
        d = d.merge(a[["cui", "micro_tax", "vat"]], on="cui", how="left")
    else:
        d["micro_tax"], d["vat"] = np.nan, np.nan
    # VAT registration at 31 Dec from the ANAF web service where no snapshot gives it (2014-2017, 2021; anaf_vat_api)
    h = DATA / "anaf" / "vat_history.parquet"
    if h.exists() and d.vat.isna().any():
        v = pd.read_parquet(h, columns=["cui", "year", "vat_31dec"], filters=[("year", "==", year)])
        d["vat"] = d.vat.fillna(d.cui.map(v.drop_duplicates("cui").set_index("cui").vat_31dec))
    prev = pd.read_parquet(DATA / "panel" / "firm_panel.parquet", columns=["cui", "total_revenue", "turnover", "employees", "eur_ron"],
                           filters=[("year", "==", year - 1)]).sort_values("total_revenue", ascending=False).drop_duplicates("cui")
    prev["rev_eur_tm1"] = prev.total_revenue / prev.eur_ron
    prev["turnover_eur_tm1"] = prev.turnover / prev.eur_ron
    d = d.merge(prev[["cui", "rev_eur_tm1", "turnover_eur_tm1", "employees"]].rename(columns={"employees": "emp_tm1"}),
                on="cui", how="left")
    d["gross_result"] = d.gross_profit.fillna(0) - d.gross_loss.fillna(0)
    d["booked"] = np.clip(d.gross_result - (d.net_profit.fillna(0) - d.net_loss.fillna(0)), 0, None)
    d["caen4"] = d.caen_rev2.astype(str).str[:4]
    d["section"] = section(d.caen_rev2)
    return d[d.booked <= OUTLIER_LEI]


def regime(r, d, data_year, observed):
    """Micro regime under r: the observed regime where `observed` and known, else eligibility from the year before
    r.year (revenue below the ceiling, employee rule): the year before data_year when r.year == data_year, data_year
    itself when r is costed on the previous year's statements (as impact.static). Where the regime is optional,
    eligible firms keep the regime observed in data_year."""
    same = r.year == data_year
    own = d.total_revenue / d.eur_ron
    rev = (d.rev_eur_tm1.fillna(own) if same else own).fillna(0).to_numpy()
    emp = (d.emp_tm1 if same else d.employees).fillna(0).to_numpy()
    # the status test of r.year is set by the law of r.year - 1's year-end; it differs from the ceiling once
    # (2022 revenue tested against EUR 1M for 2023 status, Law 370/2022): applies to the law of t, not to reforms
    test = ELIGIBILITY_TEST.get(r.year - 1, r.ceiling) if r == rules_of(r.year) else r.ceiling
    elig = rev < test
    if r.employee_rule:
        elig &= emp >= 1
    obs = d.micro_tax.to_numpy(float)
    if observed:
        return np.where(np.isnan(obs), elig, obs == 1)
    return elig & ((not r.optional) | (np.nan_to_num(obs, nan=1) == 1))


def vat_proxy(r, d, wages):
    """VAT proxy (lei): standard rate × (gross result + employees × sector gross monthly earnings × 12), >= 0."""
    w = d.section.map(wages).astype(float).fillna(np.nanmedian(list(wages.values())))
    base = np.clip(d.gross_result + d.employees.fillna(0) * w * 12, 0, None)
    reg = d.vat.to_numpy(float)
    reg = np.where(np.isnan(reg), d.turnover.fillna(0) > r.vat_threshold_lei, reg == 1)
    return np.where(reg, r.vat * base, 0.0)


def sector_wages(year):
    m = pd.read_csv(DATA / "macro" / "macro_sector_annual.csv")
    m = m[m.variable == "avg_gross_monthly_earnings"]
    y = min(year, int(m.year.max()))
    return m[m.year == y].set_index("nace_section").value.to_dict()


def firm_taxes(r, data_year, observed=False, with_losses=True, d=None):
    """Per-firm statements of data_year with the tax of each instrument under r (lei; in memory only, never written)."""
    d = firms(data_year) if d is None else d.copy()
    micro = regime(r, d, data_year, observed)
    base = d[r.micro_base].fillna(0).to_numpy()
    same = r.year == data_year
    turnover_eur = (d.turnover_eur_tm1 if same else d.turnover / d.eur_ron).fillna(0).to_numpy()
    fx = FX[r.year - 1] if r.year - 1 in FX.index else FX[data_year]
    pool = loss_pools(2025)[data_year if same else data_year + 1]
    losses = d.cui.map(pool).fillna(0).to_numpy() if with_losses else 0.0
    tx = corporate(r, micro, base, d.total_revenue.fillna(0).to_numpy(), d.gross_result.to_numpy(),
                   d.employees.fillna(0).to_numpy(), d.caen4.to_numpy(), turnover_eur, fx, losses)
    for k, v in tx.items():
        d[k] = v
    d["micro"] = micro
    d["corp"] = d.micro_tax + d.profit_tax
    return d


def cost(r, data_year, observed=False, with_losses=True):
    """Static receipts (lei, by instrument) of the parameter set r on the statements of data_year."""
    d = firms(data_year)
    micro = regime(r, d, data_year, observed)
    base = d[r.micro_base].fillna(0).to_numpy()
    same = r.year == data_year                   # IMCA: turnover of the year before r.year
    turnover_eur = (d.turnover_eur_tm1 if same else d.turnover / d.eur_ron).fillna(0).to_numpy()
    fx = FX[r.year - 1] if r.year - 1 in FX.index else FX[data_year]
    # pool at the start of r.year: data_year's own when r.year == data_year, else after data_year's use
    pool = loss_pools(2025)[data_year if same else data_year + 1]
    losses = d.cui.map(pool).fillna(0).to_numpy() if with_losses else 0.0
    tx = corporate(r, micro, base, d.total_revenue.fillna(0).to_numpy(), d.gross_result.to_numpy(),
                   d.employees.fillna(0).to_numpy(), d.caen4.to_numpy(), turnover_eur, fx, losses)
    tx["vat_proxy"] = vat_proxy(r, d, sector_wages(data_year))
    out = {k: v.sum() / 1e9 for k, v in tx.items()}
    corp = tx["micro_tax"] + tx["profit_tax"]          # IMCA apart: rough, base deductions not observed (DECISIONS_LOG)
    return dict(rules=r.note, data_year=data_year, firms=len(d), micro_firms=int(micro.sum()),
                loss_pool_bn=np.sum(losses) / 1e9,
                corp_bn=corp.sum() / 1e9, **{k + "_bn": v for k, v in out.items()},
                booked_bn=d.booked.sum() / 1e9)


def check(years=range(2016, 2026)):
    """G1: law of t on the statements of t, observed regime, against the corporate tax booked in the statements;
    without and with losses carried forward."""
    c = pd.concat([pd.DataFrame([cost(rules_of(t), t, observed=True, with_losses=w) for t in years]).assign(losses=w)
                   for w in (False, True)], ignore_index=True)
    c["gap_pct"] = 100 * (c.corp_bn / c.booked_bn - 1)
    return c


def scenario_rules():
    """The six scenarios of the v0.1 prototype as parameter sets for 2026; the law of 2026 first."""
    big = 1e12
    return [rules_of(2026),
         replace(rules_of(2025), year=2026, vat=.19, note="2025 rules, VAT 19%"),
         replace(rules_of(2024), year=2026, note="2024 rules, VAT 19%"),
         reform(2026, vat=.23, note="VAT 23%"),
         reform(2026, ceiling=0, note="no micro regime"),
         reform(2026, ceiling=big, micro_low=.02, micro_high=.02, employee_rule=False, optional=False, imca=0.0,
                note="2% turnover tax for all")]


def scenarios(data_year=2025):
    """The scenarios of scenario_rules, statically, on the statements of data_year, against the law of 2026."""
    c = pd.DataFrame([cost(r, data_year) for r in scenario_rules()])
    for k in ("corp_bn", "vat_proxy_bn"):
        c[k.replace("_bn", "_vs_2026_pct")] = 100 * (c[k] / c[k].iloc[0] - 1)
    return c


def eurostat():
    """Taxes on the income or profits of corporations (D51B_C2) and VAT (D211), general government, mn lei;
    for comparison only."""
    from firmsim.macro import eurostat as es
    e = es("gov_10a_taxag", geo="RO", unit="MIO_NAC", sector="S13", na_item=["D51B_C2", "D211"])
    return e[["na_item", "time", "value"]].pivot(index="time", columns="na_item", values="value")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("rate schedule equals rules.micro_rate:", check_rates(), flush=True)
    pd.set_option("display.width", 220)
    c = check()
    c.to_csv(OUT / "check.csv", index=False)
    print(c.round(3).to_string(index=False), flush=True)
    s = scenarios()
    s.to_csv(OUT / "scenarios.csv", index=False)
    print(s.round(3).to_string(index=False), flush=True)
    try:
        e = eurostat()
        e.to_csv(OUT / "eurostat.csv")
        print(e.to_string(), flush=True)
    except Exception as ex:                       # network; the check does not depend on it
        print("eurostat:", ex)
