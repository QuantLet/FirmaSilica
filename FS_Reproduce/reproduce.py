"""Redoes the aggregate results of the paper from firm-level data and compares them with the published files.

usage: python reproduce.py FOLDER [--replicates 3000] [--draws 10000] [--no-compare]

FOLDER holds the firm-level tables below, as .parquet or .csv, with the rows of each table in a fixed order (the draws of the
revenue projection and of the reassignment follow the order of the rows). The data describe individual firms and are not
distributed with the code; the README of the repository names their public sources.

tasks_<s>, s = 2016 to 2025, every firm with accounts for s-1:
    frame_key          code of the firm, the same in every table
    revenue_eur        revenue of s-1 in euro
    employees          employees of s-1
    filed              1 if the firm filed accounts for s
    revenue_lei        revenue of s in lei, missing if not filed
frame_<t>, t = 2017 to 2026, every firm of the sampling frame of year t:
    frame_key, prior (regime of t-1 in the register: 1 microenterprise, 0 profit tax, missing if unknown),
    registered (regime of year t), revenue_eur_t2 and employees_t2 (accounts of t-2, missing if not reported)
panel_<t>, t = 2018 to 2026, the sampled firms:
    key                column of the firm in the matrix of multipliers, the same in every year
    frame_key, stratum, population (firms of the frame in the stratum), weight, registered, prior
    base_lei, gross_profit_lei, gross_loss_lei, employees_t1, activity_t1     accounts of t-1, for the valuation
    activity, revenue_kora, profit_kora, employees_shown                      facts shown to the AI owner, accounts of t-2
    p_haiku, p_sol, p_qwen, p_gptoss, p_nemotron                              probability answered by each model
history_<t>.npz, t = 2017 to 2026, the sampled firms in the order of panel_<t> (for 2017 the firms used only for fitting):
    history            firms x years 2016 to t-1 x (turnover, margin, employees, regime, filed)
    registered, weight
settings.json: {"multiplier_columns": width of the matrix of multipliers, at least the largest key plus one}

The program writes reproduced_years.csv (signed errors, exits and Brier score by year and forecast), reproduced_gains.csv (mean
annual errors and paired gains with intervals by period), reproduced_groups.csv (five groups and offsetting), reproduced_affected.csv
(firms affected by the change of rules) and reproduced_reassignment.csv, and prints, for each published file found next to this
program, the number of figures compared and the largest difference."""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import benchmark_forecasts as BF, derived_analyses as DA, historical_forecast as HF, panel_scoring as PS, valuation as VA

ALL = list(range(2018, 2027)); SEED = 20260926
ANNOUNCED = {2018: 2017, 2023: 2022, 2024: 2023, 2025: 2024, 2026: 2024}     # forecast year: year in which its reform was announced
HIST = {"tm2_stored": (False, False), "tm2_pooled": (True, False), "tm2m_stored": (False, True), "tm2m_pooled": (True, True)}   # (all earlier years, separate missing)
MODELS = ["haiku", "sol", "qwen", "gptoss", "nemotron"]; MECH = {"mech_t2_m": (True, False), "mech_t2_p": (False, False), "mech_t2_m_k": (True, True), "mech_t2_p_k": (False, True)}
COMB = ["pair_equal", "four_equal", "median_five", "pair_prior"]
NAMES = MODELS + ["pair"] + list(HIST) + list(MECH) + ["regression_t2", "boosting_t2"] + COMB + ["rule_haiku", "rule_sol"]
wo = lambda *drop: [t for t in ALL if t not in drop]


def last_outcome_year(t):
    """Last year whose outcomes were known when the rules of year t were announced."""
    return ANNOUNCED[t] - 1 if t in ANNOUNCED else t - 1


def table(folder, name):
    p = Path(folder) / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_csv(Path(folder) / f"{name}.csv", dtype={"activity": str, "activity_t1": str}, keep_default_na=True)


def historical(folder, log=print):
    """Probabilities of the four historical forecasts for every firm of the frame, by year: {t: DataFrame indexed by frame_key}."""
    V = {k: HF.HistoricalForecast(*a) for k, a in HIST.items()}; out = {}; before = None
    for t in range(2017, 2027):
        f = table(folder, f"frame_{t}"); above = np.zeros(len(f), dtype=bool); ceiling = VA.CEILING[t - 1]
        if before is not None:
            d = table(folder, f"tasks_{last_outcome_year(t - 1)}")
            proj = HF.RevenueProjection(d.revenue_eur, d.employees == 0, d.filed, d.revenue_eur * VA.FX[last_outcome_year(t - 1) - 1], d.revenue_lei)
            common = pd.Index(f.frame_key).intersection(before.index); xb = before.loc[common]
            above[pd.Index(f.frame_key).get_indexer(common)] = proj.above(xb.revenue_eur, xb.employees == 0, ceiling, np.random.default_rng(SEED + t - 1))
        p = {k: m.forecast(t, f.prior.to_numpy(float), f.revenue_eur_t2.to_numpy(float), f.employees_t2.to_numpy(float), above, ceiling, BF.access_ceiling(t), f.registered.to_numpy(float)) for k, m in V.items()}
        if t > 2017: out[t] = pd.DataFrame(p, index=f.frame_key.to_numpy()).assign(revenue_eur_t2=f.revenue_eur_t2.to_numpy(float), employees_t2=f.employees_t2.to_numpy(float))
        if t < 2026: before = table(folder, f"tasks_{t}").set_index("frame_key")
        log(f"historical forecasts {t}: {len(f)} firms of the frame")
    return out


def shown(r):
    """Facts shown to the AI owner as the dictionary used for the question: a fact not reported is absent."""
    v = {}
    if pd.notna(r.revenue_kora): v["revenue"] = float(r.revenue_kora)
    if pd.notna(r.profit_kora): v["profit"] = float(r.profit_kora)
    if pd.notna(r.employees_shown): v["employees"] = int(r.employees_shown)
    return v


def build(folder, log=print):
    """The table of each year with the valuation and one probability per forecast, and what the derived analyses need."""
    hist = historical(folder, log); tables = {}; extra = {}; counts = {}
    H = {t: dict(np.load(Path(folder) / f"history_{t}.npz")) for t in range(2017, 2027)}
    static = lambda t, n: np.column_stack([np.full((n, 4), np.nan), np.full(n, float(t >= 2023)), np.full(n, float(t in (2024, 2025)))])
    arr = {2017: BF.on_accounts_of_t2(H[2017]["history"], static(2017, len(H[2017]["registered"])))}
    for t in ALL:
        d = table(folder, f"panel_{t}"); n = len(d); act = d.activity.fillna("").astype(str).to_numpy(); vals = [shown(r) for r in d.itertuples()]
        micro, combined, valued = VA.valuation(t, d.base_lei, d.gross_profit_lei, d.gross_loss_lei, d.employees_t1, d.activity_t1.fillna("nan").astype(str))
        prior = d.prior.to_numpy(float); h = hist[t].loc[d.frame_key.to_numpy()]
        T = pd.DataFrame(dict(key=d.key.to_numpy(), stratum=d.stratum.to_numpy(), population=d.population.to_numpy(), weight=d.weight.to_numpy(float), y=d.registered.to_numpy(float), valued=valued.astype(int),
                              combined=combined, micro=micro, prior_micro=(prior == 1).astype(int)))
        for k in MODELS: T["p_" + k] = d["p_" + k].to_numpy(float)
        T["p_pair"] = (T.p_haiku + T.p_sol) / 2
        for k in HIST: T["p_" + k] = h[k].to_numpy()
        rev = np.array([v["revenue"] / BF.FACTOR if "revenue" in v else np.nan for v in vals]); emp = np.array([v.get("employees", np.nan) for v in vals], float)
        for k, (m, keep) in MECH.items(): T["p_" + k] = BF.mechanical(t, prior, rev, emp, m, keep)
        fiscal = np.array([BF.fiscal_variables(t, a, v.get("revenue"), v.get("profit"), v.get("employees")) for a, v in zip(act, vals)])
        arr[t] = BF.on_accounts_of_t2(H[t]["history"], static(t, n), fiscal)
        past = [(arr[s][0], arr[s][1], H[s]["registered"], H[s]["weight"]) for s in range(2017, t)]
        T["p_regression_t2"] = BF.logistic(past, arr[t]); T["p_boosting_t2"] = BF.boosting(past, arr[t])
        T["p_pair_equal"] = DA.equal_average(T.p_haiku, T.p_sol); T["p_four_equal"] = DA.equal_average(T.p_haiku, T.p_sol, T.p_qwen, T.p_gptoss)
        T["p_median_five"] = DA.median(*[T["p_" + k] for k in MODELS])
        for k in ("haiku", "sol"): T["p_rule_" + k] = DA.exposure_rule(t, T["p_" + k], T.p_tm2m_pooled)
        tables[t] = T; extra[t] = dict(prior=prior, group=DA.five_groups(t, prior, h.revenue_eur_t2.to_numpy(), h.employees_t2.to_numpy()), activity=act, values=vals)
        counts[t] = (int(np.isnan(rev).sum()), int(np.isnan(emp).sum()), int((prior == 1).sum()), int(((prior == 1) & (T.p_mech_t2_p == 0)).sum()))
        log(f"panel {t}: {n} firms, {int(valued.sum())} valued")
    stake = lambda t: np.where(tables[t].valued == 1, tables[t].combined, 0.)
    sg = {k: {t: float(((tables[t]["p_" + k] - tables[t].y) * stake(t) * tables[t].weight).sum()) for t in ALL} for k in ("haiku", "sol")}
    for t in ALL:
        w = DA.weight_from_earlier_years(sg["haiku"], sg["sol"], t); tables[t]["p_pair_prior"] = w * tables[t].p_haiku + (1 - w) * tables[t].p_sol
    return tables, extra, counts


PER = {str(t): [t] for t in ALL} | {"2018-2026": ALL, "2023-2026": [2023, 2024, 2025, 2026], "2024-2026": [2024, 2025, 2026], "2018-2022": wo(2023, 2024, 2025, 2026), "without 2024-2025": wo(2024, 2025),
       "change of rules": [2018, 2023, 2024, 2025, 2026], "no change of rules": [2019, 2020, 2021, 2022]} | {f"without {t}": wo(t) for t in ALL} | {"without 2024, 2025": wo(2024, 2025), "without 2024, 2026": wo(2024, 2026), "without 2025, 2026": wo(2025, 2026), "without 2024, 2025, 2026": wo(2024, 2025, 2026)}
H0 = "tm2m_pooled"; MOD6 = MODELS + ["pair"]
PAIRS = [(k, h) for k in MOD6 for h in [H0] + [m for m in ("haiku", "sol") if m != k and k != "pair"]]
MORE = [("haiku", k) for k in list(HIST)[:3] + list(MECH) + ["regression_t2", "boosting_t2"]] + [(k, h) for k in COMB + ["rule_haiku", "rule_sol"] for h in (H0, "haiku", "sol")]


def run(folder, out=".", replicates=3000, draws=10000, compare=True, prefix="reproduced", log=print):
    tables, extra, counts = build(folder, log); out = Path(out)
    columns = json.loads((Path(folder) / "settings.json").read_text())["multiplier_columns"]
    S = PS.score(tables, NAMES, columns=columns, replicates=replicates)
    years = PS.by_year(S, NAMES); gains = PS.gains(S, NAMES, PAIRS + MORE, PER)
    stake = lambda t: np.where(tables[t].valued == 1, tables[t].combined, 0.)
    off = lambda t, k: DA.offsetting(tables[t]["p_" + k], tables[t].y.to_numpy(), stake(t), tables[t].weight.to_numpy(), extra[t]["group"])
    groups = pd.DataFrame([dict(year=t, forecast=k, **{a: (b / 1e6 if a != "offset_index" else b) for a, b in off(t, k).items()}) for t in ALL for k in list(HIST) + ["haiku", "sol"]])
    aff = {}; rows = []
    for t in ALL:
        e = [DA.exposure(t, a, v) for a, v in zip(extra[t]["activity"], extra[t]["values"])]; k = np.array([x is not None for x in e]); w = tables[t].weight.to_numpy()
        col = lambda c: np.array([float(x[c]) if x is not None else np.nan for x in e]); sh = lambda x, m: 100 * float(np.average(x[m], weights=w[m])) if m.any() else np.nan
        aff[t] = dict(year=t, firms_with_revenue_and_activity=int(k.sum()), share_affected=sh(col("affected"), k), points_excluded_under_both=sh(col("excluded_both"), k), points_excluded_ceiling_both=sh(col("excluded_ceiling_both"), k),
                      points_excluded_employee_both=sh(col("excluded_employee_both"), k), share_admitted_by_one_set=sh(col("admitted"), k), share_affected_among_admitted=sh(col("affected"), k & (col("admitted") == 1)), share_no_employee_number=sh(col("no_employee_number"), k))
        for m in ("haiku", "sol"):
            T = tables[t]; orig, ab, cells = DA.reassign(T["p_" + m], T.y, stake(t), T.weight, T.stratum, extra[t]["prior"], T.valued == 1, draws=draws, seed=1219 + t)
            rows.append(dict(model=m, year=t, valued=int((T.valued == 1).sum()), cells=cells, original=abs(orig) / 1e6, signed=orig / 1e6, mean=ab.mean() / 1e6, lo=np.quantile(ab, .025) / 1e6, hi=np.quantile(ab, .975) / 1e6, closer=int((ab <= abs(orig)).sum())))
        log(f"firms affected and reassignment {t}")
    affected = pd.DataFrame(list(aff.values())); reassignment = pd.DataFrame(rows)
    years.round(4).to_csv(out / f"{prefix}_years.csv", index=False); gains.round(4).to_csv(out / f"{prefix}_gains.csv", index=False); groups.round(4).to_csv(out / f"{prefix}_groups.csv", index=False)
    affected.round(4).to_csv(out / f"{prefix}_affected.csv", index=False); reassignment.round(4).to_csv(out / f"{prefix}_reassignment.csv", index=False)
    if compare: compare_published(S, tables, counts, years, gains, groups, affected, reassignment, log)
    return S, tables


def compare_published(S, tables, counts, years, gains, groups, affected, reassignment, log=print):
    """Compares the results with the published aggregate files next to this program. Files hold totals over the years of a
    period in million lei where the paper reports means per year; the gain function returns means, so they are multiplied back."""
    worst = {}
    def done(name, n, dev, tol): worst[name] = dev <= tol; log(f"{name}: {n} figures compared, largest difference {dev:.5f}, {'equal within the decimals stored' if dev <= tol else 'DIFFERENT'}")
    def rd(name, **kw):
        p = HERE / name
        return pd.read_csv(p, **kw) if p.exists() else None
    g = lambda model, against, yrs: PS.gain(S, NAMES, model, against, yrs); sgn = lambda t, k: S[t]["combined"][0][NAMES.index(k)] / 1e6
    st = rd("t2_gains_20261225.csv", dtype={"period": str})
    if st is not None:
        mg = st.merge(gains, on=["quantity", "model", "against", "period"], suffixes=("", "_new"), validate="one_to_one"); assert len(mg) == len(st)
        done("t2_gains_20261225.csv", 6 * len(st), max(float((mg[c] - mg[c + "_new"]).abs().max()) for c in ("years", "err_model", "err_against", "gain", "lo", "hi")), 5.1e-5)
    st = rd("t2_years_20261225.csv")
    if st is not None:
        mg = st.merge(years, on=["year", "forecast"], suffixes=("", "_new"), validate="one_to_one"); assert len(mg) == len(st)
        done("t2_years_20261225.csv", 6 * len(st), max(float((mg[c] - mg[c + "_new"]).abs().max()) for c in ("signed_combined", "signed_micro", "signed_profit", "exits_register", "exits", "brier")), 5.1e-5)
    LV = {str(t): [t] for t in ALL} | {"2018-2026": ALL, "without 2024-2025": wo(2024, 2025), "2024-2026": [2024, 2025, 2026], "2018-2023": [t for t in ALL if t < 2024], "without 2023": wo(2023), "without 2024": wo(2024), "2018-2022": [t for t in ALL if t < 2023],
                                       "2023-2026": [2023, 2024, 2025, 2026], "without 2022": wo(2022)}
    def block(name, period_col, keys, cols, model="haiku", signed=True):
        st = rd(name, dtype={period_col: str})
        if st is None: return
        dev = 0; n = 0
        for _, r in st.iterrows():
            yrs = LV[r[period_col]]; m = len(yrs)
            for k in keys:
                q = g(model, k, yrs)
                for c, b in cols(k, q):
                    if c in r.index and pd.notna(r[c]): dev = max(dev, abs(r[c] - b * m)); n += 1
                if signed and m == 1 and "signed_" + k in r.index: dev = max(dev, abs(r["signed_" + k] - sgn(yrs[0], k))); n += 1
        done(name, n, dev, 0.0051)
    block("law_variants_20261214.csv", "year", list(HIST), lambda k, q: (("err_" + k, q["err_against"]), ("err_haiku", q["err_model"]), ("gain_" + k, q["gain"]), ("lo_" + k, q["lo"]), ("hi_" + k, q["hi"])))
    block("mechanical_t2_20261215.csv", "year", list(MECH), lambda k, q: (("err_" + k, q["err_against"]), ("err_haiku", q["err_model"]), (k + "_less_haiku", q["gain"]), (k + "_less_haiku_lo", q["lo"]), (k + "_less_haiku_hi", q["hi"])))
    block("info_t2_20261214.csv", "year", ["regression_t2", "boosting_t2"], lambda k, q: (("err_" + k, q["err_against"]), ("gain_vs_" + k, q["gain"]), ("lo_" + k, q["lo"]), ("hi_" + k, q["hi"])))
    st = rd("mechanical_t2_20261215.csv", dtype={"year": str})
    if st is not None:
        ok = all(counts[int(r.year)] == (r.missing_rev_t2, r.missing_emp_t2, r.prior_micro, r.no_access_t2) for _, r in st.iterrows() if r.year.isdigit()); done("mechanical_t2_20261215.csv, counts of firms", 36, 0. if ok else 1., 0.)
    st = rd("haiku_allyears_20261212.csv", dtype={"year": str})
    if st is not None:
        dev = 0; n = 0; j = NAMES.index("haiku")
        for _, r in st.iterrows():
            if r.year.isdigit():
                t = int(r.year); dev = max(dev, abs(r.err_haiku - abs(sgn(t, "haiku"))), abs(r.haiku_signed - sgn(t, "haiku")), abs(r.exits_register - round(S[t]["exits_register"])), abs(r.exits_haiku - round(S[t]["exits_forecast"][j])), abs(r.valued - tables[t].valued.sum())); n += 5
        done("haiku_allyears_20261212.csv", n, dev, 0.0051)
    CP = {str(t): [t] for t in ALL} | {"2018-2026": ALL, "2019-2022": [2019, 2020, 2021, 2022], "2018,2023-2026": [2018, 2023, 2024, 2025, 2026], "2023-2026": [2023, 2024, 2025, 2026], "2024-2026": [2024, 2025, 2026], "without 2023": wo(2023), "without 2024": wo(2024)}
    st = rd("combine_20261219.csv", dtype={"period": str})
    if st is not None:
        dev = 0; n = 0
        for _, r in st.iterrows():
            yrs = CP[r.period]; m = len(yrs)
            for h in (H0, "haiku", "sol"):
                if h == r.model or "gain_" + h not in r.index: continue
                q = g(r.model, h, yrs)
                for a, b in ((r.err, q["err_model"]), (r["err_" + h], q["err_against"]), (r["gain_" + h], q["gain"]), (r["lo_" + h], q["lo"]), (r["hi_" + h], q["hi"])): dev = max(dev, abs(a - b * m)); n += 1
        done("combine_20261219.csv", n, dev, 0.0051)
    st = rd("sol_exposure_rule_20261221.csv")
    if st is not None:
        dev = 0; n = 0
        for _, r in st[st.alternative == H0].iterrows():
            a = g("rule_" + r.model, H0, ALL); b = g("rule_" + r.model, r.model, ALL)
            for x, y in ((r.err_rule, a["err_model"]), (r.err_alt, a["err_against"]), (r.err_model, b["err_against"]), (r.gain_vs_alt, a["gain"]), (r.lo_alt, a["lo"]), (r.hi_alt, a["hi"]), (r.gain_vs_model, b["gain"]), (r.lo_model, b["lo"]), (r.hi_model, b["hi"])): dev = max(dev, abs(x - y * 9)); n += 1
        done("sol_exposure_rule_20261221.csv", n, dev, 0.0051)
    G = groups.set_index(["year", "forecast"])
    for name, tol in (("offsetting_law_versions_20261214.csv", 0.0051), ("sol_groups_20261221_annual.csv", 0.00051)):
        st = rd(name)
        if st is None: continue
        st = st[(st.groups == "tm2") & st.forecast.isin(list(HIST) + ["haiku", "sol"])]; dev = 0; n = 0
        for _, r in st.iterrows():
            q = G.loc[(int(r.year), r.forecast)]; dev = max(dev, abs(r.net_abs - q.net_abs), abs(r.sum_abs_groups - q.sum_abs_groups), abs(r.offset_index - q.offset_index) * (tol / 0.00051)); n += 3
        done(name, n, dev, tol)
    st = rd("sol_groups_20261221.csv")
    if st is not None:
        dev = 0; n = 0
        for _, r in st[st.groups == "tm2"].iterrows():
            yrs = {"2018-2022": [2018, 2019, 2020, 2021, 2022], "2023": [2023], "2024-2026": [2024, 2025, 2026], "2018-2026": ALL}[r.period]
            a = sum(G.loc[(t, H0), ["net_abs", "sum_abs_groups"]] for t in yrs); b = sum(G.loc[(t, r.model), ["net_abs", "sum_abs_groups"]] for t in yrs); red = a.sum_abs_groups - b.sum_abs_groups; gn = a.net_abs - b.net_abs
            for x, y in ((r.G_hist, a.sum_abs_groups), (r.G_model, b.sum_abs_groups), (r.reduction_G, red), (r.cancels, gn - red), (r.gain_total, gn), (r.offset_model, 1 - b.net_abs / b.sum_abs_groups)): dev = max(dev, abs(x - y)); n += 1
        done("sol_groups_20261221.csv", n, dev, 0.0051)
    st = rd("exposure_admitted_20261219.csv")
    if st is not None:
        mg = st.merge(affected, on="year", suffixes=("", "_new")); cols = [c for c in affected.columns if c != "year"]
        done("exposure_admitted_20261219.csv", len(cols) * len(mg), max(float((mg[c] - mg[c + "_new"]).abs().max()) for c in cols), 5.1e-5)
    st = rd("reassign_haiku_sol_20261219.csv")
    if st is not None:
        mg = st.merge(reassignment, on=["model", "year"], suffixes=("", "_new")); assert len(mg) == len(st)
        dev = max(float((mg[c] - mg[c + "_new"]).abs().max()) for c in ("original", "signed", "mean", "lo", "hi")); exact = bool((mg.cells == mg.cells_new).all() and (mg.closer == mg.closer_new).all() and (mg.firms == mg.valued).all())
        done("reassign_haiku_sol_20261219.csv", 8 * len(mg), dev if exact else 1., 0.0051)
    log("RESULT: " + ("every published file compared is reproduced" if worst and all(worst.values()) else "no published file found next to the program" if not worst else "differences in " + ", ".join(k for k, v in worst.items() if not v)))
    return worst


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("folder"); a.add_argument("--out", default="."); a.add_argument("--replicates", type=int, default=3000); a.add_argument("--draws", type=int, default=10000); a.add_argument("--no-compare", action="store_true")
    z = a.parse_args(); run(z.folder, z.out, z.replicates, z.draws, not z.no_compare)
