"""Two-step confidence intervals (PROOF.md) from the exact covariance of the totals (covariance.py). Needs only covariance_exact.npz and
the published gains file, both aggregates, so every confidence interval here can be recomputed without firm-level data.
A comparison is g = sum_k c_k |theta_k|, theta_k linear combinations of signed totals. Its deviations are drawn from the
normal law with the exact covariance. Confidence intervals whose limit is close to zero are repeated with five seeds of one million draws.
usage: exact.py COVARIANCE.npz PUBLISHED_GAINS.csv OUT_FOLDER [processes]"""
import itertools, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from methods import two_step_sup
ALL = list(range(2018, 2027)); REFORM = [2018, 2023, 2024, 2025, 2026]; PLAIN = [2019, 2020, 2021, 2022]; MODELS = ["haiku", "sol", "qwen", "gptoss", "nemotron"]; H = "tm2m_pooled"
wo = lambda *x: [t for t in ALL if t not in x]
PER = {str(t): [t] for t in ALL} | {"2018-2026": ALL, "2023-2026": [2023, 2024, 2025, 2026], "2024-2026": [2024, 2025, 2026], "2018-2022": wo(2023, 2024, 2025, 2026), "without 2024-2025": wo(2024, 2025),
       "change of rules": REFORM, "no change of rules": PLAIN} | {f"without {t}": wo(t) for t in ALL} | {"without 2024, 2025": wo(2024, 2025), "without 2024, 2026": wo(2024, 2026), "without 2025, 2026": wo(2025, 2026), "without 2024, 2025, 2026": wo(2024, 2025, 2026)}
PAIRS = {a + "+" + b: {a: .5, b: .5} for a, b in itertools.combinations(MODELS, 2)}
G = {}


def load(path):
    z = np.load(path); G.update(S=z["sigma"], P=z["point"], ix={(q, int(t), k): i for i, (q, t, k) in enumerate(zip(z["quantity"], z["year"], z["forecast"]))})


def row(q, t, name):
    r = np.zeros(len(G["P"]))
    for k, w in PAIRS.get(name, {name: 1.}).items(): r[G["ix"][q, t, k]] += w
    return r


def interval(q, model, ref, years, weights=None, a1=.01, a2=.04, draws=400000, seed=20261229):
    """Estimate and two-step limits of sum_t w_t (|e_t(ref)| - |e_t(model)|); the percentile limits under the same normal law."""
    w = np.full(len(years), 1 / len(years)) if weights is None else np.asarray(weights, float)
    L = np.array([row(q, t, ref) for t in years] + [row(q, t, model) for t in years]); c = np.concatenate([w, -w]); th = L @ G["P"]; V = L @ G["S"] @ L.T; K = len(years); est = float(np.abs(th) @ c)
    same = np.array([abs(th[k] - th[K + k]) < 1e-9 and V[k, k] + V[K + k, K + k] - 2 * V[k, K + k] < 1e-9 * max(V[k, k], 1e-12) for k in range(K)])   # years in which the two forecasts coincide add nothing
    keep = np.concatenate([~same, ~same]) & (np.diag(V) > 1e-12)
    if not keep.any(): return dict(estimate=est, two_step_lo=0., two_step_hi=0., normal_percentile_lo=0., normal_percentile_hi=0., smallest_ratio=np.nan, open_signs=0)
    th, V, c = th[keep], V[np.ix_(keep, keep)], c[keep]; val, vec = np.linalg.eigh(V); R = vec * np.sqrt(np.clip(val, 0, None))
    Z = np.random.default_rng(seed).standard_normal((draws, len(th))) @ R.T; lo, hi = two_step_sup(th[None], Z, c, a1, a2); se = np.sqrt(np.diag(V)); p = np.quantile(np.abs(th + Z) @ c, [.025, .975])
    kappa = float(np.quantile(np.abs(Z / Z.std(0)).max(1), 1 - a1))
    return dict(estimate=est, two_step_lo=float(lo[0]), two_step_hi=float(hi[0]), normal_percentile_lo=float(p[0]), normal_percentile_hi=float(p[1]), smallest_ratio=float((np.abs(th) / se).min()), open_signs=int((np.abs(th) <= kappa * se).sum()))


def job(a):
    q, model, ref, period, years, weights, a1, a2 = a; r = interval(q, model, ref, years, weights, a1, a2); scale = max(r["two_step_hi"] - r["two_step_lo"], 1e-9)
    r.update(quantity=q, model=model, against=ref, period=period, years=len(years), seeds_lo_min=np.nan, seeds_lo_max=np.nan, seeds_hi_min=np.nan, seeds_hi_max=np.nan)
    if min(abs(r["two_step_lo"]), abs(r["two_step_hi"])) < .05 * scale:          # a limit close to zero: five seeds of one million draws, the median is reported
        x = [interval(q, model, ref, years, weights, a1, a2, 1000000, s) for s in range(1, 6)]; lo = [v["two_step_lo"] for v in x]; hi = [v["two_step_hi"] for v in x]
        r.update(two_step_lo=float(np.median(lo)), two_step_hi=float(np.median(hi)), seeds_lo_min=min(lo), seeds_lo_max=max(lo), seeds_hi_min=min(hi), seeds_hi_max=max(hi))
    return r


def sign(lo, hi): return np.where(lo > 0, "+", np.where(hi < 0, "-", "0"))


if __name__ == "__main__":
    out = Path(sys.argv[3]); pub = pd.read_csv(sys.argv[2]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 6; load(sys.argv[1])
    jobs = {(r.quantity, r.model, r.against, str(r.period)) for r in pub.itertuples()}
    jobs |= {("combined", m, h, p) for m in MODELS + ["pair"] for h in ("tm2m_stored", "tm2_pooled", "tm2_stored", "regression_t2", "boosting_t2", "mech_t2_m_k") for p in PER}
    jobs |= {("combined", m, h, p) for m, h in (("rule_haiku", "haiku"), ("rule_haiku", H), ("rule_sol", "sol"), ("rule_sol", H), ("four_equal", H), ("four_equal", "haiku"), ("four_equal", "sol"), ("median_five", H), ("median_five", "haiku"), ("median_five", "sol"), ("pair_prior", H)) for p in PER}
    jobs |= {(q, "pair", h, p) for q in ("combined", "micro", "profit", "exits") for h in ("haiku", "sol") for p in PER} | {("combined", k, H, p) for k in PAIRS for p in ("2018-2026", "change of rules", "no change of rules")}
    jobs |= {("combined", "haiku_neutral", h, p) for h in (H, "haiku") for p in ("2024", "2025", "2026", "2024-2026")}
    jobs = sorted(jobs); print("comparisons", len(jobs), flush=True)
    with Pool(n, initializer=load, initargs=(sys.argv[1],)) as pool:
        A = pd.DataFrame(pool.map(job, [(q, m, h, p, PER[p], None, .01, .04) for q, m, h, p in jobs], chunksize=8))
        # the gain in the years with a change of rules less the gain in the years without, one statistic
        con = []
        for label, drop in (("all nine years", []), ("without 2023", [2023])):
            R_ = [t for t in REFORM if t not in drop]; w = [1 / len(R_)] * len(R_) + [-1 / len(PLAIN)] * len(PLAIN)
            con += [("combined", k, H, label, R_ + PLAIN, w, .01, .04) for k in MODELS + ["pair"] + list(PAIRS)]
        C = pd.DataFrame(pool.map(job, con))
        # the fifteen alternatives (five models and their ten equal-weight averages) with levels divided by 10 and by 15
        alt = [(k, p, m) for k in MODELS + list(PAIRS) for p in ("2018-2026", "change of rules") for m in (10, 15)]
        B = pd.DataFrame(pool.map(job, [("combined", k, H, p, PER[p], None, .01 / m, .04 / m) for k, p, m in alt])); B["comparisons"] = [m for _, _, m in alt]
    pub = pub.rename(columns=dict(lo="published_lo", hi="published_hi", gain="published_gain"))[["quantity", "model", "against", "period", "published_gain", "published_lo", "published_hi"]]; pub["period"] = pub.period.astype(str)
    A = A.merge(pub, how="left", on=["quantity", "model", "against", "period"]); A["percentile_lo"] = A.published_lo.fillna(A.normal_percentile_lo); A["percentile_hi"] = A.published_hi.fillna(A.normal_percentile_hi)
    A["percentile_sign"] = sign(A.percentile_lo, A.percentile_hi); A["two_step_sign"] = sign(A.two_step_lo, A.two_step_hi); A["changes"] = A.percentile_sign != A.two_step_sign
    A["distinct"] = [q + "|" + "/".join(sorted([m, h])) + "|" + ",".join(map(str, PER[p])) for q, m, h, p in zip(A.quantity, A.model, A.against, A.period)]
    A["seed_sign_stable"] = ~((A.seeds_lo_min < 0) & (A.seeds_lo_max > 0) | (A.seeds_hi_min < 0) & (A.seeds_hi_max > 0))
    cols = ["quantity", "model", "against", "period", "years", "estimate", "percentile_lo", "percentile_hi", "two_step_lo", "two_step_hi", "percentile_sign", "two_step_sign", "changes", "normal_percentile_lo", "normal_percentile_hi", "smallest_ratio", "open_signs", "seeds_lo_min", "seeds_lo_max", "seeds_hi_min", "seeds_hi_max", "seed_sign_stable", "published_gain", "published_lo", "published_hi", "distinct"]
    A[cols].to_csv(out / "two_step_all.csv", index=False)
    for X in (C, B): X["two_step_sign"] = sign(X.two_step_lo, X.two_step_hi); X["percentile_sign"] = sign(X.normal_percentile_lo, X.normal_percentile_hi)
    keep = ["model", "period", "estimate", "normal_percentile_lo", "normal_percentile_hi", "two_step_lo", "two_step_hi", "percentile_sign", "two_step_sign", "seeds_lo_min", "seeds_lo_max", "seeds_hi_min", "seeds_hi_max"]
    C[keep].to_csv(out / "reform_less_no_reform.csv", index=False); B[keep + ["comparisons"]].to_csv(out / "fifteen_alternatives.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    P_ = A[A.published_lo.notna()]; print("published gains reproduced to", float((P_.estimate - P_.published_gain).abs().max()))
    for q in ("combined", "micro", "profit", "exits"):
        x = P_[P_.quantity == q]; d = x.drop_duplicates("distinct"); print(q, "| published rows", len(x), "change", int(x.changes.sum()), "| distinct", len(d), "change", int(d.changes.sum()), "| sign reversals", int(((d.percentile_sign != "0") & (d.two_step_sign != "0") & d.changes).sum()))
    print("limits recomputed with five seeds:", int(A.seeds_lo_min.notna().sum()), "| sign not stable across seeds:", int((~A.seed_sign_stable).sum()))
    print(A[~A.seed_sign_stable][["quantity", "model", "against", "period", "estimate", "two_step_lo", "two_step_hi", "seeds_lo_min", "seeds_lo_max", "seeds_hi_min", "seeds_hi_max"]].round(2).to_string(index=False))
    print(C[keep[:7]].round(1).to_string(index=False)); print(B[B.model.isin(["haiku", "sol", "haiku+sol"])][keep[:7] + ["comparisons"]].round(1).to_string(index=False))
