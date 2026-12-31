"""Conditional randomisation on a trusted local panel. Python 3, numpy, pandas.

python reassign_six.py tables.pkl > six_annual.csv
Input is the same year-to-DataFrame mapping used in the decomposition.
Only use trusted files. No data downloads, model fitting or model calls.
For each year retain the original row order and firms with both tax bills.
All six columns use the same 10,000 permutations as the decomposition check.
Each output row is an aggregate for one forecast and year.
"""
import sys
import numpy as np
import pandas as pd

MODELS = ("haiku", "sol", "qwen", "gptoss", "nemotron", "tm2m_pooled")
B = 10000


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def annual(t, table):
    check(len(table) == 12800, "unexpected panel size")
    a = table.loc[table.valued == 1]
    w = a.weight.to_numpy(float)
    g = a.combined.to_numpy(float)
    y = a.y.to_numpy(float)
    prior = a.prior.fillna(-1).to_numpy(float)
    p = a[["p_" + m for m in MODELS]].to_numpy(float)
    check(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), "probabilities")
    check(np.isin(prior, [-1, 0, 1]).all() and np.isin(y, [0, 1]).all(), "regime")
    check(np.isfinite(w * g).all() and (w > 0).all(), "weights and stakes")
    c = pd.factorize(pd.MultiIndex.from_arrays([a.stratum, prior, np.round(w, 9)]))[0]
    order = np.argsort(c, kind="stable")
    cs, pr, wo, po = c[order], prior[order], w[order], p[order]
    starts, n = np.unique(cs, return_index=True, return_counts=True)[1:]
    check(np.array_equal(wo, np.repeat(wo[starts], n)), "unequal weights in a cell")
    check(np.array_equal(pr, np.repeat(pr[starts], n)), "mixed regimes")
    active = np.maximum.reduceat(po, starts) > np.minimum.reduceat(po, starts)
    means = np.add.reduceat(po, starts) / n[:, None]
    z = (w * g)[order] / 1e6
    base = z @ y[order]
    signed = z @ po - base
    expectation = z @ np.repeat(means, n, axis=0) - base
    weights = np.column_stack([wo * (pr == j) for j in (1, 0, -1)])
    # Check weighted counts for each prior status on every draw.
    # Matrix products in double precision suffice for the tax errors.
    first = weights.T @ po
    worst = np.zeros_like(first)
    seed = 1219 + t
    rng = np.random.default_rng(seed)
    out = np.empty((B, len(MODELS)))
    for b in range(B):
        ix = np.lexsort((rng.random(len(po)), cs))
        check(np.array_equal(cs[ix], cs), "permutation crossed a cell")
        shuffled = po[ix]
        out[b] = z @ shuffled - base
        worst = np.maximum(worst, np.abs(weights.T @ shuffled - first))
    check(worst.max() < 1e-7, "unexpected change in weighted counts")
    for j, model in enumerate(MODELS):
        d = np.abs(out[:, j])
        lo, hi = np.quantile(d, [.025, .975])
        yield dict(model=model, year=t, seed=seed, draws=B, valued=len(a), cells=len(n),
                   varying_cells=int(active[:, j].sum()), movable=int(n @ active[:, j]),
                   signed=signed[j], original=abs(signed[j]), expected_signed=expectation[j],
                   mean_signed=out[:, j].mean(), mean=d.mean(), lo=lo, hi=hi,
                   closer=int((d <= abs(signed[j]) + 1e-10).sum()),
                   max_count_roundoff=worst[:, j].max())


if __name__ == "__main__":
    data = pd.read_pickle(sys.argv[1])
    years = list(range(2018, 2027))
    check(sorted(data) == years, "years")
    rows = [r for t in years for r in annual(t, data[t])]
    pd.DataFrame(rows).to_csv(sys.stdout, index=False)
