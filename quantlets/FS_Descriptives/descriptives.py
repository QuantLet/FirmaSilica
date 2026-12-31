"""Descriptive aggregates for the paper (DECISIONS_LOG 31 Oct 2026): what the reforms did to the population of firms.
Writes CSVs of aggregates only (no firm rows) to paper/figures/:
  desc_heat.csv        share of filers per log revenue bin (EUR), every year 2014–2025
  desc_regime.csv      micro share and zero-employee share of micro firms at the end of each year (task universe)
  desc_zeroemp.csv     what micro firms without employees did the next year (hire / stay / leave / stop filing)
  desc_band.csv        share micro in t by revenue t−1 relative to the ceiling of t, test years
  desc_table.csv       one row per test year for the descriptive table
  desc_llm_probs.csv   distribution of stated probabilities by model, 2023 test bundles
usage: python -m firmsim.clones.descriptives"""
import json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from firmsim.clones import c6_bundle
from firmsim.clones import impact as I
from firmsim.clones.common import DATA, load_X, load_Y
from firmsim.clones.novel_rule import M
from firmsim.legal import CEILING

OUT = Path(__file__).parents[2] / "paper" / "figures"
EDGES = np.logspace(np.log10(20_000), np.log10(2_000_000), 121)


def heat():
    P = pd.read_parquet(DATA / "panel" / "firm_panel.parquet", columns=["cui", "year", "total_revenue_eur"])
    P = P.drop_duplicates(["cui", "year"])
    rows = []
    for y, g in P.groupby("year"):
        r = g.total_revenue_eur.values
        h, _ = np.histogram(r[(r >= EDGES[0]) & (r < EDGES[-1])], EDGES)
        rows += [dict(year=y, lo=EDGES[i], hi=EDGES[i + 1], share=h[i] / max(h.sum(), 1)) for i in range(len(h))]
    return pd.DataFrame(rows)


def regime():
    rows = []
    for t in range(2016, 2027):
        X = load_X(t)
        m = X.micro_tax_tm1 == 1
        rows.append(dict(year=t - 1, firms=len(X), micro_firms=int(m.sum()), micro_share=m.mean(),
                         micro_zero_emp=(X.emp_tm1.fillna(0)[m] == 0).mean(), ceiling=CEILING.get(t - 1)))
    return pd.DataFrame(rows)


def zeroemp():
    rows = []
    for t in range(2017, 2026):
        X, Y = load_X(t), load_Y(t)
        d = X[(X.micro_tax_tm1 == 1) & (X.emp_tm1.fillna(0) == 0)][["cui"]].merge(Y[["cui", "R1", "R3_hire", "R4"]], on="cui")
        f = d.R1 == 1
        if d[f].R4.isna().mean() > 0.5:
            continue
        g = d[f].dropna(subset=["R4", "R3_hire"])
        n = len(d)
        rows.append(dict(year=t, firms=n, stopped=(~f).mean(),
                         micro_hired=f.mean() * ((g.R4 == 1) & (g.R3_hire == 1)).mean(),
                         micro_no_hire=f.mean() * ((g.R4 == 1) & (g.R3_hire == 0)).mean(),
                         profit_hired=f.mean() * ((g.R4 == 0) & (g.R3_hire == 1)).mean(),
                         profit_no_hire=f.mean() * ((g.R4 == 0) & (g.R3_hire == 0)).mean()))
    return pd.DataFrame(rows)


def band():
    rows = []
    bins = np.r_[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0]
    for t in (2018, 2022, 2023, 2024, 2025):
        X, Y = load_X(t), load_Y(t)
        d = X[["cui", "rev_eur_tm1", "micro_tax_tm1"]].merge(Y[["cui", "R1", "R4"]], on="cui")
        d = d[(d.R1 == 1) & d.R4.notna()]
        x = d.rev_eur_tm1 / CEILING[t]
        b = pd.cut(x, bins)
        g = d.groupby(b).agg(firms=("R4", "size"), micro=("R4", "mean"), micro_tm1=("micro_tax_tm1", "mean"))
        rows += [dict(year=t, lo=i.left, hi=i.right, **r) for i, r in g.iterrows()]
    return pd.DataFrame(rows)


def table():
    rows = []
    R = pd.read_csv(I.OUT / "receipts.csv")
    for t in (2018, 2023, 2024, 2025):
        X, Y = load_X(t), load_Y(t)
        d = X.merge(Y[["cui", "R1", "R3_hire", "R4"]], on="cui", how="left")
        fr = (d.rev_eur_tm1 >= 0.25 * CEILING[t]) & (d.rev_eur_tm1 <= 4 * CEILING[t])
        rr = R[(R.year == t) & (R.scope == "frame") & (R.source == "real")].iloc[0]
        rows.append(dict(year=t, ceiling=CEILING[t], firms=len(d), filed=d.R1.mean(),
                         median_rev_tm1=d.rev_eur_tm1.median(), zero_emp_tm1=(d.emp_tm1.fillna(0) == 0).mean(),
                         micro_tm1=d.micro_tax_tm1.mean(), micro_t=d.R4[d.R1 == 1].mean(),
                         frame_firms=int(fr.sum()), near_ceiling=int(((d.rev_eur_tm1 >= 0.8 * CEILING[t]) &
                                                                       (d.rev_eur_tm1 <= 1.2 * CEILING[t])).sum()),
                         receipts_frame_bn=rr.corp_bn))
    return pd.DataFrame(rows)


def llm_probs(t=2023):
    cui = c6_bundle.keys().set_index("fid").cui
    X = load_X(t).set_index("cui")
    rows = []
    edges = np.linspace(0, 1, 11)
    for n, d in M.items():
        f = d / f"{t}.jsonl"
        P = []
        for line in open(f):
            r = json.loads(line); p = r.get("probabilities") or {}
            c = cui.get(r["fid"])
            if c is None or c not in X.index:
                continue
            P.append(dict(p_micro=p.get("p_micro"), p_cap_5=p.get("p_cap_5"), p_keep=p.get("p_keep_operating"),
                          zero=X.at[c, "emp_tm1"] == 0 if np.isscalar(X.at[c, "emp_tm1"]) else False,
                          micro=X.at[c, "micro_tax_tm1"] == 1 if np.isscalar(X.at[c, "micro_tax_tm1"]) else False))
        P = pd.DataFrame(P)
        for k in ("p_micro", "p_cap_5", "p_keep"):
            for grp, m in (("all", np.ones(len(P), bool)), ("micro_zero_emp", (P.zero & P.micro).values)):
                v = pd.to_numeric(P.loc[m, k], errors="coerce").dropna().clip(0, 1)
                h, _ = np.histogram(v, edges)
                rows += [dict(model=n, prob=k, group=grp, lo=edges[i], share=h[i] / max(len(v), 1), mean=v.mean(),
                              n=len(v)) for i in range(10)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for name, f in (("heat", heat), ("regime", regime), ("zeroemp", zeroemp), ("band", band), ("table", table),
                    ("llm_probs", llm_probs)):
        D = f(); D.to_csv(OUT / f"desc_{name}.csv", index=False); print(name, len(D), flush=True)
