"""Data version 2: the firm panel completed with the late filers found through ANAF (DECISIONS_LOG 3 Nov 2026).

The data.gov.ro releases behind 2021, 2022, partly 2023 and 2025 lack late filers (audit of 3 Nov). ANAF's
financial-statements service (firmsim.anaf_bilant_api) returns the same 20 indicators for any firm and year; on 100
firms present in both sources all 20 were equal. Version 2 adds, for every queried (firm, year) absent from the
release, the statements ANAF returns (non-zero indicators), with source = "anaf_bilant" (release rows: "mf").

Version 1 is never modified. Version 2 lives in its own data root, date_firmsim_v2/:
  panel/                       real: firm_panel.parquet and firm_panel_onrc.parquet of version 2
  clones/tasks, predictions*, results, c6_logs      real, empty at first
  clones/c6_bundle, c6_sample, c6p_bundle, c6p_ablate   copies (v2 rewrites some files)
  clones/c6_keys.csv           a copy (v2 bundles may add firms)
  everything else              symbolic links to date_firmsim/ (inputs: anaf, bnr, caen, macro, meta, mf, onrc, ...)
Every module reads its data root from firmsim.inventory.DATA, so `FIRMSIM_DATA=<repo>/date_firmsim_v2 python -m ...`
runs the whole pipeline on version 2 and writes its outputs there.

Usage: python -m firmsim.panel_v2      (rebuild from all ANAF responses received so far; safe to rerun)
"""
import os
import shutil

import numpy as np
import pandas as pd

from firmsim.anaf_bilant_api import INDICATORS, parse
from firmsim.inventory import ROOT
from firmsim.panel import EUR_VARS, harmonize_caen

V1, V2 = ROOT / "date_firmsim", ROOT / "date_firmsim_v2"
REAL_CLONES = ("tasks", "predictions", "predictions_posthoc", "results", "c6_logs")       # rebuilt in v2, empty at first
COPY_CLONES = ("c6_bundle", "c6_sample", "c6p_bundle", "c6p_ablate")    # copied: v2 rewrites some files, keeps the rest


def build_root():
    """Create date_firmsim_v2/ (links to v1 inputs, real folders for what v2 rebuilds). Idempotent."""
    V2.mkdir(exist_ok=True)
    for d in V1.iterdir():
        if d.name in ("panel", "clones", "results"):
            (V2 / d.name).mkdir(exist_ok=True)
        elif not (V2 / d.name).exists():
            os.symlink(d, V2 / d.name)
    for d in (V1 / "clones").iterdir():
        t = V2 / "clones" / d.name
        if t.exists() or t.is_symlink():
            continue
        if d.name in REAL_CLONES:
            t.mkdir()
        elif d.name in COPY_CLONES:
            shutil.copytree(d, t, symlinks=True)
        elif d.name == "c6_keys.csv":
            shutil.copy(d, t)
        elif d.name != "predictions_sha256.txt":
            os.symlink(d, t)


def late_rows(p1):
    """Panel rows from ANAF for queried (firm, year) pairs absent from the release, with filed statements."""
    d = parse()
    d = d[~d.group.str.startswith("control") & d.filed].drop_duplicates(["cui", "year"])
    d = d.merge(p1[["cui", "year"]].assign(_in=1), on=["cui", "year"], how="left")
    assert d._in.isna().all(), "ANAF row for a (firm, year) already in the release"
    d = d.drop(columns=["_in", "group", "n_ind", "filed"])
    d["cui"] = d.cui.astype("Int64")
    d["filer_type"], d["source_file"], d["source"] = "ANAF", "anaf_bilant", "anaf_bilant"
    return d


def main():
    build_root()
    p1 = pd.read_parquet(V1 / "panel" / "firm_panel.parquet")
    p1["source"] = "mf"
    a = late_rows(p1)
    # same cleaning rules as firmsim.panel for impossible values
    a.loc[(a.employees < 0) | (a.employees > 100_000), "employees"] = np.nan
    for v in ("turnover", "total_revenue", "total_expenses", "current_assets", "fixed_assets"):
        a.loc[a[v].abs() >= 1e13, v] = np.nan
    fx = pd.read_csv(V1 / "bnr" / "eur_ron_bnr.csv").set_index("year")["eur_ron_year_end"]
    a["eur_ron"] = a.year.map(fx)
    for v in EUR_VARS:
        a[v + "_eur"] = a[v] / a.eur_ron
    a["net_result"] = a.net_profit.fillna(0) - a.net_loss.fillna(0)
    a["net_result_eur"] = a.net_result / a.eur_ron
    a["dup_flag"] = False
    keep = [c for c in p1.columns if c not in ("caen_version", "caen_rev2", "caen_rev3")]
    p = pd.concat([p1[keep], a.reindex(columns=keep)], ignore_index=True).sort_values(["cui", "year"])
    p = harmonize_caen(p.reset_index(drop=True))
    (V2 / "panel").mkdir(exist_ok=True)
    p.to_parquet(V2 / "panel" / "firm_panel.parquet", index=False)
    # ONRC attributes, exactly as firmsim.onrc does for version 1
    from firmsim.onrc import load_firms
    f = load_firms()
    attr = (f.dropna(subset=["cui"]).query("cui > 0").sort_values("registration_date").drop_duplicates("cui", keep="last"))
    p.merge(attr[["cui", "county", "legal_form", "registration_date"]], on="cui", how="left").to_parquet(
        V2 / "panel" / "firm_panel_onrc.parquet", index=False)
    s = p.groupby(["year", "source"]).size().unstack(fill_value=0)
    s.to_csv(V2 / "panel" / "rows_by_source.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
