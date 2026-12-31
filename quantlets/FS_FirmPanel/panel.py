"""Firm × year panel from Ministry of Finance financial statements (filer types UU, BL_BS_SL, IR), in RON and EUR.

- Columns are mapped by the LABEL in the .csv specification file (the iN codes differ across years and filer types).
- Version chosen for each (type, year): the largest file (= most rows; later re-publications include late filers).
  Alternatives are listed in meta/inventory_data_files.csv.
- EUR: NBR reference rate of the last banking day of the fiscal year (date_firmsim/bnr/eur_ron_bnr.csv).

Usage: python -m firmsim.panel  → date_firmsim/panel/firm_panel.parquet
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from firmsim.inventory import DATA, META, ROOT, classify, read_spec, sniff

YEARS = range(2014, 2026)
TYPES = ("UU", "BL_BS_SL", "IR")

# Romanian label (no diacritics, lower case) → standard variable
LABELS = [
    (r"^active imobilizate", "fixed_assets"),
    (r"^active circulante", "current_assets"),
    (r"^stocuri", "inventories"),
    (r"^creante", "receivables"),
    (r"^casa si conturi", "cash"),
    (r"^cheltuieli in avans", "prepaid_expenses"),
    (r"^datorii", "liabilities"),
    (r"^venituri in avans", "deferred_income"),
    (r"^provizioane", "provisions"),
    (r"^capitaluri", "equity"),
    (r"^capital( subscris)?$|^capital subscris", "subscribed_capital"),
    (r"^patrimoniul regiei", "state_enterprise_assets"),
    (r"^patrimoniul public", "public_property"),
    (r"^cifra de afaceri", "turnover"),
    (r"^venituri totale", "total_revenue"),
    (r"^cheltuieli totale", "total_expenses"),
    (r"^profit(ul)? brut", "gross_profit"),
    (r"^pierder(e|ea) bruta", "gross_loss"),
    (r"^profit(ul)? net", "net_profit"),
    (r"^pierder(e|ea) neta", "net_loss"),
    (r"^numar(ul)? mediu de salariati", "employees"),
]
EUR_VARS = ("turnover", "total_revenue", "net_profit", "net_loss", "gross_profit", "gross_loss")


def strip_diac(s):
    tr = str.maketrans("ăâîșşțţĂÂÎȘŞȚŢ", "aaisstt" "AAISSTT")
    return re.sub(r"\s+", " ", s.translate(tr)).strip().lower()


def label_map(spec_path):
    out = {}
    for label, code in read_spec(spec_path):
        lab = strip_diac(label)
        if code.isdigit():  # e.g. IR 2018+: "12" instead of "i12"
            code = "i" + code
        if code in ("cui", "caen"):
            out[code.upper()] = code
            continue
        for pat, var in LABELS:
            if re.search(pat, lab):
                out[code.upper()] = var
                break
        else:
            out[code.upper()] = "UNMAPPED:" + lab
    # Error in the UU 2014–2015 specifications: the row between "Profit brut" and "Profit net" is labelled
    # "Pierdere neta" (net loss); its position identifies it as gross loss.
    nl = [c for c, v in out.items() if v == "net_loss"]
    if len(nl) == 2:
        out[min(nl, key=lambda c: int(c[1:]))] = "gross_loss"
    return out


def choose_files():
    man = pd.read_csv(META / "manifest.csv")
    man = man[man.status == "ok"].copy()
    man["fname"] = man["local"].map(lambda s: Path(s).name)
    man["ts"] = pd.to_datetime(man["last_modified"].fillna(man["created"]), format="mixed")
    man[["filer_type", "year"]] = man["fname"].apply(lambda f: pd.Series(classify(f)))
    man["ext"] = man["fname"].str[-4:].str.lower()
    txt = man[(man.ext == ".txt") & man.filer_type.isin(TYPES) & man.year.isin(YEARS)]
    specs = man[(man.ext == ".csv") & man.filer_type.isin(TYPES)]
    chosen = []
    for (t, y), g in txt.groupby(["filer_type", "year"]):
        g = g.sort_values(["bytes", "ts"], ascending=False)
        best = g.iloc[0]
        sp = specs[(specs.filer_type == t) & (specs.year == y)].sort_values("ts", ascending=False)
        if sp.empty:  # fallback: same filer type, nearest year
            sp = (specs[specs.filer_type == t].assign(d=lambda d: (d.year - y).abs())
                  .sort_values(["d", "ts"], ascending=[True, False]))
            spec_note = f"spec from {int(sp.iloc[0].year)}"
        else:
            spec_note = "spec same year"
        chosen.append(dict(filer_type=t, year=int(y), local=best["local"], package=best["package"], ts=best["ts"],
                           spec=sp.iloc[0]["local"], spec_note=spec_note, n_versions=len(g)))
    return pd.DataFrame(chosen)


def load_one(row):
    path = ROOT / row.local
    enc, sep, header = sniff(path)
    cols = [c.strip().upper() for c in header.split(sep)]
    lm = label_map(ROOT / row.spec)
    df = pd.read_csv(path, sep=sep, encoding=enc, dtype=str, on_bad_lines="warn")
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.rename(columns={c: lm.get(c, "UNMAPPED:" + c) for c in cols})
    bad = [c for c in df.columns if str(c).startswith("UNMAPPED")]
    if bad:
        print(f"  {row.filer_type} {row.year}: unmapped columns {bad}")
        df = df.drop(columns=bad)
    for c in df.columns:
        if c in ("cui", "caen"):
            df[c] = df[c].str.strip()
        else:
            df[c] = pd.to_numeric(df[c].str.strip().str.replace(" ", ""), errors="coerce")
    df["filer_type"] = row.filer_type
    df["year"] = row.year
    df["source_file"] = row.local
    return df


def harmonize_caen(p):
    """Fiscal year 2025 mixes CAEN Rev.2 and Rev.3 codes. Adds:
    caen_version: rev2 / rev3 / ambiguous (code exists in both revisions)
    caen_rev2: harmonised Rev.2 code — Rev.3→Rev.2 only where the Rev.3 class comes from a single Rev.2 class;
               ambiguous codes are kept when the firm had the same code the year before (hence Rev.2).
    caen_rev3: Rev.3 code — Rev.2→Rev.3 only for 1:1 correspondences (official INS table)."""
    n = pd.read_csv(DATA / "onrc" / "nomenclatoare-02-09-2026" / "n_caen.csv", sep="^", dtype=str, encoding="utf-8-sig")
    r2 = set(n.loc[n.VERSIUNE_CAEN == "2", "CLASA"].str.strip())
    r3 = set(n.loc[n.VERSIUNE_CAEN == "3", "CLASA"].str.strip())
    cw = pd.read_csv(DATA / "caen" / "caen_rev2_rev3_crosswalk.csv", dtype=str)
    m23 = cw[cw.n_rev3_per_rev2 == "1"].set_index("caen_rev2")["caen_rev3"].to_dict()
    m32 = cw[cw.n_rev2_per_rev3 == "1"].set_index("caen_rev3")["caen_rev2"].to_dict()
    ver = pd.Series("rev2", index=p.index)
    y25 = p.year >= 2025
    c = p.caen
    ver[y25 & c.isin(r3) & ~c.isin(r2)] = "rev3"
    ver[y25 & c.isin(r3) & c.isin(r2)] = "ambiguous"
    prev = p[["cui", "year", "caen"]].assign(year=lambda d: d.year + 1).rename(columns={"caen": "caen_prev"})
    pp = p[["cui", "year"]].merge(prev, on=["cui", "year"], how="left")["caen_prev"].values
    ver[(ver == "ambiguous") & (c.values == pp)] = "rev2 (ambiguous, = previous-year code)"
    p["caen_version"] = ver
    p["caen_rev2"] = np.where(ver == "rev3", c.map(m32), np.where(ver == "ambiguous", np.nan, c))
    p["caen_rev3"] = np.where(ver == "rev3", c, np.where(ver == "ambiguous", np.nan, c.map(m23)))
    return p


def main():
    chosen = choose_files()
    chosen.to_csv(META / "panel_files_chosen.csv", index=False)
    print(chosen.to_string())
    fx = pd.read_csv(DATA / "bnr" / "eur_ron_bnr.csv").set_index("year")["eur_ron_year_end"]
    maps = []
    for r in chosen.itertuples():
        for code, var in label_map(ROOT / r.spec).items():
            maps.append(dict(filer_type=r.filer_type, year=r.year, code=code, variable=var))
    pd.DataFrame(maps).to_csv(META / "column_mapping.csv", index=False)
    p = pd.concat([load_one(r) for r in chosen.itertuples()], ignore_index=True)
    p["cui"] = pd.to_numeric(p["cui"], errors="coerce").astype("Int64")
    p["caen"] = p["caen"].str.zfill(4).where(p["caen"].notna())
    # impossible values (reporting errors) → missing; counts saved in meta/removed_values.csv
    bad = {"employees": (p["employees"] < 0) | (p["employees"] > 100_000)}
    for v in ("turnover", "total_revenue", "total_expenses", "current_assets", "fixed_assets"):
        bad[v] = p[v].abs() >= 1e13
    pd.DataFrame([dict(variable=k, rule="employees<0 or >100000" if k == "employees" else "|value|>=1e13 lei",
                       n=int(m.sum()), cui_year="; ".join(f"{c}/{a}" for c, a in p.loc[m, ["cui", "year"]].values[:20]))
                  for k, m in bad.items()]).to_csv(META / "removed_values.csv", index=False)
    for k, m in bad.items():
        p.loc[m, k] = np.nan
    p["eur_ron"] = p["year"].map(fx)
    for v in EUR_VARS:
        p[v + "_eur"] = p[v] / p["eur_ron"]
    p["net_result"] = p["net_profit"].fillna(0) - p["net_loss"].fillna(0)
    p["net_result_eur"] = p["net_result"] / p["eur_ron"]
    # duplicate CUI×year: report them and keep the record with the highest total revenue
    p["dup_flag"] = p.duplicated(["cui", "year"], keep=False)
    dup_stats = p[p.dup_flag].groupby("year").agg(n_rows=("cui", "size"), n_cui=("cui", "nunique"))
    dup_stats.to_csv(META / "duplicates_cui_year.csv")
    p = p.sort_values("total_revenue", ascending=False).drop_duplicates(["cui", "year"]).sort_values(["cui", "year"])
    p = harmonize_caen(p.reset_index(drop=True))
    print(p[p.year == 2025].caen_version.value_counts(normalize=True).round(4).to_dict())
    out = DATA / "panel"
    out.mkdir(exist_ok=True)
    p.to_parquet(out / "firm_panel.parquet", index=False)
    print(p.groupby(["year", "filer_type"]).size().unstack())
    print("duplicates:", dup_stats.to_string())


if __name__ == "__main__":
    main()
