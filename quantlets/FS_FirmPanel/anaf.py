"""Ministry of Finance "Taxpayer identification data" (data.gov.ro): the fiscal vector per tax ID, annual snapshots 2018–2026.

Key fields: IMP120 = microenterprise income tax, IMP100 = profit tax, IMP602 = wage income tax,
CONT480 = employer work-insurance contribution, TVA = VAT registration, STARE = status.
2018–2021 files: value is "NU" or the registration date (dd-mm-yyyy); 2022+: DA/NU (yes/no).

Usage: python -m firmsim.anaf download | panel
"""
import csv
import io
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

from firmsim.download import api, fetch, safe
from firmsim.inventory import DATA

OUT = DATA / "anaf"
COLS = {"cod_fiscal": "cui", "imp_100": "profit_tax", "imp_120": "micro_tax", "imp_602": "wage_tax",
        "imp_480": "work_insurance", "tva": "vat", "stare": "status", "tip_contrib": "taxpayer_type",
        "data_radiere": "deregistration_date", "cod_fiscal_parinte": "parent_cui", "tip_unitate": "unit_type"}
FLAGS = ("profit_tax", "micro_tax", "wage_tax", "work_insurance", "vat")
SKIP = re.compile(r"test|doc1|\.docx?$", re.I)
# 2018/2019 county files have no header; column order is the one documented in the 2020 explicatii.csv
NO_HEADER_COLS = ("cod_fiscal,nume,loc,str,nr,di,dp,fax,sect,tel,jud_com,nr_com,an_com,act_aut,tva,sfarsit,cp,"
                  "data_stare,stare,judet,imp_100,imp_120,imp_200,imp_410,imp_416,imp_420,imp_423,imp_430,imp_439,"
                  "imp_500,imp_602,imp_701,imp_710,imp_755,imp_756,bilanturi,imp_412,imp_480,imp_432").split(",")


def packages():
    res = api("package_search", q="date identificare platitori", rows=100)["results"]
    return [p for p in res if p["organization"]["name"] == "mfp"
            and ("identificare" in p["name"] or "informatii_fiscale" in p["name"])]


def download():
    rows = []
    for p in packages():
        for r in p["resources"]:
            fn = r["url"].split("/")[-1]
            if not fn or SKIP.search(fn):
                continue
            dest = OUT / "raw" / p["name"] / f"{r['id'][:8]}_{safe(fn)}"
            print("->", p["name"], fn, r.get("size"), flush=True)
            size = fetch(r["url"], dest)
            rows.append(dict(package=p["name"], title=p["title"], resource=r["name"], url=r["url"],
                             ckan_size=r.get("size"), bytes=size, local=str(dest)))
    pd.DataFrame(rows).to_csv(OUT / "manifest_anaf.csv", index=False)


def snapshot_year(pkg):
    return int(re.search(r"(20\d{2})", pkg).group(1))


def _norm(c):
    """IMP120 / imp_120 / CONT480 -> imp_120 / imp_480."""
    c = re.sub(r"[^a-z0-9_]", "", c.strip().lower())
    return re.sub(r"^(imp|cont|accize)_?(\d+)$", r"imp_\2", c)


def read_any(path):
    """Read a file (or every member of a zip archive); return a DataFrame with the columns in COLS."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            parts = [read_bytes(z.read(n), n) for n in z.namelist() if not n.endswith("/")]
        parts = [p for p in parts if p is not None]
        return pd.concat(parts, ignore_index=True) if parts else None
    return read_bytes(path.read_bytes(), path.name)


def read_bytes(raw, name):
    head = raw[:5000]
    try:
        head.decode("utf-8")
        enc = "utf-8-sig"
    except UnicodeDecodeError:
        enc = "cp1250"
    first = head.decode(enc, errors="replace").splitlines()[0]
    sep = max(["^", "|", ","], key=first.count)  # 2018–2021 ',', 2022/2025/2026 '^', 2023/2024 '|'
    del head
    txt = raw.decode(enc, errors="replace")
    if "cod_fiscal" not in first.lower():
        df = pd.read_csv(io.StringIO(txt), sep=sep, header=None, dtype=str, on_bad_lines="skip",
                         usecols=range(len(NO_HEADER_COLS)), names=NO_HEADER_COLS, engine="python")
    else:
        hdr = [_norm(c) for c in first.split(sep)]
        want = [i for i, c in enumerate(hdr) if c in COLS]
        # index_col=False: some vintages end every data row with a trailing separator
        df = pd.read_csv(io.StringIO(txt), sep=sep, dtype=str, on_bad_lines="skip", usecols=want, index_col=False,
                         quoting=csv.QUOTE_MINIMAL if sep == "," else csv.QUOTE_NONE)
    df.columns = [_norm(c) for c in df.columns]
    if "imp_100" not in df.columns:
        print("  !", name, "has no IMP100; columns:", list(df.columns)[:12])
        return None
    keep = {c: COLS[c] for c in COLS if c in df.columns}
    return df[list(keep)].rename(columns=keep)


def is_set(s):
    s = s.fillna("").str.strip().str.upper()
    return ~s.isin(["", "NU", "NULL", "-"])


def select_files(g):
    files = [Path(p) for p in g.local if not re.search(r"explicatii|nom_imozite", p)]
    # 2026: only the July "actualizat" re-publications; elsewhere, where identical .csv/.txt pairs exist, only .csv
    if any("actualizat" in f.name for f in files):
        return [f for f in files if "actualizat" in f.name]
    if any("csv" in f.name.lower() for f in files):
        return [f for f in files if "csv" in f.name.lower()]
    return files


def build_panel():
    man = pd.read_csv(OUT / "manifest_anaf.csv")
    snaps = []
    for pkg, g in man.groupby("package"):
        y = snapshot_year(pkg)
        parts = []
        for f in select_files(g):
            d = read_any(f)
            if d is not None:
                parts.append(d)
                print(f"  {y} {f.name}: {len(d):,}", flush=True)
        d = pd.concat(parts, ignore_index=True)
        d["cui"] = pd.to_numeric(d["cui"].str.strip().str.strip('"'), errors="coerce").astype("Int64")
        d["snapshot_year"] = y
        d["package"] = pkg
        for c in FLAGS:
            if c in d:
                raw = d[c].str.strip()
                d[c] = is_set(raw)
                if c in ("micro_tax", "profit_tax"):
                    d[c + "_date"] = pd.to_datetime(raw, format="%d-%m-%Y", errors="coerce")
        if "unit_type" in d:  # head office only (no branches)
            d = d[d.unit_type.fillna("Sediu central").str.contains("central", case=False)]
        snaps.append(d)
    a = pd.concat(snaps, ignore_index=True)
    a = a.dropna(subset=["cui"]).drop_duplicates(["cui", "snapshot_year"])
    keep = ["cui", "snapshot_year", "package", *FLAGS, "status", "taxpayer_type", "micro_tax_date", "profit_tax_date"]
    a = a[[c for c in keep if c in a]]
    a.to_parquet(OUT / "fiscal_vector.parquet", index=False)
    summ = a.groupby("snapshot_year").agg(n=("cui", "size"), micro=("micro_tax", "sum"),
                                          profit=("profit_tax", "sum"),
                                          both=("micro_tax", lambda s: (s & a.loc[s.index, "profit_tax"]).sum()))
    summ.to_csv(OUT / "fiscal_vector_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    {"download": download, "panel": build_panel}[sys.argv[1]]()
