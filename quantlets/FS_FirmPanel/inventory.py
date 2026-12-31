"""Inventory of the Ministry of Finance files: filer type × fiscal year, versions, encoding, separator,
columns, row counts, CUI uniqueness; column specifications and the legend files.

Usage: python -m firmsim.inventory  → date_firmsim/meta/inventory_*.csv and meta/legends.txt
"""
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# FIRMSIM_DATA selects another data root, e.g. date_firmsim_v2 (panel with ANAF late filers; firmsim.panel_v2)
DATA = Path(os.environ["FIRMSIM_DATA"]) if os.environ.get("FIRMSIM_DATA") else ROOT / "date_firmsim"
META = DATA / "meta"

# filer type from the file name; fiscal year = last 4-digit year in the name (not the dataset title)
TYPE_RE = re.compile(r"(bl_?bs_?sl|uu|ir|vs|inst_?(?:it_)?(?:de_)?credit|instdecredit|ip_?ieme|asig|brok|pensii|sif|vm"
                     r"|ong|banci|fond_?garantare|web(?=\d{4}))", re.I)
YEAR_RE = re.compile(r"(20\d{2})(?!.*20\d{2})")


def classify(fname):
    base = fname.split("_", 1)[1].lower().replace("-", "_")  # drop the resource-id prefix
    m = TYPE_RE.search(base)
    y = YEAR_RE.search(base)
    if not m or not y:
        return None, None
    t = re.sub(r"_", "", m.group(1).lower())
    t = {"blbssl": "BL_BS_SL", "uu": "UU", "ir": "IR", "vs": "VS", "ipieme": "IP_IEME"}.get(t, t.upper())
    if t.startswith("INST"):
        t = "INST_CREDIT"
    if t == "WEB":
        t = "WEB(generic)"
    return t, int(y.group(1))


def sniff(path, nbytes=200_000):
    raw = open(path, "rb").read(nbytes)
    try:
        raw.decode("utf-8")
        enc = "utf-8"
    except UnicodeDecodeError:
        enc = "cp1250"
    txt = raw.decode(enc, errors="replace")
    first = txt.splitlines()[0] if txt else ""
    sep = max([",", ";", "\t", "|"], key=first.count)
    return enc, sep, first


def read_spec(path):
    """Specification files: 'label;code' per line (cp1250, ';')."""
    enc, _, _ = sniff(path)
    rows = []
    for line in open(path, encoding=enc, errors="replace").read().splitlines():
        parts = [p.strip() for p in line.split(";")]
        if len(parts) >= 2 and parts[1]:
            rows.append((parts[0], parts[1].lower()))
    return rows


def load_manifest():
    m = pd.read_csv(META / "manifest.csv")
    m["fname"] = m["local"].map(lambda s: Path(s).name)
    m["ts"] = pd.to_datetime(m["last_modified"].fillna(m["created"]), format="mixed")
    return m


def main():
    man = load_manifest()
    man = man[man.status == "ok"]
    recs = []
    for _, r in man.iterrows():
        p = ROOT / r["local"]
        if not str(p).startswith(str(DATA / "mf")):
            continue
        t, y = classify(p.name)
        recs.append(dict(package=r["package"], file=p.name, ext=p.suffix.lower(), filer_type=t, year=y,
                         bytes=r["bytes"], local=r["local"], resource_name=r["resource_name"]))
    inv = pd.DataFrame(recs)

    # data files: .txt with a CUI header
    out = []
    for _, r in inv[inv.ext == ".txt"].iterrows():
        p = ROOT / r["local"]
        enc, sep, header = sniff(p)
        cols = [c.strip().upper() for c in header.split(sep)]
        is_data = bool(cols) and cols[0] == "CUI"
        d = dict(r)
        d.update(encoding=enc, sep=sep, ncols=len(cols), columns=" ".join(cols), is_data=is_data)
        if is_data and r["filer_type"] in ("BL_BS_SL", "UU", "IR", "WEB(generic)"):
            df = pd.read_csv(p, sep=sep, encoding=enc, dtype=str, usecols=[0], on_bad_lines="warn")
            cui = df.iloc[:, 0].str.strip()
            d.update(nrows=len(df), n_cui_unique=cui.nunique(), n_cui_duplicated=int((cui.value_counts() > 1).sum()))
        out.append(d)
    data = pd.DataFrame(out)
    data.to_csv(META / "inventory_data_files.csv", index=False)

    # .csv specifications
    specs = []
    for _, r in inv[inv.ext == ".csv"].iterrows():
        for label, code in read_spec(ROOT / r["local"]):
            specs.append(dict(package=r["package"], file=r["file"], filer_type=r["filer_type"], year=r["year"],
                              code=code, label_ro=label))
    pd.DataFrame(specs).to_csv(META / "inventory_specifications.csv", index=False)

    # legend files ("DESCRIERE FISIERE WEB BILANT")
    with open(META / "legends.txt", "w", encoding="utf-8") as f:
        for _, r in inv[inv.file.str.contains("descriere", case=False)].iterrows():
            enc, _, _ = sniff(ROOT / r["local"])
            f.write(f"=== {r['package']} {r['file']}\n{open(ROOT / r['local'], encoding=enc).read()}\n")
    print(data[data.is_data & data.filer_type.isin(["BL_BS_SL", "UU", "IR"])]
          [["package", "file", "filer_type", "year", "encoding", "sep", "ncols", "nrows", "n_cui_unique",
            "n_cui_duplicated"]].sort_values(["filer_type", "year", "package"]).to_string())


if __name__ == "__main__":
    main()
