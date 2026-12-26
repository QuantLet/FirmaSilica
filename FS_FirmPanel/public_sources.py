"""Builds the two tables that assemble.py reads, from public files: the financial statements that the Ministry of Finance
publishes on data.gov.ro, one row per firm and year, and the register of taxpayers published there, one row per firm and
snapshot, with the tax each firm is registered for.

usage: python public_sources.py download ROOT     fetches the public files into ROOT (about 13 GB)
       python public_sources.py late ROOT         asks the service of the tax administration for statements filed late
       python public_sources.py build ROOT OUT    writes statements.parquet, register.parquet and first_release_<y>.parquet

Sources
  statements   data.gov.ro, datasets "situatii_financiare" of the Ministry of Finance: one file per type of filer and
               year, with a file that names its columns. A year is published several times; statement_files.csv lists
               the file used for each type and year, the largest one, which includes the firms that filed late.
  late filers  the releases of 2021, 2022, 2023 and 2025 lack firms that filed late. The service
               webservicesp.anaf.ro/bilant returns the same twenty indicators for one firm and year. It is asked for
               every firm absent from the release of a year that filed the year before or the year after (for 2025, the
               year before); a firm for which it returns a non-zero indicator is added.
  register     data.gov.ro, datasets "date de identificare platitori" and "informatii fiscale": yearly snapshots from
               2018 to 2026 with the taxes each taxpayer is registered for. register_files.csv lists the files used.
               From 2018 to 2021 a tax is given by the date from which it runs, later by yes or no.
  exchange     curs.bnr.ro, reference rate of the National Bank of Romania, last banking day of each year.
  activities   activity_codes.csv, the official correspondence between the two revisions of the activity classification
               (National Institute of Statistics), and activity_classes.csv, the classes of each revision (Trade
               Register nomenclature). The statements of 2025 mix the two revisions.
  first release  first_release_files.csv lists the files of the statements of 2021, 2023 and 2024 as first published,
               the accounts available at the forecast dates of 2023, 2025 and 2026.

The files on data.gov.ro can be replaced by the publisher; the lists name the files by the first eight characters of the
resource identifier and the file name, as downloaded for the paper."""
import csv
import io
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
API = "https://data.gov.ro/api/3/action/"; NBR = "https://curs.bnr.ro/files/xml/years/nbrfxrates{}.xml"; SERVICE = "https://webservicesp.anaf.ro/bilant"
YEARS = range(2014, 2026); LATE_YEARS = (2021, 2022, 2023, 2025); RESPONSES = "anaf/raw/bilant_api/responses.jsonl"
LABELS = [(r"^active imobilizate", "fixed_assets"), (r"^active circulante", "current_assets"), (r"^stocuri", "inventories"), (r"^creante", "receivables"),
          (r"^casa si conturi", "cash"), (r"^cheltuieli in avans", "prepaid_expenses"), (r"^datorii", "liabilities"), (r"^venituri in avans", "deferred_income"),
          (r"^provizioane", "provisions"), (r"^capitaluri", "equity"), (r"^capital( subscris)?$|^capital subscris", "subscribed_capital"),
          (r"^patrimoniul regiei", "state_enterprise_assets"), (r"^patrimoniul public", "public_property"), (r"^cifra de afaceri", "turnover"),
          (r"^venituri totale", "total_revenue"), (r"^cheltuieli totale", "total_expenses"), (r"^profit(ul)? brut", "gross_profit"), (r"^pierder(e|ea) bruta", "gross_loss"),
          (r"^profit(ul)? net", "net_profit"), (r"^pierder(e|ea) neta", "net_loss"), (r"^numar(ul)? mediu de salariati", "employees")]
INDICATORS = {"I1": "fixed_assets", "I2": "current_assets", "I3": "inventories", "I4": "receivables", "I5": "cash", "I6": "prepaid_expenses", "I7": "liabilities",
              "I8": "deferred_income", "I9": "provisions", "I10": "equity", "I11": "subscribed_capital", "I12": "state_enterprise_assets", "I13": "turnover",
              "I14": "total_revenue", "I15": "total_expenses", "I16": "gross_profit", "I17": "gross_loss", "I18": "net_profit", "I19": "net_loss", "I20": "employees"}
KEEP = ["firm", "year", "filer_type", "activity", "activity_rev2", "turnover", "total_revenue", "gross_profit", "gross_loss", "net_profit", "net_loss", "employees", "eur_ron"]
REGISTER = {"cod_fiscal": "firm", "imp_100": "profit_tax", "imp_120": "micro_tax", "tip_unitate": "unit_type"}
NO_HEADER = ("cod_fiscal,nume,loc,str,nr,di,dp,fax,sect,tel,jud_com,nr_com,an_com,act_aut,tva,sfarsit,cp,data_stare,stare,judet,imp_100,imp_120,imp_200,imp_410,imp_416,"
             "imp_420,imp_423,imp_430,imp_439,imp_500,imp_602,imp_701,imp_710,imp_755,imp_756,bilanturi,imp_412,imp_480,imp_432").split(",")


# ---- download

def api(action, **params):
    import requests
    for k in range(6):
        try:
            r = requests.get(API + action, params=params, timeout=120); r.raise_for_status(); return r.json()["result"]
        except Exception as e:  # noqa: BLE001
            print(f"  {action}: {e}; retry {k}", flush=True); time.sleep(5 * (k + 1))
    raise RuntimeError(action)


def fetch(url, dest):
    """Download with resume."""
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True); part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists(): return
    for attempt in range(30):
        have = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=(30, 300)) as r:
                if r.status_code == 416: break
                r.raise_for_status()
                with open(part, "ab" if (have and r.status_code == 206) else "wb") as f:
                    for chunk in r.iter_content(1 << 20): f.write(chunk)
                break
        except Exception as e:  # noqa: BLE001
            print(f"  {dest.name}: {e}; retry {attempt}", flush=True); time.sleep(min(60, 5 * (attempt + 1)))
    else:
        raise RuntimeError(url)
    part.rename(dest)


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def download(root):
    """Statements and register from data.gov.ro, each file saved as <first eight characters of its identifier>_<name>;
    exchange rates from the National Bank."""
    root = Path(root)
    statements = [p for p in api("package_search", q="situatii financiare", rows=200)["results"] if p["name"].startswith("situatii_financiare")]
    taxpayers = [p for p in api("package_search", q="date identificare platitori", rows=100)["results"]
                 if p["organization"]["name"] == "mfp" and ("identificare" in p["name"] or "informatii_fiscale" in p["name"])]
    for folder, packages in (("mf", statements), ("anaf/raw", taxpayers)):
        for p in packages:
            for r in p["resources"]:
                name = r["url"].split("/")[-1]
                if name: print("->", p["name"], name, flush=True); fetch(r["url"], root / folder / p["name"] / f"{r['id'][:8]}_{safe(name)}")
    for y in range(2013, 2026): fetch(NBR.format(y), root / "bnr" / f"nbrfxrates{y}.xml")


# ---- statements

def sniff(path):
    raw = open(path, "rb").read(200_000)
    try: raw.decode("utf-8"); enc = "utf-8"
    except UnicodeDecodeError: enc = "cp1250"
    first = raw.decode(enc, errors="replace").splitlines()[0]
    return enc, max([",", ";", "\t", "|"], key=first.count), first


def plain(s):
    return re.sub(r"\s+", " ", s.translate(str.maketrans("ăâîșşțţĂÂÎȘŞȚŢ", "aaisstt" "AAISSTT"))).strip().lower()


def columns(specification):
    """Code of each column -> variable, from the file that names the columns (the codes differ across years and types)."""
    enc, _, _ = sniff(specification); out = {}
    for line in open(specification, encoding=enc, errors="replace").read().splitlines():
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 2 or not parts[1]: continue
        label, code = plain(parts[0]), parts[1].lower()
        if code.isdigit(): code = "i" + code
        if code in ("cui", "caen"): out[code.upper()] = code; continue
        out[code.upper()] = next((v for pat, v in LABELS if re.search(pat, label)), None)
    net_loss = [c for c, v in out.items() if v == "net_loss"]
    if len(net_loss) == 2:   # 2014 and 2015, one type of filer: the row between gross profit and net profit is the gross loss
        out[min(net_loss, key=lambda c: int(c[1:]))] = "gross_loss"
    return out


def exchange_rates(root):
    out = {}
    for y in range(2013, 2026):
        ns = {"b": "http://www.bnr.ro/xsd"}; days = []
        for c in ET.parse(Path(root) / "bnr" / f"nbrfxrates{y}.xml").getroot().findall(".//b:Cube", ns):
            eur = [r for r in c.findall("b:Rate", ns) if r.get("currency") == "EUR"]
            if eur: days.append((c.get("date"), float(eur[0].text)))
        out[y] = max(days)[1]
    return pd.Series(out)


def release(root):
    """Statements as published: the listed file of each type of filer and year, variables named, impossible values set to
    missing, one row per firm and year (the one with the highest revenue)."""
    root = Path(root); parts = []
    for r in pd.read_csv(HERE / "statement_files.csv").itertuples():
        path = root / "mf" / r.package / r.file; enc, sep, header = sniff(path); names = columns(root / "mf" / r.specification_package / r.specification)
        d = pd.read_csv(path, sep=sep, encoding=enc, dtype=str, on_bad_lines="warn"); d.columns = [c.strip().upper() for c in d.columns]
        d = d[[c for c in d.columns if names.get(c)]].rename(columns=names)
        for c in d.columns: d[c] = d[c].str.strip() if c in ("cui", "caen") else pd.to_numeric(d[c].str.strip().str.replace(" ", ""), errors="coerce")
        d["filer_type"] = r.filer_type; d["year"] = r.year; parts.append(d); print("read", r.filer_type, r.year, len(d), flush=True)
    p = pd.concat(parts, ignore_index=True); p["cui"] = pd.to_numeric(p["cui"], errors="coerce").astype("Int64"); p["caen"] = p["caen"].str.zfill(4).where(p["caen"].notna())
    clean(p); p["eur_ron"] = p.year.map(exchange_rates(root))
    return p.sort_values("total_revenue", ascending=False).drop_duplicates(["cui", "year"]).sort_values(["cui", "year"]).reset_index(drop=True)


def clean(p):
    p.loc[(p.employees < 0) | (p.employees > 100_000), "employees"] = np.nan
    for v in ("turnover", "total_revenue", "total_expenses", "current_assets", "fixed_assets"): p.loc[p[v].abs() >= 1e13, v] = np.nan


def late_targets(p):
    """Firm and year to ask the service for: absent from the release of the year, filed the year before or the year after."""
    by = p.groupby("year").cui.apply(lambda s: set(s.dropna().astype(int))).to_dict(); rows = []
    for y in LATE_YEARS:
        rows += [(c, y) for c in sorted((by[y - 1] | by.get(y + 1, set())) - by[y])]
    return rows


def ask(root):
    """One firm per request, at most one request a second; the answers are appended to a file, so a run can be resumed."""
    import requests
    f = Path(root) / RESPONSES; f.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["cui"], r["year"]) for r in map(json.loads, open(f))} if f.exists() else set()
    with open(f, "a") as out:
        for cui, year in late_targets(release(root)):
            if (cui, year) in done: continue
            start = time.time()
            for attempt in range(6):
                try:
                    resp = requests.get(SERVICE, params={"an": year, "cui": cui}, timeout=60)
                    if resp.status_code == 200: break
                except requests.RequestException:
                    pass
                time.sleep(2 ** attempt)
            else:
                continue
            body = resp.json() if "json" in resp.headers.get("content-type", "") else {}
            out.write(json.dumps({"group": "missing", "cui": cui, "year": year, "body": body}) + "\n"); time.sleep(max(0., 1. - (time.time() - start)))


def late(root, p):
    """Rows for the firms and years that the service returned with a non-zero indicator and that the release lacks."""
    rows = []
    for line in open(Path(root) / RESPONSES):
        try: r = json.loads(line)
        except json.JSONDecodeError: continue
        if r["group"].startswith("control"): continue
        ind = {x.get("indicator"): x.get("val_indicator") for x in (r["body"].get("i") or [])}; vals = [v for v in ind.values() if isinstance(v, (int, float))]
        if vals and any(v != 0 for v in vals):
            rows.append(dict(cui=r["cui"], year=r["year"], caen=str(r["body"].get("caen")).zfill(4) if r["body"].get("caen") not in (None, "", 0) else None, **{col: ind.get(k) for k, col in INDICATORS.items()}))
    d = pd.DataFrame(rows).drop_duplicates(["cui", "year"]); d = d.merge(p[["cui", "year"]].assign(_in=1), on=["cui", "year"], how="left")
    d = d[d._in.isna()].drop(columns="_in"); d["cui"] = d.cui.astype("Int64"); d["filer_type"] = "ANAF"; clean(d); d["eur_ron"] = d.year.map(exchange_rates(root))
    return d


def activity_revision(p):
    """Activity code in the second revision of the classification. The statements of 2025 mix the second and the third
    revision: a code that exists only in the third is converted where it comes from a single class of the second; a code
    that exists in both is kept if the firm had the same code the year before, else left missing."""
    n = pd.read_csv(HERE / "activity_classes.csv", dtype=str); r2 = set(n.loc[n.revision == "2", "code"]); r3 = set(n.loc[n.revision == "3", "code"])
    cw = pd.read_csv(HERE / "activity_codes.csv", dtype=str); back = cw[cw.rev2_classes_of_rev3 == "1"].set_index("caen_rev3")["caen_rev2"].to_dict()
    version = pd.Series("rev2", index=p.index); late_ = p.year >= 2025; c = p.caen
    version[late_ & c.isin(r3) & ~c.isin(r2)] = "rev3"; version[late_ & c.isin(r3) & c.isin(r2)] = "ambiguous"
    before = p[["cui", "year", "caen"]].assign(year=lambda d: d.year + 1).rename(columns={"caen": "before"})
    version[(version == "ambiguous") & (c.values == p[["cui", "year"]].merge(before, on=["cui", "year"], how="left")["before"].values)] = "same as the year before"
    return np.where(version == "rev3", c.map(back), np.where(version == "ambiguous", np.nan, c))


def statements(root):
    p = release(root); a = late(root, p)
    p = pd.concat([p, a.reindex(columns=p.columns)], ignore_index=True).sort_values(["cui", "year"]).reset_index(drop=True)
    p["activity_rev2"] = activity_revision(p)
    return p.rename(columns=dict(cui="firm", caen="activity")).astype({"firm": "int64"})[KEEP]


# ---- register of taxpayers

def code(c):
    c = re.sub(r"[^a-z0-9_]", "", c.strip().lower())
    return re.sub(r"^(imp|cont|accize)_?(\d+)$", r"imp_\2", c)


def read_register(raw):
    head = raw[:5000]
    try: head.decode("utf-8"); enc = "utf-8-sig"
    except UnicodeDecodeError: enc = "cp1250"
    first = head.decode(enc, errors="replace").splitlines()[0]; sep = max(["^", "|", ","], key=first.count); txt = raw.decode(enc, errors="replace")
    if "cod_fiscal" not in first.lower():   # the county files of 2018 and 2019 have no header
        d = pd.read_csv(io.StringIO(txt), sep=sep, header=None, dtype=str, on_bad_lines="skip", usecols=range(len(NO_HEADER)), names=NO_HEADER, engine="python")
    else:
        want = [i for i, c in enumerate(first.split(sep)) if code(c) in REGISTER]
        d = pd.read_csv(io.StringIO(txt), sep=sep, dtype=str, on_bad_lines="skip", usecols=want, index_col=False, quoting=csv.QUOTE_MINIMAL if sep == "," else csv.QUOTE_NONE)
    d.columns = [code(c) for c in d.columns]
    return d[[c for c in REGISTER if c in d.columns]].rename(columns=REGISTER) if "imp_100" in d.columns else None


def register(root):
    """One row per firm and snapshot: registered for the microenterprise tax, for the profit tax, and from 2018 to 2021
    the date from which each runs. Head offices only."""
    out = []
    for (year, package), g in pd.read_csv(HERE / "register_files.csv").groupby(["year", "package"]):
        parts = []
        for name in g.file:
            path = Path(root) / "anaf/raw" / package / name
            if path.suffix.lower() == ".zip":
                with zipfile.ZipFile(path) as z: parts += [read_register(z.read(n)) for n in z.namelist() if not n.endswith("/")]
            else: parts.append(read_register(path.read_bytes()))
        d = pd.concat([x for x in parts if x is not None], ignore_index=True)
        d["firm"] = pd.to_numeric(d.firm.str.strip().str.strip('"'), errors="coerce").astype("Int64"); d["year"] = year
        for c in ("profit_tax", "micro_tax"):
            raw = d[c].str.strip(); d[c] = ~raw.fillna("").str.strip().str.upper().isin(["", "NU", "NULL", "-"]); d[c + "_date"] = pd.to_datetime(raw, format="%d-%m-%Y", errors="coerce")
        if "unit_type" in d: d = d[d.unit_type.fillna("Sediu central").str.contains("central", case=False)]
        out.append(d.drop(columns="unit_type", errors="ignore")); print("register", year, len(d), flush=True)
    a = pd.concat(out, ignore_index=True).dropna(subset=["firm"]).drop_duplicates(["firm", "year"])
    return a.astype({"firm": "int64"})[["firm", "year", "micro_tax", "profit_tax", "micro_tax_date", "profit_tax_date"]]


def first_release(root, year):
    g = pd.read_csv(HERE / "first_release_files.csv").query("year == @year"); parts = []
    for r in g.itertuples():
        c = pd.read_csv(Path(root) / "mf" / r.package / r.file, usecols=["CUI", "CAEN", "I14", "I16", "I17", "I20"], encoding="latin-1", dtype=str)
        parts.append(c.apply(pd.to_numeric, errors="coerce").dropna(subset=["CUI"]))
    a = pd.concat(parts).astype({"CUI": "int64"})
    return a.rename(columns=dict(CUI="firm", CAEN="activity", I14="total_revenue", I16="gross_profit", I17="gross_loss", I20="employees"))


def build(root, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    statements(root).to_parquet(out / "statements.parquet", index=False); register(root).to_parquet(out / "register.parquet", index=False)
    for y in (2021, 2023, 2024): first_release(root, y).to_parquet(out / f"first_release_{y}.parquet", index=False)
    print("written to", out)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "download": download(sys.argv[2])
    elif step == "late": ask(sys.argv[2])
    elif step == "build": build(sys.argv[2], sys.argv[3])
