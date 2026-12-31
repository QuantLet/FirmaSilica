"""Macro and parallel-policy variables for the Romanian microenterprise tax project.

Downloads official time series and rebuilds tidy CSVs in date_firmsim/macro/:

  macro_annual.csv         year, variable, value, unit, source_url
  macro_sector_annual.csv  year, nace_section, variable, value, unit, source_url
  macro_monthly.csv        year, month, variable, value, unit, source_url
  parallel_policies.csv    year, parameter, value, effective_date, legal_act, source_url, verified

Sources (all fetched live, nothing hardcoded except legal parameters):
  * Eurostat dissemination API (HICP, national accounts, business demography)
    https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset}
  * INS TEMPO-Online JSON API (CPI, average gross earnings)
    http://statistici.insse.ro:8077/tempo-ins/matrix/{code}  (metadata)
    http://statistici.insse.ro:8077/tempo-ins/pivot           (data, POST)
  * National Bank of Romania interactive database (policy rate, ROBOR 3M)
    https://www.bnr.ro/idbfiles?indicatori=<zlib+base64(code)>&format=CSV
  * Legal parameters (parallel policies) are hardcoded in POLICIES below, each row
    with its source URL(s); rows that could not be verified carry verified=no and
    source_url=UNVERIFIED.

EUR/RON rates are NOT rebuilt here (see firmsim/bnr.py -> date_firmsim/bnr/eur_ron_bnr.csv).

Run: python -m firmsim.macro
"""
import base64
import csv
import datetime as dt
import io
import re
import zlib

import pandas as pd
import requests

from firmsim.inventory import DATA

OUT = DATA / "macro"
Y0, Y1 = 2013, 2026
UA = {"User-Agent": "Mozilla/5.0 (research; firmsim.macro)"}

# ----------------------------------------------------------------------------- Eurostat
ES_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
ES_BROWSER = "https://ec.europa.eu/eurostat/databrowser/view/{}/default/table"


def eurostat(dataset, **filters):
    """Return a long DataFrame (one column per dimension + value) from the JSON-stat API."""
    params = dict(filters, format="JSON", lang="EN")
    r = requests.get(ES_BASE + dataset, params=params, timeout=180)
    r.raise_for_status()
    d = r.json()
    dims, size = d["id"], d["size"]
    cats = [sorted(d["dimension"][k]["category"]["index"].items(), key=lambda x: x[1]) for k in dims]
    rows = []
    for key, v in d["value"].items():
        k, idx = int(key), []
        for s in reversed(size):
            idx.append(k % s)
            k //= s
        idx = idx[::-1]
        rows.append({**{dims[i]: cats[i][idx[i]][0] for i in range(len(dims))}, "value": v})
    return pd.DataFrame(rows)


def es_url(dataset, **filters):
    q = "&".join(f"{k}={v}" for k, v in filters.items())
    return f"{ES_BASE}{dataset}?{q}"


# ----------------------------------------------------------------------------- INS TEMPO
TEMPO = "http://statistici.insse.ro:8077/tempo-ins/"
# Since Sep 2026 the TEMPO server times out requests with Python's default User-Agent; a curl-like one is served.
TEMPO_HEADERS = {"User-Agent": "curl/8.7.1", "Accept": "*/*"}
TEMPO_VIEW = "http://statistici.insse.ro:8077/tempo-online/#/pages/tables/insse-table ({})"
RO_MONTHS = {m: i + 1 for i, m in enumerate(
    ["ianuarie", "februarie", "martie", "aprilie", "mai", "iunie", "iulie", "august",
     "septembrie", "octombrie", "noiembrie", "decembrie"])}


def tempo_meta(code):
    r = requests.get(TEMPO + "matrix/" + code, headers=TEMPO_HEADERS, timeout=120)
    r.raise_for_status()
    return r.json()


def tempo(code, selectors):
    """Query a TEMPO matrix.

    selectors: one callable per dimension, taking an option label and returning True to keep it.
    Returns DataFrame with columns d0..dn (labels) and value (float, NaN if missing).
    """
    meta = tempo_meta(code)
    dims = meta["dimensionsMap"]
    chosen = []
    for dim, sel in zip(dims, selectors):
        opts = [o for o in dim["options"] if sel(o["label"].strip())]
        assert opts, (code, dim["label"])
        chosen.append(opts)
    enc = ":".join(",".join(str(o["nomItemId"]) for o in opts) for opts in chosen)
    det = meta["details"]
    body = {"language": "ro", "encQuery": enc, "matCode": code, "matMaxDim": det["matMaxDim"],
            "matUMSpec": det["matUMSpec"], "matRegJ": det["matRegJ"]}
    r = requests.post(TEMPO + "pivot", json=body, headers=TEMPO_HEADERS, timeout=300)
    r.raise_for_status()
    lines = r.text.strip().splitlines()[1:]
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    # the pivot output drops commas inside labels -> compare comma-free, whitespace-normalised labels
    labels = [sorted({norm(o["label"].replace(",", " ")) for o in opts}, key=len, reverse=True) for opts in chosen]
    rows = []
    for ln in lines:
        rest, val = ln.rsplit(",", 1)
        rec, rest = {}, norm(rest)
        for i, labs in enumerate(labels):  # match labels by prefix
            lab = next(l for l in labs if rest.startswith(l))
            rec[f"d{i}"] = lab
            rest = rest[len(lab):].lstrip(" ,")
        val = val.strip()
        rec["value"] = float(val) if re.fullmatch(r"-?[0-9.]+", val) else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def month_of(label):
    m = re.match(r"Luna (\w+) (\d{4})", label)
    return int(m.group(2)), RO_MONTHS[m.group(1).lower()]


# ----------------------------------------------------------------------------- BNR IDB
BNR_IDB = "https://www.bnr.ro/idbfiles?indicatori={}&dfrom=01-01-{}&dto={}&period=all&format=CSV"


def bnr_idb(code, start=2010):
    enc = base64.urlsafe_b64encode(zlib.compress(f"{code},".encode())).decode()
    url = BNR_IDB.format(enc, start, dt.date.today().strftime("%d-%m-%Y"))
    r = requests.get(url, headers=UA, timeout=180)
    r.raise_for_status()
    text = r.content.decode("utf-8-sig")
    rows = [(a, b) for a, b in csv.reader(io.StringIO(text), delimiter=";")
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", a or "") and b]
    s = pd.Series({pd.Timestamp(a): float(b) for a, b in rows}).sort_index()
    return s, url


# ----------------------------------------------------------------------------- builders
def build(annual, sector, monthly):
    def A(year, var, val, unit, src):
        if Y0 <= int(year) <= Y1 and pd.notna(val):
            annual.append((int(year), var, round(float(val), 4), unit, src))

    def S(year, sec, var, val, unit, src):
        if Y0 <= int(year) <= Y1 and pd.notna(val):
            sector.append((int(year), sec, var, round(float(val), 4), unit, src))

    def M(year, month, var, val, unit, src):
        if Y0 <= int(year) <= Y1 and pd.notna(val):
            monthly.append((int(year), int(month), var, round(float(val), 4), unit, src))

    since = str(Y0 - 1)

    # 1. Inflation -----------------------------------------------------------
    f = dict(geo="RO", coicop="CP00", unit="RCH_A_AVG")
    for r in eurostat("prc_hicp_aind", **f, sinceTimePeriod=since).itertuples():
        A(r.time, "hicp_inflation_annual_avg", r.value, "% change of annual average index", es_url("prc_hicp_aind", **f))
    f = dict(geo="RO", coicop="CP00", unit="RCH_A")
    hm = eurostat("prc_hicp_manr", **f, sinceTimePeriod=since + "-01")
    for r in hm.itertuples():
        y, m = map(int, r.time.split("-"))
        M(y, m, "hicp_inflation_yoy", r.value, "% change vs same month previous year", es_url("prc_hicp_manr", **f))
        if m == 12:
            A(y, "hicp_inflation_dec_dec", r.value, "% change Dec/Dec", es_url("prc_hicp_manr", **f))

    # INS CPI: m/m indices (IPC102A) chained -> annual average and y/y; Dec/Dec from IPC102B
    sel_total = [lambda l: l == "Total", lambda l: int(l[-4:]) >= Y0 - 2, lambda l: True]
    ipc = tempo("IPC102A", sel_total)
    ipc[["y", "m"]] = ipc["d1"].apply(lambda l: pd.Series(month_of(l)))
    ipc = ipc.sort_values(["y", "m"]).reset_index(drop=True)
    ipc["idx"] = (ipc["value"] / 100).cumprod()
    src = TEMPO_VIEW.format("IPC102A")
    for r in ipc.itertuples():
        M(r.y, r.m, "cpi_ins_mom", r.value - 100, "% change vs previous month", src)
    ipc["yoy"] = (ipc["idx"] / ipc["idx"].shift(12) - 1) * 100
    for r in ipc.dropna(subset=["yoy"]).itertuples():
        M(r.y, r.m, "cpi_ins_yoy", r.yoy, "% change vs same month previous year (computed from chained IPC102A)", src)
    ann = ipc.groupby("y").agg(mean=("idx", "mean"), n=("idx", "size"))
    for y in ann.index[1:]:
        if ann.loc[y, "n"] == 12 and ann.loc[y - 1, "n"] == 12:
            A(y, "cpi_ins_annual_avg", (ann.loc[y, "mean"] / ann.loc[y - 1, "mean"] - 1) * 100,
              "% change of annual average index (computed from chained monthly IPC102A)", src)
    dec = tempo("IPC102B", [lambda l: l == "Total", lambda l: l.startswith("Luna decembrie") and int(l[-4:]) >= Y0, lambda l: True])
    for r in dec.itertuples():
        A(month_of(r.d1)[0], "cpi_ins_dec_dec", r.value - 100, "% change Dec/Dec", TEMPO_VIEW.format("IPC102B"))

    # 2. GDP and GVA -----------------------------------------------------------
    for unit, var, u in [("CLV_PCH_PRE", "gdp_real_growth", "% change vs previous year, chain-linked volumes"),
                         ("CP_MNAC", "gdp_nominal", "million RON, current prices"),
                         ("CP_MEUR", "gdp_nominal_eur", "million EUR, current prices")]:
        f = dict(geo="RO", na_item="B1GQ", unit=unit)
        for r in eurostat("nama_10_gdp", **f, sinceTimePeriod=since).itertuples():
            A(r.time, var, r.value, u, es_url("nama_10_gdp", **f))
    sections = list("ABCDEFGHIJKLMNOPQRSTU") + ["TOTAL"]
    for unit, var, u in [("CP_MNAC", "gva_nominal", "million RON, current prices"),
                         ("CLV20_MNAC", "gva_volume", "million RON, chain-linked volumes (2020)"),
                         ("CLV_PCH_PRE", "gva_real_growth", "% change vs previous year, chain-linked volumes")]:
        f = dict(geo="RO", na_item="B1G", unit=unit)
        g = eurostat("nama_10_a64", **f, sinceTimePeriod=since)
        for r in g[g.nace_r2.isin(sections)].itertuples():
            S(r.time, r.nace_r2, var, r.value, u, es_url("nama_10_a64", **f))
            if r.nace_r2 == "TOTAL":
                A(r.time, var + "_total", r.value, u, es_url("nama_10_a64", **f))

    # 3. Employment (national accounts) and earnings -------------------------
    f = dict(geo="RO", na_item="EMP_DC", unit="THS_PER")
    g = eurostat("nama_10_a64_e", **f, sinceTimePeriod=since)
    for r in g[g.nace_r2.isin(sections)].itertuples():
        S(r.time, r.nace_r2, "employment", r.value, "thousand persons (domestic concept)", es_url("nama_10_a64_e", **f))
        if r.nace_r2 == "TOTAL":
            A(r.time, "employment_total", r.value, "thousand persons (domestic concept)", es_url("nama_10_a64_e", **f))
    f = dict(geo="RO", na_item="SAL_DC", unit="THS_PER")
    g = eurostat("nama_10_a64_e", **f, sinceTimePeriod=since)
    for r in g[g.nace_r2.isin(sections)].itertuples():
        S(r.time, r.nace_r2, "employees", r.value, "thousand employees (domestic concept)", es_url("nama_10_a64_e", **f))

    is_sec = lambda l: l == "TOTAL" or re.match(r"^[A-U]\s", l) is not None
    sec_code = lambda l: "TOTAL" if l.startswith("TOTAL") else l[0]
    e = tempo("FOM107E", [is_sec, lambda l: l == "Total", lambda l: l == "TOTAL",
                          lambda l: int(l[-4:]) >= Y0, lambda l: True])
    src = TEMPO_VIEW.format("FOM107E")
    for r in e.itertuples():
        y = int(r.d3[-4:])
        S(y, sec_code(r.d0), "avg_gross_monthly_earnings", r.value, "RON per month (annual average, INS)", src)
        if r.d0 == "TOTAL":
            A(y, "avg_gross_monthly_earnings", r.value, "RON per month (annual average, INS)", src)
    # monthly series, total economy: CAEN Rev.2 (FOM107D) and, from 2025, CAEN Rev.3 (FOM107G)
    mon = {}
    for code, tot in [("FOM107D", "TOTAL"), ("FOM107G", "TOTAL ECONOMIE")]:
        d = tempo(code, [lambda l, t=tot: l == t, lambda l: int(l[-4:]) >= Y0, lambda l: True])
        for r in d.itertuples():
            y, m = month_of(r.d1)
            if pd.notna(r.value) and (y, m) not in mon:
                mon[(y, m)] = (r.value, TEMPO_VIEW.format(code))
    for (y, m), (v, s) in sorted(mon.items()):
        M(y, m, "avg_gross_monthly_earnings", v, "RON", s)
    have_annual = {a[0] for a in annual if a[1] == "avg_gross_monthly_earnings"}
    for y in sorted({k[0] for k in mon}):
        vals = [mon[(y, m)][0] for m in range(1, 13) if (y, m) in mon]
        if len(vals) == 12 and y not in have_annual:
            A(y, "avg_gross_monthly_earnings", sum(vals) / 12,
              "RON per month (mean of 12 monthly INS values; official annual not yet published)",
              TEMPO_VIEW.format("FOM107D") + " | " + TEMPO_VIEW.format("FOM107G"))

    # 4. NBR policy rate and ROBOR 3M ------------------------------------------
    pol, url = bnr_idb("BNRDOBO_DPM", 2003)  # decisions, value valid from date
    days = pd.date_range(f"{Y0 - 1}-01-01", dt.date.today())
    daily = pol.reindex(pol.index.union(days)).ffill().reindex(days)
    for y, s in daily.groupby(daily.index.year):
        A(y, "nbr_policy_rate_annual_avg", s.mean(),
          "% p.a., calendar-day weighted" + (" (year to date)" if y == dt.date.today().year else ""), url)
        if y < dt.date.today().year:
            A(y, "nbr_policy_rate_year_end", s.iloc[-1], "% p.a., 31 Dec", url)
    for (y, m), s in daily.groupby([daily.index.year, daily.index.month]):
        M(y, m, "nbr_policy_rate_end_month", s.iloc[-1], "% p.a.", url)
    for d, v in pol.items():
        if d.year >= Y0:
            M(d.year, d.month, "nbr_policy_rate_change_to", v, f"% p.a., effective {d.date()}", url)

    bor, url = bnr_idb("BBZ_BOR3M", Y0 - 1)
    for y, s in bor.groupby(bor.index.year):
        A(y, "robor_3m_annual_avg", s.mean(),
          "% p.a., mean of daily fixings" + (" (year to date)" if y == dt.date.today().year else ""), url)
        if y < dt.date.today().year:
            A(y, "robor_3m_year_end", s.iloc[-1], "% p.a., last fixing of the year", url)
    for (y, m), s in bor.groupby([bor.index.year, bor.index.month]):
        M(y, m, "robor_3m_avg", s.mean(), "% p.a., mean of daily fixings", url)

    # 6. Business demography (Eurostat; two datasets with different coverage) ---------
    f = dict(geo="RO", leg_form="TOTAL")
    old = eurostat("bd_9ac_l_form_r2", **f, sinceTimePeriod=since)
    cov = "business economy B-S excl. K642"
    for code, var in [("V11910", "active_enterprises"), ("V11920", "enterprise_births"), ("V11930", "enterprise_deaths")]:
        for r in old[(old.indic_sb == code) & (old.nace_r2 == "B-S_X_K642")].itertuples():
            A(r.time, var + "_bd2008", r.value, f"number ({cov}; bd_9ac_l_form_r2)", es_url("bd_9ac_l_form_r2", **f))
    new = eurostat("bd_l_form", **f, sinceTimePeriod=since)
    cov = "business economy B-S excl. O and S94"
    for code, var in [("ENT_NR", "active_enterprises"), ("ENT_BRTH_NR", "enterprise_births"), ("ENT_DTH_NR", "enterprise_deaths")]:
        sub = new[new.indic_sbs == code]
        for r in sub[sub.nace_r2 == "B-S_X_O_S94"].itertuples():
            A(r.time, var, r.value, f"number ({cov}; bd_l_form)", es_url("bd_l_form", **f))
        if code == "ENT_NR":
            for r in sub[sub.nace_r2.isin(sections)].itertuples():
                S(r.time, r.nace_r2, "active_enterprises", r.value, "number (bd_l_form)", es_url("bd_l_form", **f))


# ----------------------------------------------------------------------------- policies
POL_COLS = ["year", "parameter", "value", "effective_date", "legal_act", "source_url", "verified"]
# Legal parameters, hardcoded. Verified from official texts (legislatie.just.ro, mmuncii.gov.ro,
# static.anaf.ro) or from >=2 reputable secondary sources (Big4 alerts, avocatnet.ro, etc.).
# verified="no" rows carry UNVERIFIED at the start of source_url. Researched Sep 2026.
# Columns: year, parameter, value, effective_date, legal_act, source_url, verified
POLICIES = [
    (2014, 'min_wage_gross_monthly_ron', '850', '2014-01-01', 'HG 871/2013', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2014, 'min_wage_gross_monthly_ron', '900', '2014-07-01', 'HG 871/2013', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2015, 'min_wage_gross_monthly_ron', '975', '2015-01-01', 'HG 1091/2014', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html | https://codfiscal.net/42007/hg-10912014-salariul-de-baza-minim-brut-pe-tara-garantat-plata-2015/', 'yes'),
    (2015, 'min_wage_gross_monthly_ron', '1050', '2015-07-01', 'HG 1091/2014', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2016, 'min_wage_gross_monthly_ron', '1250', '2016-05-01', 'HG 1017/2015', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html | https://www.avocatnet.ro/articol_42279/HG-nr-1017-2015-stabilirea-salariului-de-baz%C4%83-minim-brut-pe-%C8%9Bar%C4%83-garantat-in-plat%C4%83.html', 'yes'),
    (2017, 'min_wage_gross_monthly_ron', '1450', '2017-02-01', 'HG 1/2017', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2018, 'min_wage_gross_monthly_ron', '1900', '2018-01-01', 'HG 846/2017', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2019, 'min_wage_gross_monthly_ron', '2080 (2350 for jobs requiring higher education, min. 1 year seniority)', '2019-01-01', 'HG 937/2018', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2020, 'min_wage_gross_monthly_ron', '2230 (2350 for jobs requiring higher education, min. 1 year seniority)', '2020-01-01', 'HG 935/2019', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2021, 'min_wage_gross_monthly_ron', '2300 (2350 for higher-education jobs); applies from publication date 13 Jan 2021', '2021-01-13', 'HG 4/2021', 'https://legislatie.just.ro/Public/DetaliiDocument/236118 | https://www.contabun.ro/2021/01/14/hg-nr-42021-salariul-minim-majorat-la-2300-lei-de-la-13-ianuarie-2021/ | https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/', 'yes'),
    (2022, 'min_wage_gross_monthly_ron', '2550', '2022-01-01', 'HG 1071/2021', 'https://legislatie.just.ro/Public/DetaliiDocumentAfis/246892 | https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2023, 'min_wage_gross_monthly_ron', '3000', '2023-01-01', 'HG 1447/2022', 'https://www.pwc.ro/ro/tax-legal/alerts/Salariul-de-baza-minim-brut-pe-tara-garantat-in-plata-incepand-cu-1-ianuarie-2023-HG-nr-1447-2022.html | https://www.itmgiurgiu.ro/legislatie/2022/HG%20nr.%201.447%20din%208.12.2022%20SAL%20MINIM%20GARANTAT%202023.pdf', 'yes'),
    (2023, 'min_wage_gross_monthly_ron', '3300 (from 1 Oct 2023; not applied to agriculture/food industry which kept 3000)', '2023-10-01', 'HG 900/2023', 'https://legislatie.just.ro/Public/DetaliiDocument/274843 | https://www.avocatnet.ro/articol_65295/Oficial-Salariu-minim-de-3300-de-lei-de-la-1-octombrie.html | https://www.contzilla.ro/oficial-salariul-minim-incepand-cu-1-octombrie-2023-hg-900-2023/', 'yes'),
    (2024, 'min_wage_gross_monthly_ron', '3300 (unchanged Jan-Jun 2024; level set by HG 900/2023)', '2024-01-01', 'HG 900/2023', 'https://legislatie.just.ro/Public/DetaliiDocument/274843 | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2024, 'min_wage_gross_monthly_ron', '3700', '2024-07-01', 'HG 598/2024', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2025, 'min_wage_gross_monthly_ron', '4050', '2025-01-01', 'HG 1506/2024', 'https://itmhunedoara.ro/ro/activitatea-itm/relatii-de-munca/evolutia-salariului-minim-brut/ | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2026, 'min_wage_gross_monthly_ron', '4050 (unchanged Jan-Jun 2026)', '2026-01-01', 'HG 1506/2024', 'https://www.avocatnet.ro/articol_70565/Oficial-Salariul-minim-brut-pe-%C8%9Bar%C4%83-se-majoreaz%C4%83-de-la-1-iulie-la-4325-de-lei.html | https://legislatiamuncii.manager.ro/a/23081/evolutia-salariului-minim-pe-economie-in-perioada-2013-2021.html', 'yes'),
    (2026, 'min_wage_gross_monthly_ron', '4325', '2026-07-01', 'HG 146/2026', 'https://legislatie.just.ro/Public/DetaliiDocumentAfis/308231 | https://mmuncii.gov.ro/salariul-de-baza-minim-brut-pe-tara-garantat-in-plata-se-majoreaza/ | https://www.avocatnet.ro/articol_70565/Oficial-Salariul-minim-brut-pe-%C8%9Bar%C4%83-se-majoreaz%C4%83-de-la-1-iulie-la-4325-de-lei.html', 'yes'),
    (2014, 'dividend_tax_rate_pct', '16', '2014-01-01', 'Legea 571/2003 (Codul fiscal)', 'https://www.fiscalitatea.ro/impozitul-pe-dividende-in-2015-si-in-2016-cum-se-aplica-13021/ | https://assets.kpmg.com/content/dam/kpmg/pdf/2015/11/TNF-333-EN-RO.pdf', 'yes'),
    (2016, 'dividend_tax_rate_pct', '5 (for dividends distributed from 1 Jan 2016; 16% applied to dividends distributed in 2015)', '2016-01-01', 'OUG 50/2015 amending Legea 227/2015', 'https://static.anaf.ro/static/10/Anaf/legislatie/OUG_50_2015.pdf | https://www.fiscalitatea.ro/impozitul-pe-dividende-in-2015-si-in-2016-cum-se-aplica-13021/', 'yes'),
    (2023, 'dividend_tax_rate_pct', '8 (dividends distributed from 1 Jan 2023)', '2023-01-01', 'OG 16/2022', 'https://www.ey.com/ro_ro/technical/tax-alerts/tax-alert-nr--26 | https://www.fiscalitatea.ro/incepand-cu-1-ianuarie-2025-impozitul-pe-dividende-creste-la-10-oug-1562024-23881', 'yes'),
    (2024, 'dividend_tax_rate_pct', '8 (unchanged by Legea 296/2023)', '2024-01-01', 'OG 16/2022', 'https://www.fiscalitatea.ro/incepand-cu-1-ianuarie-2025-impozitul-pe-dividende-creste-la-10-oug-1562024-23881 | https://www.avocatnet.ro/articol_68593/Impozitul-pe-dividende-s-a-majorat-la-10-incepand-cu-cele-distribuite-dup%C4%83-1-ianuarie-2025.html', 'yes'),
    (2025, 'dividend_tax_rate_pct', '10 (dividends distributed from 1 Jan 2025)', '2025-01-01', 'OUG 156/2024', 'https://www.avocatnet.ro/articol_68593/Impozitul-pe-dividende-s-a-majorat-la-10-incepand-cu-cele-distribuite-dup%C4%83-1-ianuarie-2025.html | https://www.fiscalitatea.ro/incepand-cu-1-ianuarie-2025-impozitul-pe-dividende-creste-la-10-oug-1562024-23881', 'yes'),
    (2026, 'dividend_tax_rate_pct', '16 (dividends distributed from 1 Jan 2026)', '2026-01-01', 'Legea 141/2025', 'https://static.anaf.ro/static/10/Galati/Vrancea/Modif-imp-dividende-Legea-141-25.pdf | https://permisdeantreprenor.ro/impozit-pe-dividende-2026/', 'yes'),
    (2014, 'profit_tax_rate_pct', '16 (standard rate; unchanged 2014-2026)', '2014-01-01', 'Legea 571/2003; Legea 227/2015 (from 2016)', 'https://taxsummaries.pwc.com/romania/corporate/taxes-on-corporate-income | https://www.edenred.ro/ro/blog/legislatie-fiscalitate/impozitul-pe-profit-2026-lege-cum-se-calculeaza', 'yes'),
    (2024, 'min_turnover_tax_large_firms_pct', '1', '2024-01-01', 'Legea 296/2023', 'https://lege5.ro/Gratuit/ge2dcnbzguztk/impozit-minim-lege-296-2023?dp=gu2dgmrsgu3dinq | https://www.crowe.com/ro/news/modificarile-fiscale-introduse-prin-legea-296-2023 | https://assets.kpmg.com/content/dam/kpmg/ro/pdf/2023/TNF_Legea_296_2023.pdf', 'yes'),
    (2024, 'min_turnover_tax_threshold_eur', '50000000', '2024-01-01', 'Legea 296/2023', 'https://lege5.ro/Gratuit/ge2dcnbzguztk/impozit-minim-lege-296-2023?dp=gu2dgmrsgu3dinq | https://taxsummaries.pwc.com/romania/corporate/taxes-on-corporate-income', 'yes'),
    (2025, 'min_turnover_tax_large_firms_pct', '1 (unchanged)', '2025-01-01', 'Legea 296/2023', 'https://www.digi24.ro/digieconomic/companii/guvernul-reduce-impozitul-minim-pe-cifra-de-afaceri-in-2026-si-il-elimina-din-2027-taxa-criticata-puternic-de-mediul-de-business-80271 | https://agerpres.ro/economic/2025/12/22/impozitul-minim-pe-cifra-de-afaceri-se-reduce-de-la-1-la-0-5-din-2026-cota-unica-de-1-pe-veniturile---1514260', 'yes'),
    (2026, 'min_turnover_tax_large_firms_pct', '0.5 (fiscal year 2026; IMCA abolished from fiscal year 2027)', '2026-01-01', 'OUG 89/2025', 'https://www.ey.com/ro_ro/technical/tax-alerts/buletin-fiscal-ey-1-ianuarie-2026 | https://taxsummaries.pwc.com/romania/corporate/taxes-on-corporate-income', 'yes'),
    (2014, 'vat_small_enterprise_threshold_ron', '220000 (EUR 65000 at accession rate; in force since 1 Jul 2012)', '2014-01-01', 'Legea 571/2003 art. 152', 'https://codfiscal.net/420/art-152-regimul-special-de-scutire-pentru-intreprinderile-mici | https://www.agerpres.ro/economic-intern/2017/12/21/ministerul-finantelor-plafonul-de-scutire-de-tva-va-fi-de-220-000-pana-la-aprobarea-de-catre-parlament-a-noului-plafon-de-300-000-lei--26630', 'yes'),
    (2016, 'vat_small_enterprise_threshold_ron', '220000 (carried into new Tax Code art. 310)', '2016-01-01', 'Legea 227/2015 art. 310', 'https://www.agerpres.ro/economic-intern/2017/12/21/ministerul-finantelor-plafonul-de-scutire-de-tva-va-fi-de-220-000-pana-la-aprobarea-de-catre-parlament-a-noului-plafon-de-300-000-lei--26630 | https://www.fiscalitatea.ro/plafonul-de-scutire-de-tva-se-va-majora-de-la-220000-pana-la-300000-de-lei-17447/', 'yes'),
    (2018, 'vat_small_enterprise_threshold_ron', '300000 (EUR 88500; EU derogation Council Implementing Decision (EU) 2017/1855 from 1 Jan 2018 but national law applied from 1 Apr 2018; 220000 applied Jan-Mar 2018)', '2018-04-01', 'Legea 72/2018 (approving OG 25/2017)', 'https://static.anaf.ro/static/10/Galati/Vrancea/Preciz-TVA-apr-2018.pdf | https://www.fiscalitatea.ro/oficial-se-va-majora-plafonul-de-scutire-de-tva-la-300000-lei-18046/ | https://eur-lex.europa.eu/eli/dec_impl/2017/1855/oj', 'yes'),
    (2025, 'vat_small_enterprise_threshold_ron', '395000', '2025-09-01', 'OG 22/2025', 'https://legislatie.just.ro/Public/DetaliiDocumentAfis/301801 | https://static.anaf.ro/static/3/Cluj/20250912120026_cj_%20plafon_tva_12sep2025.pdf | https://www.avocatnet.ro/articol_69065/Oficial-De-la-1-septembrie-plafonul-de-scutire-de-TVA-cre%C8%99te-la-395000-lei-Regimul-de-scutire-deschis-pentru-mai-multe-firme.html', 'yes'),
    (2014, 'vat_standard_rate_pct', '24', '2014-01-01', 'Legea 571/2003 (rate since 1 Jul 2010)', 'https://www.portalcontabilitate.ro/schimbare-cota-tva-legea-2272015-78129.htm | https://codfiscal.net/43798/noul-cod-fiscal-cotele-tva-standard-redusa-si-super-redusa-studiu-comparat/', 'yes'),
    (2016, 'vat_standard_rate_pct', '20', '2016-01-01', 'Legea 227/2015', 'https://www.portalcontabilitate.ro/schimbare-cota-tva-legea-2272015-78129.htm | https://codfiscal.net/43798/noul-cod-fiscal-cotele-tva-standard-redusa-si-super-redusa-studiu-comparat/', 'yes'),
    (2017, 'vat_standard_rate_pct', '19', '2017-01-01', 'Legea 227/2015', 'https://www.avocatnet.ro/articol_44628/Cote-TVA-aplicabile-2017.html | https://codfiscal.net/43798/noul-cod-fiscal-cotele-tva-standard-redusa-si-super-redusa-studiu-comparat/', 'yes'),
    (2025, 'vat_standard_rate_pct', '21 (reduced rates 5%/9% merged into single 11%)', '2025-08-01', 'Legea 141/2025', 'https://static.anaf.ro/static/10/Galati/Vrancea/Modif-TVA-Legea-141-25.pdf', 'yes'),
    (2018, 'parttime_social_contrib_min_wage_base', 'Introduced: CAS and CASS on full/part-time employment contracts cannot be lower than contributions computed on the gross minimum wage (pro rata working days); exemptions: pupils/students under 26, apprentices under 18, persons with disabilities/legally shorter hours, old-age pensioners, persons with 2+ contracts totalling >= min wage; employer bears the difference', '2018-01-01', 'OUG 79/2017', 'https://static.anaf.ro/static/10/Anaf/legislatie/OUG_79_2017.pdf | https://startupcafe.ro/salariu-part-time-contributii-2018-htm-5978', 'yes'),
    (2017, 'parttime_social_contrib_min_wage_base', 'Some secondary sources state a similar min-wage rule already applied from Aug 2017; act not identified', '2017-08-01', 'UNVERIFIED', 'UNVERIFIED | https://www.startupcafe.ro/taxe/lege-salarii-contracte-part-time-salariu-minim-2020.htm', 'no'),
    (2020, 'parttime_social_contrib_min_wage_base', 'Abolished: art. 146 (5^1)-(5^5) and art. 168 (5^1) repealed; contributions on actual part-time income', '2020-01-01', 'Legea 263/2019', 'https://contabilul.manager.ro/a/25322/calcul-contributii-2020-pentru-contract-de-munca-cu-timp-partial-eliminarea-suprataxarii-contractelor-cu-timp-partial.html | https://www.startupcafe.ro/taxe/lege-salarii-contracte-part-time-salariu-minim-2020.htm', 'yes'),
    (2022, 'parttime_social_contrib_min_wage_base', 'Reintroduced (art. 146 (5^6)-(5^9), CAS and CASS) for income from Aug 2022; same exemptions (students<26, apprentices<18, disabled, old-age pensioners, 2+ contracts totalling >= min wage)', '2022-08-01', 'OG 16/2022', 'https://www.avocatnet.ro/articol_61876/Oficial-Din-august-pentru-contractele-part-time-contribu%C8%9Biile-sociale-obligatorii-se-vor-raporta-la-salariul-minim.html | https://www.ey.com/ro_ro/technical/tax-alerts/tax-alert-nr--26', 'yes'),
    (2023, 'parttime_social_contrib_min_wage_base', 'Rule kept; minimum base = min wage less the 200 lei non-taxable amount (2800 lei vs 3000 min wage)', '2023-01-01', 'OG 16/2022; OUG 168/2022', 'https://www.avocatnet.ro/articol_63241/Suprataxarea-la-part-time-In-2023-se-pl%C4%83tesc-CAS-%C8%99i-CASS-ca-pentru-un-salariu-minim-de-2800-lei.html | https://www.avocatnet.ro/articol_63363/Taxarea-contractelor-part-time-in-2023-%C8%99i-alte-aspecte-importante-ce-vizeaz%C4%83-angaja%C8%9Bii-cu-norm%C4%83-par%C8%9Bial%C4%83.html', 'yes'),
    (2024, 'parttime_social_contrib_min_wage_base', 'Rule kept (base 3100 = 3300 min wage less 200 lei non-taxable amount from Oct 2023 into 2024); specific Legea 296/2023 amendments not verified', '2024-01-01', 'OG 16/2022 (as amended)', 'UNVERIFIED | https://www.avocatnet.ro/articol_65372/Suprataxarea-la-part-time-Din-octombrie-2023-se-pl%C4%83tesc-CAS-%C8%99i-CASS-ca-pentru-un-salariu-minim-de-3100-lei.html', 'no'),
    (2021, 'efactura_system_created', 'RO e-Factura national system established; voluntary use', '2021-10-05', 'OUG 120/2021', 'UNVERIFIED | https://lege5.ro/gratuit/he2donbrgmyq/ordonanta-de-urgenta-120-2021?dp=gqzdenjxgy3dini | https://blog.pwc.ro/2022/05/20/facturarea-electronica-devine-oficial-obligatorie-de-la-1-iulie-iar-legea-de-aprobare-extinde-aplicarea-acesteia-catre-tranzactii-b2g/', 'no'),
    (2022, 'efactura_b2g', 'Mandatory e-invoicing via RO e-Factura for public procurement (B2G) invoices', '2022-07-01', 'Legea 139/2022 (approving OUG 120/2021)', 'https://blog.pwc.ro/2022/05/20/facturarea-electronica-devine-oficial-obligatorie-de-la-1-iulie-iar-legea-de-aprobare-extinde-aplicarea-acesteia-catre-tranzactii-b2g/ | https://www.portalcontabilitate.ro/legea-nr-1392022-utilizarea-sistemului-ro-e-factura-obligatorie-de-la-1-iulie-in-relatia-b2g-152789.htm | https://www.fiscalitatea.ro/este-oficial-din-1-iulie-2022-va-fi-obligatorie-utilizarea-e-factura-in-relatia-dintre-firme-si-institutiile-statului-21868/', 'yes'),
    (2022, 'efactura_b2b_high_risk', 'Mandatory B2B e-invoicing for high fiscal risk products (e.g. alcohol, fruit/vegetables, construction materials, clothing, footwear)', '2022-07-01', 'OUG 130/2021 art. XXXVII', 'https://www.portalcontabilitate.ro/legea-nr-1392022-utilizarea-sistemului-ro-e-factura-obligatorie-de-la-1-iulie-in-relatia-b2g-152789.htm | https://www.economica.net/de-la-1-iulie-2022-intra-in-vigoare-sistemul-e-factura-ce-presupune-acesta-si-ce-alte-legi-se-modifica-incepand-cu-aceasta-data_595620.html', 'yes'),
    (2024, 'efactura_b2b', 'All domestic B2B invoices must be reported in RO e-Factura from 1 Jan 2024 (transition, paper/PDF still valid); from 1 Jul 2024 only invoices sent via RO e-Factura are valid', '2024-01-01', 'Legea 296/2023; OUG 115/2023', 'https://taxnews.ro/2024/02/12/sistemul-ro-e-factura-cine-si-ce/ | https://www.contzilla.ro/e-factura-din-2024-ce-noutatu-asuce-oug-115-2023/ | https://www.ey.com/ro_ro/technical/tax-alerts/buletin-fiscal-ey-33---decembrie-2023', 'yes'),
    (2024, 'efactura_b2b_sanctions', 'Fines for late/non-transmission within 5 days (1000-10000 lei by taxpayer size) initially from 1 Apr 2024, postponed to invoices with deadline after 31 May 2024 (i.e. from 1 Jun 2024), one fine per month', '2024-06-01', 'OUG 30/2024 (amending Legea 296/2023/OUG 115/2023 regime)', 'https://contabilul.manager.ro/a/28449/amenzi-e-factura-doua-clarificari-aduse-de-oug-302024.html | https://www.avocatnet.ro/articol_65486/Amenzile-aferente-sistemului-e-Factura-Modific%C4%83ri-la-calendarul-pentru-introducerea-sanc%C8%9Biunilor-%C8%99i-contribuabilii-viza%C8%9Bi.html | https://www.expertmind.ro/en/ro-efactura-iunie2024/', 'yes'),
    (2024, 'efactura_b2b_15pct_fine', 'Fine of 15% of invoice value for issuing or accepting B2B invoice outside RO e-Factura', '2024-07-01', 'OUG 115/2023', 'https://www.contzilla.ro/e-factura-din-2024-ce-noutatu-asuce-oug-115-2023/ | https://www.economica.net/noi-amenzi-si-contraventii-privind-folosirea-facturii-electronice-in-vigoare-din-1-iulie_713503.html', 'yes'),
    (2025, 'efactura_b2c', 'B2C invoices (to non-taxable individuals) mandatory in RO e-Factura (optional 1 Jul-31 Dec 2024)', '2025-01-01', 'OUG 69/2024', 'https://static.anaf.ro/static/10/Anaf/legislatie/OUG_69_2024.pdf | https://www.pwc.ro/ro/tax-legal/alerts/se-extinde-sistemul-ro-e-factura-i-pentru-tranzacii-ntre-oper.html | https://legislatie.just.ro/public/DetaliiDocument/284213', 'yes'),
    (2023, 'cass_dividends_rule', 'CASS 10% on investment/other non-salary income (incl. dividends) on fixed base of 6, 12 or 24 gross minimum wages depending on bracket (6-12, 12-24, >24); none below 6 min wages', '2023-01-01', 'OG 16/2022', 'https://www.ey.com/ro_ro/technical/tax-alerts/tax-alert-nr--26 | https://www.fiscalitatea.ro/cass-pentru-dividende-creste-sau-va-fi-mentinut-la-12-salarii-minime-din-2026-24586/', 'yes'),
    (2024, 'cass_dividends_rule', '6/12/24 min-wage brackets kept for dividends/investment income (Legea 296/2023 changed CASS base for independent activities to actual net income, capped at 60 min wages)', '2024-01-01', 'Legea 296/2023', 'https://www.fiscalitatea.ro/cass-pentru-dividende-creste-sau-va-fi-mentinut-la-12-salarii-minime-din-2026-24586/ | https://permisdeantreprenor.ro/impozit-pe-dividende-2026/', 'yes'),
    (2026, 'cass_dividends_rule', '6/12/24 min-wage brackets unchanged for dividends; cap for independent-activity CASS raised from 60 to 72 min wages', '2026-01-01', 'Legea 141/2025', 'https://www.fiscalitatea.ro/cass-pentru-dividende-creste-sau-va-fi-mentinut-la-12-salarii-minime-din-2026-24586/ | https://permisdeantreprenor.ro/impozit-pe-dividende-2026/', 'yes'),
    (2020, 'covid_technical_unemployment', 'Technical unemployment indemnity paid from unemployment budget: 75% of base salary, capped at 75% of average gross wage (Legea 6/2020), during state of emergency', '2020-03-21', 'OUG 30/2020', 'https://legislatie.just.ro/Public/DetaliiDocument/224272 | https://www.juridice.ro/759892/adoptarea-ordonantei-de-urgenta-nr-30-2020-somajul-tehnic.html | https://legislatiamuncii.manager.ro/a/26321/ordonanta-30_2020-oug-30-privind-somajul-tehnic-a-fost-publicata-in-monitor-unele-firme-risca-sa-nu-beneficieze-de-somaj-tehnic-suportat-de-stat.html', 'yes'),
    (2020, 'covid_imm_invest', 'IMM INVEST ROMANIA state-guaranteed SME loans (up to 80%/90% guarantees, subsidised interest); OUG 42/2020 published 4 Apr 2020; online registration opened 17 Apr 2020 (platform outages, functional late Apr 2020); programme ended 30 Jun 2024. Note: legal basis is OUG 110/2017 as amended by OUG 42/2020 (not OUG 110/2020)', '2020-04-04', 'OUG 42/2020 amending OUG 110/2017', 'https://legislatie.just.ro/Public/DetaliiDocument/224654 | https://www.fonduri-structurale.ro/stiri/23649/incep-inscrierile-in-programul-imm-invest | https://www.fngcimm.ro/imm-invest-rom%C3%82nia-%E2%80%93-un-program-%C3%AEncheiat-cu-succescontinu%C4%83m-cu-imm-invest-plus', 'yes'),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    annual, sector, monthly = [], [], []
    build(annual, sector, monthly)
    pd.DataFrame(annual, columns=["year", "variable", "value", "unit", "source_url"]) \
        .sort_values(["variable", "year"]).to_csv(OUT / "macro_annual.csv", index=False)
    pd.DataFrame(sector, columns=["year", "nace_section", "variable", "value", "unit", "source_url"]) \
        .sort_values(["variable", "nace_section", "year"]).to_csv(OUT / "macro_sector_annual.csv", index=False)
    pd.DataFrame(monthly, columns=["year", "month", "variable", "value", "unit", "source_url"]) \
        .sort_values(["variable", "year", "month"]).to_csv(OUT / "macro_monthly.csv", index=False)
    pd.DataFrame(POLICIES, columns=POL_COLS).to_csv(OUT / "parallel_policies.csv", index=False)
    print(f"annual={len(annual)} sector={len(sector)} monthly={len(monthly)} policies={len(POLICIES)} -> {OUT}")


if __name__ == "__main__":
    main()
