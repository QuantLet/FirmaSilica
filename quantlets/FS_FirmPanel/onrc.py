"""Trade Register (ONRC): (1) county / legal form / registration date for the panel; (2) linked start-ups
(a proxy for firm splitting).

Linked start-up in year Y: a new firm (SRL, registered in Y) sharing a legal representative (natural person acting as
administrator) with a firm registered EARLIER whose total revenue in Y−1 exceeds a threshold.
A person is identified by normalised name + date of birth; only a hash is kept in any output.

Limitations: ONRC snapshot of 2 Sep 2026 (current administrators, not their history); administrators ≠ shareholders
(the legal rule concerns shareholders with >25%, who are NOT in the open data).

Usage: python -m firmsim.onrc
"""
import hashlib
import unicodedata

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from firmsim.inventory import DATA  # noqa: E402
from firmsim.legal import CEILING  # noqa: E402

SRC = DATA / "onrc" / "firme-02-09-2026"
OUT = DATA / "results"
EXCLUDED_ROLES = ("lichidator", "judiciar", "special", "membru", "cenzor")  # liquidators, insolvency admins, boards


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    return " ".join(s.replace("-", " ").split())


def load_firms():
    f = pd.read_csv(SRC / "od_firme.csv", sep="^", dtype=str, encoding="utf-8-sig",
                    usecols=["CUI", "COD_INMATRICULARE", "DATA_INMATRICULARE", "FORMA_JURIDICA", "ADR_JUDET"])
    # dates: dd/mm/yyyy, with a time stamp for records created after the Aug 2024 system migration
    f["registration_date"] = pd.to_datetime(f["DATA_INMATRICULARE"].str[:10], format="%d/%m/%Y", errors="coerce")
    f["cui"] = pd.to_numeric(f["CUI"], errors="coerce").astype("Int64")
    return f.rename(columns={"COD_INMATRICULARE": "reg_code", "FORMA_JURIDICA": "legal_form", "ADR_JUDET": "county"})


def load_reps():
    r = pd.read_csv(SRC / "od_reprezentanti_legali.csv", sep="^", dtype=str, encoding="utf-8-sig",
                    usecols=["COD_INMATRICULARE", "PERSOANA_IMPUTERNICITA", "CALITATE", "DATA_NASTERE"])
    r = r[r.DATA_NASTERE.notna() & r.PERSOANA_IMPUTERNICITA.notna()]
    role = r.CALITATE.fillna("").str.lower()
    r = r[~role.str.contains("|".join(EXCLUDED_ROLES))]
    key = r.PERSOANA_IMPUTERNICITA.map(norm) + "|" + r.DATA_NASTERE.str.strip()
    r = r.assign(person=key.map(lambda k: hashlib.sha1(k.encode()).hexdigest()[:16]))
    return r[["COD_INMATRICULARE", "person"]].rename(columns={"COD_INMATRICULARE": "reg_code"}).drop_duplicates()


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    f = load_firms()
    panel = pd.read_parquet(DATA / "panel" / "firm_panel.parquet")

    # (1) ONRC attributes in the panel (current values as of 2 Sep 2026)
    attr = (f.dropna(subset=["cui"]).query("cui > 0").sort_values("registration_date")
            .drop_duplicates("cui", keep="last"))
    pj = panel.merge(attr[["cui", "county", "legal_form", "registration_date"]], on="cui", how="left")
    pj.to_parquet(DATA / "panel" / "firm_panel_onrc.parquet", index=False)
    match = pj.groupby("year").county.apply(lambda s: s.notna().mean() * 100).round(2)
    match.rename("pct_with_onrc_county").to_csv(OUT / "panel_onrc_match.csv")
    print("panel–ONRC match (%):", match.to_dict())

    # (2) linked start-ups
    reps = load_reps()
    fr = reps.merge(f[["reg_code", "cui", "registration_date", "legal_form"]], on="reg_code", how="inner")
    rev = panel[["cui", "year", "total_revenue", "eur_ron"]].assign(rev_eur=lambda d: d.total_revenue / d.eur_ron)
    rev_wide = rev.pivot_table(index="cui", columns="year", values="rev_eur", aggfunc="max")

    new = fr[(fr.legal_form == "SRL") & (fr.registration_date >= "2015-01-01")].copy()
    new["Y"] = new.registration_date.dt.year
    old = fr[fr.legal_form.isin(["SRL", "SA"]) & fr.cui.notna()][["person", "reg_code", "cui", "registration_date"]]
    pairs = new[["person", "reg_code", "registration_date", "Y"]].merge(old, on="person", suffixes=("", "_e"))
    pairs = pairs[(pairs.reg_code_e != pairs.reg_code) & (pairs.registration_date_e < pairs.registration_date)]
    # revenue of the existing firm in Y−1
    pairs["ref_year"] = pairs.Y - 1
    s = rev_wide.stack().rename("rev_eur_e").reset_index().rename(columns={"year": "ref_year"})
    pairs = pairs.merge(s, on=["cui", "ref_year"], how="left")
    g = pairs.groupby("reg_code").agg(Y=("Y", "first"), max_rev_e=("rev_eur_e", "max"))

    all_new = new.drop_duplicates("reg_code")[["reg_code", "Y", "registration_date"]]
    all_new = all_new.merge(g[["max_rev_e"]], left_on="reg_code", right_index=True, how="left")
    all_new["linked_any"] = all_new.reg_code.isin(g.index)
    all_new["linked_above_500k"] = all_new.max_rev_e > 500_000
    all_new["linked_above_ceiling_Y"] = all_new.max_rev_e > all_new.Y.map(CEILING)
    all_new["linked_250k_1M"] = all_new.max_rev_e.between(250_000, 1_000_000)

    # denominator: all new SRLs (including those without an identifiable natural-person representative)
    srl_new = f[(f.legal_form == "SRL") & (f.registration_date >= "2015-01-01")].assign(
        Y=lambda d: d.registration_date.dt.year)
    tot = srl_new.groupby("Y").size().rename("new_srl")
    flags = ["linked_any", "linked_above_500k", "linked_above_ceiling_Y", "linked_250k_1M"]
    agg = all_new.groupby("Y").agg(with_person_admin=("reg_code", "size"), **{c: (c, "sum") for c in flags})
    res = pd.concat([tot, agg], axis=1)
    for c in flags:
        res["pct_" + c] = res[c] / res["new_srl"] * 100
    res["ceiling_Y"] = res.index.map(CEILING)
    res["note"] = np.where(res.index == 2026, "partial year (to 2 Sep 2026)", "")
    res.index.name = "year"
    res.to_csv(OUT / "linked_startups_annual.csv")

    # monthly 2020–2026, to line up with legislative announcements
    all_new["month"] = all_new.registration_date.dt.to_period("M")
    srl_new["month"] = srl_new.registration_date.dt.to_period("M")
    mon = pd.concat([srl_new.groupby("month").size().rename("new_srl"),
                     all_new.groupby("month")[["linked_any", "linked_above_500k"]].sum()], axis=1)
    mon = mon[mon.index >= pd.Period("2020-01", "M")]
    mon["pct_linked_above_500k"] = mon.linked_above_500k / mon.new_srl * 100
    mon.to_csv(OUT / "linked_startups_monthly.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for c, lab in (("pct_linked_any", "shared administrator with any existing firm"),
                   ("pct_linked_above_500k", "… with a firm with revenue(Y−1) > EUR 500k"),
                   ("pct_linked_above_ceiling_Y", "… with a firm above the micro ceiling of Y")):
        ax[0].plot(res.index, res[c], "o-", label=lab)
    ax[0].set_title("New SRLs sharing an administrator, % of new SRLs (2026 partial)", fontsize=9)
    ax[0].legend(fontsize=7.5)
    ax[1].plot(mon.index.to_timestamp(), mon.pct_linked_above_500k, "-", lw=1.2)
    for d, lab in (("2022-07-15", "OG 16/2022"), ("2023-10-27", "Law 296/2023"), ("2024-12-31", "OUG 156/2024")):
        ax[1].axvline(pd.Timestamp(d), color="0.5", ls=":", lw=1)
        ax[1].text(pd.Timestamp(d), ax[1].get_ylim()[1] * 0.98, lab, fontsize=7, rotation=90, va="top")
    ax[1].axvline(pd.Timestamp("2024-08-01"), color="#c0392b", ls="--", lw=0.8)
    ax[1].text(pd.Timestamp("2024-08-01"), ax[1].get_ylim()[0], "ONRC IT migration", fontsize=7, rotation=90,
               va="bottom", color="#c0392b")
    ax[1].set_title("Monthly: % of new SRLs linked to a firm with revenue(Y−1) > EUR 500k", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "linked_startups.png", dpi=130)
    plt.close(fig)
    pd.set_option("display.width", 200)
    print(res.round(2).to_string())
    print(mon.round(2).to_string())


if __name__ == "__main__":
    main()
