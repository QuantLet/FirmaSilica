"""EUR/RON reference rate of the National Bank of Romania (NBR): downloads the annual XML archives and keeps the
rate of the last banking day of each year (and the annual mean).

Source: https://curs.bnr.ro/files/xml/years/nbrfxrates{year}.xml (www.bnr.ro redirects after its redesign).
Usage: python -m firmsim.bnr → date_firmsim/bnr/eur_ron_bnr.csv
"""
import csv
import xml.etree.ElementTree as ET

import requests

from firmsim.inventory import DATA

URL = "https://curs.bnr.ro/files/xml/years/nbrfxrates{}.xml"
NS = {"b": "http://www.bnr.ro/xsd"}


def main(years=range(2013, 2026)):
    out_dir = DATA / "bnr"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for y in years:
        path = out_dir / f"nbrfxrates{y}.xml"
        if not path.exists() or path.stat().st_size == 0:
            r = requests.get(URL.format(y), timeout=120)
            r.raise_for_status()
            path.write_bytes(r.content)
        root = ET.parse(path).getroot()
        days = []
        for c in root.findall(".//b:Cube", NS):
            eur = [r for r in c.findall("b:Rate", NS) if r.get("currency") == "EUR"]
            if eur:
                days.append((c.get("date"), float(eur[0].text)))
        assert days and all(d.startswith(str(y)) for d, _ in days), y
        d, v = max(days)
        rows.append((y, d, v, round(sum(x for _, x in days) / len(days), 4), len(days)))
    with open(out_dir / "eur_ron_bnr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year", "last_fixing_date", "eur_ron_year_end", "eur_ron_annual_mean", "n_days"])
        w.writerows(rows)
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
