"""Parse the official INS/ONRC correspondence table CAEN Rev.2 → CAEN Rev.3 (PDF, 29 pages) into a CSV.

Source PDF: insse.ro/cms/files/CAEN/Corespondenta-CAEN-Rev.2-CAEN-Rev.3.pdf (retrieved via a web.archive.org 2025
snapshot because insse.ro/onrc.ro block automated access; byte-identical to the onrc.ro/documente/anunturi copy).
Class names come from the ONRC nomenclature n_caen.csv (VERSIUNE_CAEN 2 = Rev.2, 3 = Rev.3).
Row colours in the PDF encode the change type (legend on the last page).

Usage: .venv/bin/python firmsim/caen_crosswalk.py \
         date_firmsim/caen/Corespondenta-CAEN-Rev.2-CAEN-Rev.3_INS_wayback.pdf \
         date_firmsim/caen/crosswalk_pdf_rows.json date_firmsim/caen/caen_rev2_rev3_crosswalk.csv
Requires pdfplumber (see requirements.txt).
"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
N_CAEN = ROOT / "date_firmsim" / "onrc" / "nomenclatoare-02-09-2026" / "n_caen.csv"
FILL_COLOURS = {"(0.984, 0.894, 0.835)": "split", "(0.659, 0.816, 0.553)": "merge", "(0.706, 0.776, 0.906)": "recode"}
CODE = re.compile(r"\d{4}")
SOURCE = ("INS/ONRC, Corespondenta-CAEN-Rev.2-CAEN-Rev.3.pdf (insse.ro/cms/files/CAEN, via web.archive.org 2025 "
          "snapshot; identical to the onrc.ro/documente/anunturi copy)")
# x-coordinate bands of the three PDF columns
X_REV2_MAX, X_REV3_MAX = 82, 124
PAGE_BOTTOM, PAGE_STRIDE = 785, 10_000


def read_pdf(path):
    """All words (with a global y across pages) and the coloured fill rectangles."""
    words, fills = [], []
    with pdfplumber.open(path) as pdf:
        for pi, pg in enumerate(pdf.pages):
            ws = pg.extract_words()
            y0 = pi * PAGE_STRIDE
            cut = PAGE_BOTTOM
            if pi == len(pdf.pages) - 1:  # stop above the colour legend
                cut = min(w["top"] for w in ws if w["text"] == "DETALIERE") - 8
            top = min(w["bottom"] for w in ws if w["text"] == "Rev.2") + 1 if pi == 0 else 0  # skip the header
            words += [dict(page=pi + 1, x0=w["x0"], y=y0 + w["top"], text=w["text"]) for w in ws if top < w["top"] < cut]
            for r in pg.rects:
                c = str(r["non_stroking_color"])
                if r["fill"] and c in FILL_COLOURS and r["bottom"] - r["top"] > 3:
                    fills.append(dict(x0=r["x0"], x1=r["x1"], y0=y0 + r["top"], y1=y0 + r["bottom"], kind=FILL_COLOURS[c]))
    return words, fills


def change_type_at(fills, x, y):
    t = [f["kind"] for f in fills if f["x0"] - 1 <= x <= f["x1"] + 1 and f["y0"] - 1 <= y <= f["y1"] + 1]
    return t[-1] if t else ""


def parse(words, fills):
    rev2 = sorted((w for w in words if w["x0"] < X_REV2_MAX and CODE.fullmatch(w["text"])), key=lambda w: w["y"])
    rev3 = sorted((w for w in words if X_REV2_MAX <= w["x0"] < X_REV3_MAX and CODE.fullmatch(w["text"])),
                  key=lambda w: w["y"])
    notes = [w for w in words if w["x0"] >= X_REV3_MAX]
    y_end = max(w["y"] for w in words) + 100
    rows = []
    for i, a in enumerate(rev2):
        lo, hi = a["y"] - 3, (rev2[i + 1]["y"] - 3 if i + 1 < len(rev2) else y_end)
        codes = [w for w in rev3 if lo <= w["y"] < hi]
        block = [w for w in notes if lo <= w["y"] < hi]
        kind = change_type_at(fills, 60, a["y"] + 4)
        if not codes:
            rows.append(dict(page=a["page"], rev2=a["text"], rev3=None, notes=None, kind=kind, y=a["y"]))
            continue
        for k, c in enumerate(codes):  # split the notes by the vertical position of each Rev.3 code
            clo = c["y"] - 3 if k > 0 else lo
            chi = codes[k + 1]["y"] - 3 if k + 1 < len(codes) else hi
            txt = " ".join(w["text"] for w in sorted((w for w in block if clo <= w["y"] < chi),
                                                      key=lambda w: (round(w["y"]), w["x0"])))
            rows.append(dict(page=a["page"], rev2=a["text"], rev3=c["text"], notes=txt, kind=kind, y=c["y"]))
    # merged cells (aggregations): a Rev.2 row without its own Rev.3 code takes the code of the fill covering it
    for r in rows:
        if r["rev3"] is None:
            cover = [f for f in fills if 80 < f["x0"] < 85 and f["y0"] - 1 <= r["y"] + 4 <= f["y1"] + 1]
            hits = [w for w in rev3 for f in cover if f["y0"] - 1 <= w["y"] <= f["y1"] + 1]
            if len(hits) == 1:
                h = hits[0]
                src = next(x for x in rows if x["rev3"] == h["text"] and x["y"] == h["y"])
                r.update(rev3=h["text"], notes=src["notes"], from_merged_cell=True)
            print("merged-cell row", r["page"], r["rev2"], "->", [h["text"] for h in hits])
    return rows


def class_names():
    names = {"2": {}, "3": {}}
    with open(N_CAEN, encoding="utf-8-sig") as f:
        for rec in csv.DictReader(f, delimiter="^"):
            v, c = rec["VERSIUNE_CAEN"].strip(), rec["CLASA"].strip()
            if v in names and len(c) == 4:
                names[v][c] = rec["DENUMIRE"].strip()
    return names


def main(pdf_path, json_path, csv_path):
    words, fills = read_pdf(pdf_path)
    rows = parse(words, fills)
    json.dump(rows, open(json_path, "w"), ensure_ascii=False, indent=0)
    names = class_names()
    n_to = collections.Counter(r["rev2"] for r in rows)    # Rev.3 classes per Rev.2 class
    n_from = collections.Counter(r["rev3"] for r in rows)  # Rev.2 classes per Rev.3 class
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["caen_rev2", "caen_rev3", "name_rev2_ro", "name_rev3_ro", "partial", "change_type",
                    "n_rev3_per_rev2", "n_rev2_per_rev3", "ins_notes_ro", "pdf_page", "source"])
        for r in rows:
            w.writerow([r["rev2"], r["rev3"], names["2"].get(r["rev2"], ""), names["3"].get(r["rev3"], ""),
                        "*" if n_to[r["rev2"]] > 1 else "", r["kind"], n_to[r["rev2"]], n_from[r["rev3"]],
                        r["notes"], r["page"], SOURCE])
    s2, s3 = set(names["2"]), set(names["3"])
    print("rows", len(rows), "| rev2 classes", len(n_to), "| rev3 classes", len(n_from))
    print("rev2 1:1", sum(n == 1 for n in n_to.values()), "| rev2 1:many", sum(n > 1 for n in n_to.values()))
    print("Rev.2 classes not covered:", sorted(s2 - set(n_to)), "| Rev.3 classes not covered:", sorted(s3 - set(n_from)))


if __name__ == "__main__":
    main(*sys.argv[1:4])
