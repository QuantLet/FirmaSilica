"""Static public version of Firma Silica for a site that serves files only (GitHub Pages).

usage: python simulator/build_public.py <folder with the grid c<ceiling>.json> [port of the local app, default 8770]

The local application (simulator/app.py) answers any measure from the firm-level engine. A static site cannot,
so this script stores the answers for a fixed grid of measures and a copy of the page that reads them:
  ceiling 0 to 500,000 EUR in steps of 25,000; rate 0.5% to 5% in steps of 0.5; employee condition yes or no;
  profit tax 16%; one rate (no second rate above a threshold); no new questions to the language models.
The grid is computed beforehand with the running local app (GET /api/measure), one file per ceiling.
Aggregates only. In the breakdowns by group, a group with fewer than five affected firms is emptied and a count
of one to four firms is stored as 1 (the page prints it as "<5"), with the complementary count rounded to ten.
Writes simulator/public/ (index.html, data/meta.json, data/c<ceiling>.json). Nothing is published by this script.
"""
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRID = Path(sys.argv[1]); PORT = sys.argv[2] if len(sys.argv) > 2 else "8770"
OUT = HERE / "public"; (OUT / "data").mkdir(parents=True, exist_ok=True)
CEIL = list(range(0, 500001, 25000)); RATES = [f"{r / 10:.1f}" for r in range(5, 51, 5)]
ZERO = ("affected", "more", "less", "lei", "micro", "profit", "micro_firms", "mean")


def clean(m):
    for k in ("run", "scenario", "seconds"):
        m.pop(k, None)
    m["run"] = {"spec": None, "running": False, "busy": [], "models": {}}; m["scenario"] = {}
    emptied = masked = 0
    for rows in m["who"]["dims"].values():
        for r in rows:
            if 0 < r["affected"] < 5:
                for k in ZERO:
                    r[k] = 0
                emptied += 1
                continue
            for a, b in (("more", "less"), ("less", "more")):
                if 0 < r[a] < 5:
                    r[a] = 1; r[b] = int(round(r[b] / 10) * 10); masked += 1
    for side in ("more", "less"):
        x = m["who"].get(side)
        assert x is None or x["firms"] == 0 or x["firms"] >= 5, (side, x)
    return emptied, masked


tot = [0, 0, 0]
for c in CEIL:
    d = json.load(open(GRID / f"c{c}.json"))
    assert sorted(d) == sorted(f"{r}|{e}" for r in RATES for e in (0, 1)), c
    for k, m in d.items():
        r, e = k.split("|")
        assert m["rule"]["ceiling"] == c and abs(m["rule"]["rate"] * 100 - float(r)) < 1e-9, (c, k, m["rule"])
        a, b = clean(m); tot[0] += 1; tot[1] += a; tot[2] += b
    (OUT / "data" / f"c{c}.json").write_text(json.dumps(d, separators=(",", ":"), default=float))
token = (Path(os.environ.get("SIM_CONFIG") or Path.home() / ".firma_silica" / "config.json").parent / f"local_token_{PORT}").read_text()
meta = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/api/meta", headers={"X-Local-Token": token}), timeout=30).read()
(OUT / "data" / "meta.json").write_bytes(meta)

s = (HERE / "firma_silica_app.html").read_text()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)


# the version of the data is part of the address, so a browser never joins a new page with stored old data (22 Dec)
import hashlib
VER = hashlib.md5(b"".join(p.read_bytes() for p in sorted((OUT / "data").glob("*.json")))).hexdigest()[:10]
rep('fetch("/api/meta")', f'fetch("data/meta.json?v={VER}",{{cache:"no-cache"}})')
rep('const r=await fetch("/api/measure?"+p);if(r.status===401){location.href="/login";return;}const d=await r.json();if(d.error) throw Error(d.error);',
    'const c=$("in-ceil").value,k=(+$("in-rate").value).toFixed(1)+"|"+($("in-emp").checked?"1":"0");'
    'if(!GRID[c]){const r=await fetch("data/c"+c+".json?v=VERSION",{cache:"no-cache"});if(!r.ok) throw Error(r.status);GRID[c]=await r.json();}'
    'const d=GRID[c][k];if(!d) throw Error(k);')
rep('async function load(){', 'const GRID={};\nasync function load(){')
rep('type="range" min="0" max="500000" step="5000" value="100000"', 'type="range" min="0" max="500000" step="25000" value="100000"')
rep('<input id="in-rate" type="range" min="0.5" max="5" step="0.1" value="1">', '<input id="in-rate" type="range" min="0.5" max="5" step="0.5" value="1">')
rep('<input id="in-ptax" type="range" min="10" max="25" step="0.5" value="16">', '<input id="in-ptax" type="range" min="16" max="16" step="0.5" value="16" disabled>')
rep('<label for="in-two" class="chk">', '<label for="in-two" class="chk" hidden>')
rep('if(q.get("two")==="1") $("in-two").checked=true;', '')
rep('runnone:"Nimic de întrebat: măsura coincide cu regulile din 2026."',
    'runnone:"Versiune publică: măsurile sunt calculate dinainte, pe o grilă (plafon din 25.000 în 25.000 EUR, cotă din 0,5 în 0,5 puncte, impozit pe profit 16%). Aici nu se pun întrebări noi modelelor AI."')
rep('runnone:"Nothing to ask: the measure is the same as the rules of 2026."',
    'runnone:"Public version: the measures are computed in advance on a grid (ceiling in steps of EUR 25,000, rate in steps of 0.5 points, profit tax 16%). No new questions are put to the AI models here."')
rep('loadSession();', '')       # the public copy has no accounts, keys or runs: only the stored aggregates
assert "/api/" not in re.sub(r'"/api/(run|ask|session|key|models|logout|settings)\??', "", s).replace("https://developers.openai.com/api/", "")  # only the unreachable run call is left (the model page of OpenAI is an outside link)
assert s.count("v=VERSION") == 1
(OUT / "index.html").write_text(s.replace("v=VERSION", "v=" + VER))
size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print(f"{tot[0]} measures; {tot[1]} groups emptied (fewer than five affected firms); {tot[2]} counts masked; {size / 1e6:.1f} MB in {OUT}")
