"""Firma Silica, local application. Serves the page and answers from the firm-level engine; aggregates only.
Listens on 127.0.0.1 only.
usage: FIRMSIM_DATA=<root>/date_firmsim_v2 PYTHONPATH=<root> python simulator/app.py [port]
"""
import csv
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import hashlib
import hmac
import secrets
from http.cookies import SimpleCookie

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

# ---- configuration of the installation: accounts (salted password hashes), link to the database. Mode 600, outside the repository.
CONF = Path(os.environ.get("SIM_CONFIG") or Path.home() / ".firma_silica" / "config.json")


def conf():
    return json.loads(CONF.read_text()) if CONF.exists() else {"users": {}}


def conf_save(c):
    CONF.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = CONF.with_suffix(".tmp"); fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f: json.dump(c, f, indent=1)
    os.replace(tmp, CONF)


def pw_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    return salt, hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 310_000).hex()


def data_status(path):
    """What the application finds at the address of the database (names and years only)."""
    p = Path(path); out = dict(path=str(p), found=p.is_dir(), tables=[])
    for name, rel in (("statements", "panel/firm_panel.parquet"), ("tax register", "anaf"), ("trade register", "onrc"), ("results", "results/budget_sim")):
        q = p / rel
        if q.exists(): out["tables"].append(name)
    out["ok"] = out["found"] and "statements" in out["tables"]
    return out


def local_ok(url):
    """The address of a model server on this computer or on a private network (firm prompts are sent there)."""
    u = urlparse(url); h = u.hostname or ""
    private = h in ("127.0.0.1", "localhost") or h.startswith(("10.", "192.168.", "100.")) or any(h.startswith(f"172.{i}.") for i in range(16, 32))
    return u.scheme == "http" and private and u.port is not None and u.path in ("", "/")


DATA_DIR = os.environ.get("FIRMSIM_DATA") or conf().get("data_dir") or str(ROOT / "date_firmsim_v2")
os.environ["FIRMSIM_DATA"] = DATA_DIR
# SIM_OPEN=1: no accounts (the version shown with the paper). Everyone reads; keys, settings and runs only from this computer.
OPEN = os.environ.get("SIM_OPEN") == "1"
SESSIONS, FAILS, KEYS = {}, {}, {}        # session -> (user, expiry); address -> (failures, locked until); session -> {provider: key} (memory only)
AUDIT = CONF.parent / "audit.log"
LOCAL_TOKEN = secrets.token_urlsafe(32)      # for scripts on this computer run by the same user (build_public.py): read access to /api/meta
CONF.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
with open(os.open(CONF.parent / f"local_token_{sys.argv[1] if len(sys.argv) > 1 else 8770}", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as _f:
    _f.write(LOCAL_TOKEN)


def audit(user, what):
    CONF.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(os.open(AUDIT, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{user}\t{what}\n")
_argv, sys.argv = sys.argv, sys.argv[:1]
from firmsim.econsim import sim_engine as E, sim_step3 as S3, sim_ask as ASK  # noqa: E402
sys.argv = _argv
if conf().get("local_url"): ASK.LOCAL_URL = conf()["local_url"]
RES = ROOT / "date_firmsim_v2" / "results" / "budget_sim"
LOCK = threading.Lock()


def measure_args(q):
    g = lambda k: float(q[k][0]) if k in q and q[k][0] != "" else None
    a = dict(ceiling=g("ceiling"), rate=g("rate"), rate_high=g("rate_high"), threshold=g("threshold"), profit_tax=g("profit_tax"))
    if "employee_rule" in q:
        a["employee_rule"] = q["employee_rule"][0] != "0"
    if a["rate_high"] is None or a["threshold"] is None:
        a["rate_high"] = a["threshold"] = None
    assert a["ceiling"] is None or 0 <= a["ceiling"] <= 2_000_000
    assert all(a[k] is None or 0 <= a[k] <= 0.5 for k in ("rate", "rate_high", "profit_tax"))
    return a


def panel_tables():
    """Evidence of the paper on the panel of 12,800 firms a year. Every forecast uses the accounts of t-2 (25 Dec)."""
    D = RES / "direct_owner_panel_20261211"
    def rows(name):
        with open(D / name, newline="") as f:
            return list(csv.DictReader(f))
    num = lambda x: float(x) if x not in ("", None) else None
    YEARS = [str(y) for y in range(2018, 2027)]
    # every language model against the matched historical forecast, the regression and the boosting on the accounts of t-2 (all_models_1222.py)
    drop = lambda k: "tm1" in k or k.endswith("_law") or k in ("err_rule", "rule_vs_model", "lo_rule_model", "hi_rule_model")
    models = {}
    for r in rows("all_models_20261222.csv"):
        models.setdefault(r["model"], {})[r["period"]] = {k: num(v) for k, v in r.items() if k not in ("model", "period") and not drop(k)}
    mech = {r["year"]: num(r["err_mech_t2_m_k"]) for r in rows("mechanical_t2_20261215.csv")}
    t2 = {r["year"]: r for r in rows("info_t2_20261214.csv")}
    valued = {r["year"]: num(r["valued"]) for r in rows("haiku_allyears_20261212.csv")}
    KEY = dict(haiku="err_haiku", qwen="err_qwen", gptoss="err_gptoss", sol="err_sol", nemotron="err_nem", pair="err_pair")
    years = [dict(year=y, valued=valued.get(y), err_matched=models["haiku"][y]["err_tm2m_pooled"], err_regression=num(t2[y]["err_regression_t2"]),
                  err_boosting=num(t2[y]["err_boosting_t2"]), err_mechanical=mech[y], **{v: models[k][y]["err"] for k, v in KEY.items()}) for y in YEARS + ["2018-2026"]]
    exposure = [dict(year=r["year"], exposure_rule_uses={"AI": "AI", "law": "forecast"}[r["exposure_rule_uses"]]) for r in rows("ai_use_indicator_annual_20261212.csv") if r["year"] in YEARS]
    # the change against the preceding rules kept, for every language model, combined and by tax (score_impact.py, 22 Dec)
    impactm = [dict(model=r["model"], year=r["year"], component=r["component"], line=r["tax_line"], v=float(r["mn_lei"]), lo=float(r["lo95"]), hi=float(r["hi95"]))
               for r in rows("impact_models_20261222.csv")]
    # the four historical forecasts on the accounts of t-2 (rates of the years since 2023 or of all earlier years; firms matched or not)
    lawvar = [dict(year=r["year"], **{k: num(r[k]) for k in r if k.startswith("err_tm2")}) for r in rows("law_variants_20261214.csv") if r["year"] in YEARS + ["2018-2026", "2024-2026"]]
    err = lambda k: {y: dict(err=models[k][y]["err"]) for y in models[k]}
    pair = {r["period"]: {k: num(r[k]) for k in ("err", "err_haiku", "err_sol", "gain_sol", "lo_sol", "hi_sol", "gain_haiku", "lo_haiku", "hi_haiku")}
            for r in rows("combine_20261219.csv") if r["model"] == "pair_equal"}
    # Qwen 4 with reasoning on 1,280 firms a year, next to the matched historical forecast, Claude Haiku 5.5 and Qwen 4 without reasoning on the same firms (t2_only_1225.py)
    sub = {(r["model"], r["year"]): r for r in rows("t2_subsample_20261225.csv")}
    think = [dict(year=y, err_matched=num(sub["qwen_think", y]["err_matched"]), err_haiku=num(sub["qwen_think", y]["err_haiku"]), err_think=num(sub["qwen_think", y]["err_model"]),
                  err_nothink=num(sub["qwen_on_qwen_think", y]["err_model"]), gain=num(sub["qwen_think", y]["gain_vs_matched"]), lo=num(sub["qwen_think", y]["lo_matched"]),
                  hi=num(sub["qwen_think", y]["hi_matched"])) for y in YEARS + ["2018-2026"]]
    # microenterprise tax alone: tax by the register on the panel, signed error of each forecast and the gain over the matched historical forecast
    level = {r["year"]: dict(panel_register=num(r["panel_register"])) for r in rows("level_check_collections_20261212.csv")}
    modelmicro = {}
    for r in rows("t2_years_20261225.csv"):
        modelmicro.setdefault(r["forecast"], {})[r["year"]] = dict(signed=num(r["signed_micro"]))
    for r in rows("t2_gains_20261225.csv"):
        if r["quantity"] == "micro" and r["against"] == "tm2m_pooled" and r["period"] in YEARS:
            modelmicro[r["model"]][r["period"]].update(gain=num(r["gain"]), lo=num(r["lo"]), hi=num(r["hi"]))
    # the exposure rule with the matched historical forecast as the alternative (21 Dec) and the nine-year gains on microenterprise tax (22 Dec)
    rulealt = [dict(model=r["model"], alternative=r["alternative"], **{k: num(r[k]) for k in ("err_rule", "err_model", "err_alt", "gain_vs_alt", "lo_alt", "hi_alt", "gain_vs_model", "lo_model", "hi_model")})
               for r in rows("sol_exposure_rule_20261221.csv") if r["alternative"] == "tm2m_pooled"]
    microalt = [dict(model=r["model"], against=r["against"], gain=num(r["micro"]), lo=num(r["micro_lo"]), hi=num(r["micro_hi"]))
                for r in rows("by_quantity_gains_20261222.csv") if r["against"] == "tm2m_pooled"]
    # every gain carries the two-step confidence interval, valid when an error is close to zero (inference_check_20261226/exact.py); the subsample of 1,280 firms keeps its percentile confidence interval
    TS = {(r["quantity"], r["model"], r["against"], r["period"]): (float(r["two_step_lo"]), float(r["two_step_hi"])) for r in rows("two_step_20261226.csv")}
    alias = {"2019-2022": "no change of rules", "2018,2023-2026": "change of rules"}
    ts = lambda q, m, h, per: TS[q, m, h, alias.get(per, per)]
    NY = {"2018-2026": 9, "2024-2026": 3, "2019-2022": 4, "2018,2023-2026": 5, "2023-2026": 4, "without 2023": 8, "without 2024": 8}   # the tables of the models and of the average hold sums over the years of a period
    tsum = lambda q, m, h, per: tuple(NY.get(per, 1) * x for x in ts(q, m, h, per))
    for m, d in models.items():
        for per, v in d.items():
            for h in ("tm2_stored", "tm2_pooled", "tm2m_stored", "tm2m_pooled", "regression_t2", "boosting_t2"):
                if v.get("lo_" + h) is not None: v["lo_" + h], v["hi_" + h] = tsum("combined", m, h, per)
    for per, v in pair.items():
        for h in ("sol", "haiku"):
            if v.get("lo_" + h) is not None: v["lo_" + h], v["hi_" + h] = tsum("combined", "pair", h, per)
    for m, d in modelmicro.items():
        for y, v in d.items():
            if "gain" in v: v["lo"], v["hi"] = ts("micro", m, "tm2m_pooled", y)
    for r in rulealt:
        r["lo_alt"], r["hi_alt"] = (9 * x for x in ts("combined", "rule_" + r["model"], "tm2m_pooled", "2018-2026")); r["lo_model"], r["hi_model"] = (9 * x for x in ts("combined", "rule_" + r["model"], r["model"], "2018-2026"))   # this table is in sums over the nine years
    for r in microalt: r["lo"], r["hi"] = ts("micro", r["model"], r["against"], "2018-2026")
    # R3.2 (27 Dec): number and allocation, random reassignment, selection on earlier years, the fifteen candidates and exposure as the share of firms affected (build_evidence_r32.py)
    r32 = json.load(open(D / "evidence_r32.json"))
    for e, x in zip(r32["exposure"], exposure):
        assert e["year"] == x["year"] and (e["share"] > 0.5) == (x["exposure_rule_uses"] == "AI"), e   # the rule: the model where the change of rules affects more than 0.5% of firms
    return dict(r32=r32, rulealt=rulealt, microalt=microalt, models=models, modelmicro=modelmicro, years=years, exposure=exposure, impactm=impactm,
                lawvar=lawvar, qwen4=err("qwen"), gptoss=err("gptoss"), sol=err("sol"), nemotron=err("nemotron"), pair=pair, think=think, level=level)


def reforms():
    """The reforms of 2024, 2025 and 2026 on all firms: the matched historical forecast (accounts of t-2, liabilities valued on the accounts of t-1)
    under the rules of year t and under the rules of t-1 kept, next to the register (national_t2_20261225/national_value.py). Aggregates only."""
    N = json.load(open(RES / "national_t2_20261225.json"))
    out = {}
    for t in (2024, 2025, 2026):
        r, n = E.in_force(t), N[str(t)]
        assert r["firms"] == n["firms"] and all(abs(r["recorded"][k] - n["recorded"][k]) < 1e-6 for k in ("micro", "profit", "both"))
        m = n["forecasts"]["tm2m_pooled"]
        out[str(t)] = dict(year=t, firms=r["firms"], access=r["access"], access_old_law=r["access_old_law"], differs=r["differs"], not_coded=r["not_coded"],
                           recorded={k: n["recorded"][k] for k in ("micro", "profit", "both", "micro_firms")},
                           matched={k: m[k] for k in ("new_law", "old_law", "between_laws", "forecast_less_register")})
    return out


print("loading the statements and the registry ...", flush=True)
t0 = time.time()
META = dict(panel=panel_tables(), reforms=reforms(), base=E.measure())
print(f"ready in {time.time() - t0:.0f} s", flush=True)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200, ctype="application/json; charset=utf-8", cookie=None, location=None):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, default=float).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY"); self.send_header("Referrer-Policy", "no-referrer")
        if cookie is not None: self.send_header("Set-Cookie", f"fs={cookie}; Path=/; HttpOnly; SameSite=Strict" + ("" if cookie else "; Max-Age=0"))
        if location: self.send_header("Location", location)
        self.end_headers(); self.wfile.write(body)

    def session(self):
        c = SimpleCookie(self.headers.get("Cookie", "")); sid = c["fs"].value if "fs" in c else None
        s = SESSIONS.get(sid)
        if not s or s[1] < time.time():
            SESSIONS.pop(sid, None); KEYS.pop(sid, None); return ("open", "guest") if OPEN else (None, None)
        return sid, s[0]

    def body(self):
        n = int(self.headers.get("Content-Length") or 0); assert n <= 20_000
        return json.loads(self.rfile.read(n) or b"{}")

    def auth_post(self, u):
        """Login, first account, logout. The first account can be created only on the computer of the application."""
        ip = self.client_address[0]; b = self.body(); c = conf()
        if u.path == "/api/logout":
            sid, _ = self.session(); SESSIONS.pop(sid, None); KEYS.pop(sid, None); return self.send({"ok": True}, cookie="")
        n, until = FAILS.get(ip, (0, 0))
        if until > time.time(): return self.send({"error": "locked"}, 429)
        name, pw = str(b.get("user", "")).strip(), str(b.get("password", ""))
        if u.path == "/api/setup":
            if c["users"] or ip != "127.0.0.1": return self.send({"error": "forbidden"}, 403)
            if not (3 <= len(name) <= 40 and name.replace("_", "").replace(".", "").isalnum()) or len(pw) < 10: return self.send({"error": "weak"}, 400)
            salt, h = pw_hash(pw); c["users"][name] = dict(salt=salt, hash=h); conf_save(c); audit(name, "first account created")
        else:
            x = c["users"].get(name); ok = bool(x) and hmac.compare_digest(pw_hash(pw, x["salt"])[1], x["hash"])
            if not x: pw_hash(pw)                    # same work for an unknown name
            if not ok:
                n += 1; FAILS[ip] = (n, time.time() + 60 if n % 5 == 0 else 0); audit(name[:40] or "-", f"failed login from {ip}")
                return self.send({"error": "wrong"}, 401)
        FAILS.pop(ip, None); sid = secrets.token_urlsafe(32); SESSIONS[sid] = (name, time.time() + 8 * 3600); audit(name, f"login from {ip}")
        return self.send({"ok": True}, cookie=sid)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            sid, user = self.session()
            if u.path == "/api/meta" and self.client_address[0] == "127.0.0.1" and hmac.compare_digest(self.headers.get("X-Local-Token", ""), LOCAL_TOKEN):
                return self.send(META)
            if u.path == "/login" and OPEN:
                return self.send(b"", 302, location="/")
            if u.path == "/login":
                page = (HERE / "login.html").read_text().replace("__SETUP__", "1" if not conf()["users"] and self.client_address[0] == "127.0.0.1" else "0")
                return self.send(page.encode(), ctype="text/html; charset=utf-8")
            if not user:
                return self.send({"error": "login"}, 401) if u.path.startswith("/api/") else self.send(b"", 302, location="/login")
            if u.path in ("/", "/index.html"):
                return self.send((HERE / "firma_silica_app.html").read_bytes(), ctype="text/html; charset=utf-8")
            if u.path == "/api/meta":
                return self.send(META)
            if u.path == "/api/session":
                return self.send(dict(user=user, keys=sorted(KEYS.get(sid, {})), data=data_status(DATA_DIR), data_saved=conf().get("data_dir"), local_url=ASK.LOCAL_URL,
                                      local=self.client_address[0] == "127.0.0.1", open=OPEN))
            if u.path == "/api/models":
                prov = q["provider"][0]; assert prov in ("claude", "openai", "local")
                k = KEYS.get(sid, {}).get(prov)
                if not k and prov != "local": return self.send({"error": "key"}, 400)
                try:
                    return self.send({"models": ASK.list_models(prov, k)})
                except Exception as e:
                    return self.send({"error": "provider", "detail": type(e).__name__}, 502)
            if u.path == "/api/measure":
                a = measure_args(q)
                with LOCK:
                    m = E.measure(**a); m["run"] = S3.status(**a); m["run"]["busy"] = S3.running()
                    m["scenario"] = S3.score(**a) if any(v["answers"] >= 30 for v in m["run"]["models"].values()) else {}
                    m["ask"] = ASK.status(keys=tuple(KEYS.get(sid, {})), **a)          # the AI owner asked about the measure
                    m["ask_score"] = ASK.score(**a) if any(v["answers"] >= 30 for v in m["ask"]["models"].values()) else {}
                return self.send(m)
            return self.send({"error": "not found"}, 404)
        except Exception as e:
            return self.send({"error": f"{type(e).__name__}: {e}"}, 400)

    def do_POST(self):
        if self.client_address[0] != "127.0.0.1" and not self.client_address[0].startswith("100."):    # this computer or the private network
            self.send_error(403, "runs are started on the computer of the application"); return
        if OPEN and self.client_address[0] != "127.0.0.1":
            self.send_error(403, "without accounts, changes are made on the computer of the application"); return
        u = urlparse(self.path); q = parse_qs(u.query)
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            self.send_error(403, "cross-site request"); return
        try:
            if u.path in ("/api/login", "/api/setup", "/api/logout"):
                return self.auth_post(u)
            sid, user = self.session()
            if not user: return self.send({"error": "login"}, 401)
            if u.path == "/api/key":                      # the key stays in the memory of this process, for this session
                b = self.body(); prov = b.get("provider"); assert prov in ("claude", "openai")
                k = str(b.get("key", "")).strip()
                if k: assert 20 <= len(k) <= 400 and k.isascii() and " " not in k; KEYS.setdefault(sid, {})[prov] = k; audit(user, f"key entered for {prov}")
                else: KEYS.get(sid, {}).pop(prov, None); audit(user, f"key removed for {prov}")
                return self.send({"ok": True, "keys": sorted(KEYS.get(sid, {}))})
            if u.path == "/api/settings":
                if self.client_address[0] != "127.0.0.1": return self.send({"error": "forbidden"}, 403)
                b = self.body()
                if "local_url" in b:
                    url = str(b["local_url"]).strip().rstrip("/")
                    if not local_ok(url): return self.send({"error": "local"}, 400)
                    c = conf(); c["local_url"] = url; conf_save(c); ASK.LOCAL_URL = url; audit(user, "local model server changed")
                    return self.send({"ok": True, "local_url": url})
                d = data_status(str(b.get("data_dir", "")).strip())
                if not d["ok"]: return self.send({"error": "data", "data": d}, 400)
                c = conf(); c["data_dir"] = d["path"]; conf_save(c); audit(user, "database link changed")
                return self.send({"ok": True, "data": d, "restart": d["path"] != DATA_DIR})
            if u.path == "/api/run":
                n = int(q.get("n", ["120"])[0]); assert 20 <= n <= 600
                with LOCK:
                    return self.send(S3.launch(n=n, **measure_args(q)))
            if u.path == "/api/ask":
                n = int(q.get("n", ["120"])[0]); assert 20 <= n <= 600
                b = self.body(); model = str(b["model"]); prov = ASK.provider(model); a = measure_args(q)
                pr = b.get("prices"); pr = (float(pr[0]), float(pr[1])) if pr else None
                bud = float(b["budget"]) if b.get("budget") not in (None, "") else None
                assert bud is None or 0 < bud <= 1000
                with LOCK:
                    out = ASK.launch(model, n=n, api_key=KEYS.get(sid, {}).get(prov), budget=bud, prices=pr, **a)
                if out.get("started"): audit(user, f"asked {model} about {out['key']}, {n} draws" + (f", budget {bud} USD" if prov else ""))
                return self.send(out)
            return self.send({"error": "not found"}, 404)
        except Exception as e:
            return self.send({"error": f"{type(e).__name__}: {e}"}, 400)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8770
    print(f"Firma Silica at http://127.0.0.1:{port}/", flush=True)
    # SIM_HOSTS: further addresses to listen on (a private network address, for the phone); runs can be started only from this computer
    for h in [x for x in os.environ.get("SIM_HOSTS", "").split(",") if x]:
        threading.Thread(target=ThreadingHTTPServer((h, port), H).serve_forever, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
