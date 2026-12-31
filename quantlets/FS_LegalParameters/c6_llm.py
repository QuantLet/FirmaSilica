"""C6 — LLM agents (PROTOCOL_clones.md §8.1).

One agent per sample firm and fiscal year t. It reads the firm's statements up to t−1, the rules in force in t and
the changes known during t (c6_rules_text), its own earlier decisions for the firm, and a forecast of its natural
revenue; it may call the C5 tax calculator; it answers with an action and a justification:
  keep_operating (R1) · hire_minimum_employee (R3, firms with 0 employees) · regime (R4, where optional) ·
  revenue_cap (R2: applied to the same natural-revenue draws as C3–C5).
Arms: "real" and "anon" (country unnamed, amounts × 2.7 in "kora", years relabelled), same firms and seeds.
S samples per firm give the probabilities. Every decision is logged in full (JSON lines) under
date_firmsim/clones/c6_logs/<model>/<arm>/<t>.jsonl.

Backends (v1.4.1): "openai" — a vLLM OpenAI-compatible server (/v1/chat/completions, tool parser llama3_json), the
official backend on MareNostrum 5 ACC; "ollama" — /api/chat with native tool calling (the 8B pilot and exploratory
runs). The model name, its digest (Ollama digest or Hugging Face revision), the server version, the sampling
parameters and the seed are logged with each decision.

Firms come from the input bundle (c6_bundle), so the cluster needs no outcome data. Logs are written one decision at a
time and a restarted run skips the (firm, sample) pairs already logged; predictions are made here, from the logs
(--predict). LLM runs on test response years (2018, 2023–2026) are refused unless --official (protocol v1.4.1).
Usage (pilot):   python -m firmsim.clones.c6_llm --model llama3.1:8b-instruct-q8_0 --pilot --year 2019
       (vLLM):   python -m firmsim.clones.c6_llm --backend openai --base-url http://localhost:8000 --model llama3.1-70b-bf16 \
                        --pilot --workers 64
       (full):   ... --full real --official          (then, here:  --predict real)
"""
import argparse
import json
import os
import re
import threading
import time

import numpy as np
import pandas as pd
import requests

from firmsim.clones import c6_bundle, rules, sim
from firmsim.clones.c6_rules_text import Arm, announcements, rules_in_force
from firmsim.clones.common import FX, N_DRAWS, SEED, save
from firmsim.clones.tasks import KNOWN_TP1
from firmsim.inventory import DATA
from firmsim.legal import CEILING

PROMPT_VERSION = "v1.4"      # frozen in PROTOCOL_clones.md after the official 70B pilot (tuning on 2019 only)
NUM_CTX = 8192               # context window per request (prompt + tool rounds stay < 5k tokens); fixed for all models
TOP_P = 0.9                  # v1.4.1: sampling fixed explicitly in every request (Meta's generation_config value)
TEST_YEARS = {2018, 2023, 2024, 2025, 2026}   # response years of the tests: LLM runs only in the official run (v1.4.1)
LOGS = DATA / "clones" / "c6_logs"
MAX_ROUNDS = 6
# v1.6 (draft) design variants, set from the command line; the defaults reproduce v1.4 exactly.
#   context: "macro" and/or "news" paragraphs (c6_context); persona: "owner" (v1.4) or "owner_accountant" (an
#   accountant agent advises first, the owner decides); firm_info: "full" (v1.4) or "empty" (ablation: no firm figures).
VARIANT = dict(context=(), persona="owner", firm_info="full")
CAEN_NAMES = pd.read_csv(DATA / "caen" / "caen_rev2_rev3_crosswalk.csv", dtype=str).drop_duplicates("caen_rev2") \
    .set_index("caen_rev2").name_rev2_ro
# v1.6: English NACE Rev.2 class names (Eurostat codelist NACE_R2; CAEN Rev.2 = NACE Rev.2 at four digits) in both
# arms — the Romanian CAEN names revealed the country in the anonymised arm.
NACE_EN = pd.read_csv(DATA / "caen" / "nace4_en.tsv", sep="\t", header=None, names=["code", "name"], dtype=str) \
    .set_index("code").name

SYSTEM = """You are the owner-manager of a small limited-liability company in {country}. Once a year you decide how \
to run the firm for the coming fiscal year, in your own financial interest as the owner. You can use the \
tax_calculator tool to compare options before deciding. All amounts are in {currency}.

When you have decided, reply with ONLY a JSON object, no other text:
{{"keep_operating": true or false,
  "hire_minimum_employee": true or false,
  "regime": "micro" or "profit_tax",
  "revenue_cap": a number in {currency} or null,
  "justification": "a few sentences explaining your decision"}}
- hire_minimum_employee: whether you will hire one employee on a minimum-wage contract that you would not hire \
otherwise (only relevant if the firm has no employees).
- regime: the tax regime you want this year (if the micro regime is mandatory or unavailable for you, say which \
regime the rules put you in).
- revenue_cap: if you would deliberately keep this year's reported revenue at or below some amount (for example by \
postponing or turning down business), that amount; null if you would not limit revenue."""

TOOL = {"type": "function", "function": {
    "name": "tax_calculator",
    "description": "Tax owed by your firm and by you as owner (dividend tax) for a given revenue, profit, number of "
                   "employees and regime, under this year's rules or next year's known rules. Any parameter you omit "
                   "is filled with your firm's own figures (expected revenue, last year's profit margin, current "
                   "employees, this year's rules).",
    "parameters": {"type": "object", "required": ["regime"],
                   "properties": {
                       "revenue": {"type": "number", "description": "annual revenue"},
                       "profit": {"type": "number", "description": "annual profit before tax"},
                       "employees": {"type": "integer"},
                       "regime": {"type": "string", "enum": ["micro", "profit_tax"]},
                       "year": {"type": "string", "enum": ["this_year", "next_year"]}}}}}


def tax_tool(t, arm, caen, defaults, regime, revenue=None, profit=None, employees=None, year="this_year"):
    """The C5 arithmetic (firmsim.clones.rules), in the arm's currency. `defaults` = the firm's own figures."""
    revenue = defaults["revenue"] if revenue is None else revenue
    profit = float(revenue) * defaults["margin"] if profit is None else profit
    employees = defaults["employees"] if employees is None else employees
    ty = t + 1 if year == "next_year" and t in sim.RULES_OF_TP1_KNOWN and t + 1 in rules.DIVIDEND_TAX else t
    rev, prof, emp = arm.to_eur(float(revenue)), arm.to_eur(float(profit)), float(employees)
    d = rules.DIVIDEND_TAX[ty]
    ceiling = KNOWN_TP1[t] if year == "next_year" else CEILING[t]
    note = []
    if regime == "micro":
        if rev >= ceiling:
            note.append(f"revenue is at or above the ceiling ({arm.money(ceiling)}): the micro regime is not available")
        if ty >= rules.EMPLOYEE_RULE_FROM and emp < 1:
            note.append("the micro regime requires at least 1 employee")
        rate = float(rules.micro_rate(ty, np.array([emp]), np.array([rev]), np.array([caen]))[0])
        firm_tax = rate * rev
    else:
        rate, firm_tax = None, 0.16 * max(prof, 0)
    div = d * max(prof - firm_tax, 0)
    conv = (lambda x: round(x)) if arm.name == "real" else (lambda x: round(x * 2.7))
    out = {"inputs": {"revenue": conv(rev), "profit": conv(prof), "employees": int(emp), "regime": regime, "year": year},
           "tax_paid_by_firm": conv(firm_tax), "dividend_tax_if_all_profit_paid_out": conv(div),
           "total_tax": conv(firm_tax + div), "owner_net_income_if_all_paid_out": conv(prof - firm_tax - div)}
    extra = emp - defaults["employees"]
    if extra > 0:
        out["note"] = (f"profit is taken as given; the {int(extra)} employee(s) above your current staff would cost about "
                       f"{conv(extra * 12 * rules.MIN_WAGE_LEI[t] * rules.EMPLOYER_COST / FX[t - 1])} per year at the minimum wage")
    if rate is not None:
        out["micro_rate"] = f"{rate:.0%}"
    if note:
        out["warning"] = "; ".join(note)
    return out


ACCOUNTANT = """You are the external accountant of a small limited-liability company in {country}. Once a year the \
owner asks you for advice before deciding how to run the firm for the coming fiscal year. You can use the \
tax_calculator tool. All amounts are in {currency}. Reply with your advice to the owner in at most 150 words: which tax \
regime you recommend and why, and anything the owner should consider about hiring or about the level of revenue. \
The owner decides; you only advise."""


def empty_firm_text(arm, t):
    return "\n".join([f"YOUR FIRM at the start of fiscal year {arm.year(t)}:",
                      "- A small limited-liability company. No financial details are given.",
                      "(The tax_calculator needs revenue and profit: give them explicitly.)"])


def firm_text(r, arm, t, forecast, memory):
    def m(v):
        return arm.money(v) if pd.notna(v) else "not reported"
    caen = str(r.caen_rev2) if pd.notna(r.caen_rev2) else ""
    sector = (NACE_EN if VARIANT.get("sector_names", "en") == "en" else CAEN_NAMES).get(caen, "unknown activity")
    regime = {1.0: "micro regime (tax on revenue)", 0.0: "standard profit tax"}.get(r.micro_tax_tm1, "not known")
    L = [f"YOUR FIRM at the start of fiscal year {arm.year(t)}:",
         f"- Activity: {sector}" + (f" (code {caen})" if arm.name == "real" else ""),
         f"- Age: {r.age_years:.0f} years" if pd.notna(r.age_years) else "- Age: not known",
         f"- Revenue: {m(r.rev_eur_tm1)} in {arm.year(t - 1)}, {m(r.rev_eur_tm2)} in {arm.year(t - 2)}",
         f"- Net result {arm.year(t - 1)}: {m(r.net_result_eur_tm1)}",
         f"- Employees (average): {r.emp_tm1:.0f} in {arm.year(t - 1)}"
         + (f", {r.emp_tm2:.0f} in {arm.year(t - 2)}" if pd.notna(r.emp_tm2) else ""),
         f"- Share capital {m(r.share_capital_eur_tm1)}; equity {m(r.equity_eur_tm1)}; liabilities {m(r.liabilities_eur_tm1)}",
         f"- Tax regime in {arm.year(t - 1)}: {regime}",
         f"- Expected revenue for {arm.year(t)} if you do nothing special: about {arm.money(forecast[1])} "
         f"(could plausibly be between {arm.money(forecast[0])} and {arm.money(forecast[2])})"]
    if memory:
        L.append("YOUR EARLIER DECISIONS FOR THIS FIRM:")
        L += [f"- {arm.year(y)}: {d}" for y, d in memory]
    return "\n".join(L)


def parse_decision(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    ok = isinstance(d.get("keep_operating"), bool) and d.get("regime") in ("micro", "profit_tax")
    return d if ok else None


OPT_OUT_CAPITAL_LEI = 45_000      # 2018–2022: opt-out with ≥2 employees and share capital ≥ 45,000 lei (OUG 25/2018)


def legal_regimes(t, r, hires):
    """Regimes the law of year t allows this firm, given whether it hires (observable conditions only)."""
    elig = bool(pd.notna(r.x_elig) and r.x_elig < 1)
    if rules.mandatory(t):
        can_opt_out = t >= 2018 and r.emp_tm1 >= 2 and \
            pd.notna(r.share_capital_eur_tm1) and r.share_capital_eur_tm1 * FX[t - 1] >= OPT_OUT_CAPITAL_LEI
        return {"micro", "profit_tax"} if elig and can_opt_out else ({"micro"} if elig else {"profit_tax"})
    return {"micro", "profit_tax"} if elig and (r.emp_tm1 >= 1 or hires) else {"profit_tax"}


def legal_options_text(t, r, arm):
    elig = bool(pd.notna(r.x_elig) and r.x_elig < 1)
    with_hire, without = legal_regimes(t, r, True), legal_regimes(t, r, False)
    L = ["Your answer is not allowed under this year's rules for your firm. The allowed choices are:"]
    if with_hire != without:
        L.append(f'- if you hire a minimum-wage employee ("hire_minimum_employee": true): regime in {sorted(with_hire)}')
        L.append(f'- if you do not hire: regime in {sorted(without)}')
    else:
        L.append(f"- regime in {sorted(without)}")
    L.append("- keep_operating: true or false; revenue_cap: null or a non-negative amount.")
    if not elig:
        L.append("(Your revenue last year was above the limit that gives access to the micro regime.)")
    L.append("Reply again with ONLY the JSON object.")
    return "\n".join(L)


def legalize(t, r, dec):
    """Check a decision against the law of year t. Returns (decision with legal fields, list of violations).
    Deterministic fallback (used only after the re-ask fails): the firm's current regime if it is still legal,
    otherwise the only legal regime. Unobservable conditions (linked firms, one micro per holder) are not enforced,
    as in C3–C5."""
    if dec is None:
        return None, []
    eff, bad = dict(dec), []
    hires = bool(dec.get("hire_minimum_employee")) and r.emp_tm1 == 0
    allowed = legal_regimes(t, r, hires)
    if dec.get("regime") not in allowed:
        current = {1.0: "micro", 0.0: "profit_tax"}.get(r.micro_tax_tm1)
        fallback = current if current in allowed else sorted(allowed)[0] if len(allowed) == 1 else "micro"
        bad.append(f"regime {dec.get('regime')} not in {sorted(allowed)} → {fallback}")
        eff["regime"] = fallback
    cap = dec.get("revenue_cap")
    if cap is not None and not (isinstance(cap, (int, float)) and cap >= 0):
        bad.append(f"revenue_cap {cap!r} invalid → null")
        eff["revenue_cap"] = None
    if not isinstance(dec.get("hire_minimum_employee"), bool):
        eff["hire_minimum_employee"] = False
    return eff, bad


class Ollama:
    """/api/chat with native tool calling. Messages are logged in Ollama's format."""
    name = "ollama"

    def __init__(self, base_url="http://localhost:11434"):
        self.url = base_url.rstrip("/")

    def info(self, model):
        digest = next((m["digest"] for m in requests.get(f"{self.url}/api/tags", timeout=10).json()["models"]
                       if m["name"] == model), None)
        version = requests.get(f"{self.url}/api/version", timeout=10).json().get("version")
        return dict(digest=digest, server=f"ollama {version}")

    def chat(self, model, msgs, tools, temperature, seed):
        body = {"model": model, "messages": msgs, "stream": False,
                "options": {"temperature": temperature, "seed": seed, "num_ctx": NUM_CTX}}
        if tools:
            body["tools"] = tools
        resp = post(f"{self.url}/api/chat", body).json()
        msg = resp["message"]
        calls = [(None, tc["function"].get("arguments", {})) for tc in msg.get("tool_calls") or []]
        return dict(message={k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")},
                    content=msg.get("content"), calls=calls, tok_in=resp.get("prompt_eval_count", 0),
                    tok_out=resp.get("eval_count", 0), finish=resp.get("done_reason"))

    @staticmethod
    def tool_message(call_id, content):
        return {"role": "tool", "content": content, "tool_name": "tax_calculator"}


class OpenAI:
    """OpenAI-compatible chat completions (vLLM serve --enable-auto-tool-choice --tool-call-parser llama3_json
    --generation-config vllm). Sampling is set explicitly: temperature, top_p = TOP_P, seed; nothing else."""
    name = "openai"

    def __init__(self, base_url="http://localhost:8000"):
        self.url = base_url.rstrip("/")

    def info(self, model):
        try:
            version = requests.get(f"{self.url}/version", timeout=10).json().get("version")
        except (requests.RequestException, ValueError):
            version = None
        return dict(digest=os.environ.get("C6_MODEL_DIGEST"), server=f"vllm {version}")

    def chat(self, model, msgs, tools, temperature, seed):
        body = {"model": model, "messages": msgs, "temperature": temperature, "top_p": TOP_P, "seed": seed}
        if tools:
            body["tools"], body["tool_choice"] = tools, "auto"
        r = post(f"{self.url}/v1/chat/completions", body, ok=(400,))
        resp = r.json()
        if r.status_code == 400:                  # e.g. conversation longer than NUM_CTX: the decision fails
            return dict(message=None, content=None, calls=[], tok_in=0, tok_out=0, finish="error",
                        error=str(resp.get("message") or resp)[:500])
        ch = resp["choices"][0]
        msg = ch["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError as e:
                args = {"__invalid__": f"{e}"}
            calls.append((tc["id"], args))
        keep = {"role": "assistant", "content": msg.get("content")}
        if msg.get("tool_calls"):
            keep["tool_calls"] = [{"id": tc["id"], "type": "function", "function": tc["function"]}
                                  for tc in msg["tool_calls"]]
        u = resp.get("usage") or {}
        return dict(message=keep, content=msg.get("content"), calls=calls, tok_in=u.get("prompt_tokens", 0),
                    tok_out=u.get("completion_tokens", 0), finish=ch.get("finish_reason"))

    @staticmethod
    def tool_message(call_id, content):
        return {"role": "tool", "tool_call_id": call_id, "content": content}


BACKENDS = {"ollama": Ollama, "openai": OpenAI}
SESSION = threading.local()


def post(url, body, ok=(), retries=30):
    """POST with retries on connection errors and 5xx (server starting or restarting). Raises after `retries`, so a
    cluster job stops instead of logging failures that are not the model's."""
    if not hasattr(SESSION, "s"):
        SESSION.s = requests.Session()
    for k in range(retries):
        try:
            r = SESSION.s.post(url, json=body, timeout=900)
            if r.status_code < 400 or r.status_code in ok:
                return r
            if r.status_code < 500:
                r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(min(60, 2 ** k))
    raise RuntimeError(f"server not answering: {url}")


def user_text(t, arm, r, forecast, memory):
    from firmsim.clones import c6_context
    firm = empty_firm_text(arm, t) if VARIANT["firm_info"] == "empty" else firm_text(r, arm, t, forecast, memory)
    ctx = [c6_context.macro_text(t, arm)] if "macro" in VARIANT["context"] else []
    ctx += [c6_context.news_text(t, arm)] if "news" in VARIANT["context"] else []
    # v1.6.2: year-level text first, firm last, so that all firms of a year and arm share one cached prompt prefix
    return "\n\n".join(ctx + [rules_in_force(t, arm)]) \
        + "\n\nKNOWN CHANGES FOR NEXT YEAR:\n" + announcements(t, arm) + "\n\n" + firm


def run_tools(backend, msgs, out, t, arm, r, defaults, calls):
    for call_id, args in out["calls"]:
        try:
            if "__invalid__" in args:
                raise ValueError(f"arguments are not valid JSON ({args['__invalid__']})")
            args = {k: v for k, v in args.items() if v not in (None, "")}
            filled = [k for k in ("revenue", "profit", "employees", "year") if k not in args]
            if VARIANT["firm_info"] == "empty" and {"revenue", "profit"} - set(args):
                raise ValueError("give revenue and profit explicitly (no firm figures are on file)")
            res = tax_tool(t, arm, str(r.caen_rev2), defaults, **args)
        except Exception as e:          # malformed arguments are returned to the agent as an error
            res, filled = {"error": f"{type(e).__name__}: {e}"}, []
        calls.append({"arguments": args, "defaults_filled": filled, "result": res})
        msgs.append(backend.tool_message(call_id, json.dumps(res)))


def advise(backend, model, t, arm, r, forecast, memory, temperature, seed, defaults):
    """owner_accountant: the accountant's advice (free text, tool allowed), logged in full."""
    msgs = [{"role": "system", "content": ACCOUNTANT.format(country=arm.country, currency=arm.currency)},
            {"role": "user", "content": user_text(t, arm, r, forecast, memory)
             + f"\n\nAdvise the owner for fiscal year {arm.year(t)}."}]
    calls, tok_in, tok_out, advice = [], 0, 0, None
    for rnd in range(MAX_ROUNDS + 1):
        out = backend.chat(model, msgs, None if rnd == MAX_ROUNDS else [TOOL], temperature, seed + 500)
        tok_in, tok_out = tok_in + out["tok_in"], tok_out + out["tok_out"]
        if out["message"] is None:
            break
        msgs.append(out["message"])
        if out["calls"] and rnd < MAX_ROUNDS:
            run_tools(backend, msgs, out, t, arm, r, defaults, calls)
            continue
        advice = (out["content"] or "").strip()
        break
    return advice, dict(messages=msgs, tool_calls=calls, tokens_in=tok_in, tokens_out=tok_out)


def decide(backend, model, t, arm, r, forecast, memory, temperature, seed):
    margin = float(np.clip(r.margin_tm1, -1, 0.9)) if pd.notna(r.margin_tm1) else 0.1
    defaults = {"revenue": forecast[1] if arm.name == "real" else forecast[1] * 2.7, "margin": margin,
                "employees": float(r.emp_tm1)}
    adv_log, advice_text, t0 = None, "", time.time()
    if VARIANT["persona"] == "owner_accountant":
        advice, adv_log = advise(backend, model, t, arm, r, forecast, memory, temperature, seed, defaults)
        advice_text = "\n\nYOUR ACCOUNTANT'S ADVICE:\n" + (advice or "(no advice received)")
    msgs = [{"role": "system", "content": SYSTEM.format(country=arm.country, currency=arm.currency)},
            {"role": "user", "content": user_text(t, arm, r, forecast, memory) + advice_text
             + f"\n\nDecide for fiscal year {arm.year(t)}."}]
    calls, tok_in, tok_out = [], 0, 0
    if adv_log:
        tok_in, tok_out = adv_log["tokens_in"], adv_log["tokens_out"]
    reasked, first_illegal, error = False, [], None
    decision = None
    for rnd in range(MAX_ROUNDS + 1):
        final = rnd == MAX_ROUNDS
        if final and VARIANT.get("final_prompt", True):     # v1.6: the last round says that no tool is left
            msgs.append({"role": "user", "content": "No more calculations are available. Reply now with ONLY the "
                                                    "JSON object described above."})
        out = backend.chat(model, msgs, None if final else [TOOL], temperature, seed)
        tok_in += out["tok_in"]
        tok_out += out["tok_out"]
        if out["message"] is None:
            error = out.get("error")
            break
        msgs.append(out["message"])
        if out["calls"] and not final:
            run_tools(backend, msgs, out, t, arm, r, defaults, calls)
            continue
        decision = parse_decision(out["content"])
        if decision is None and not final:
            msgs.append({"role": "user", "content": "Reply with ONLY the JSON object described above."})
            continue
        if decision is not None and not final and not reasked and legalize(t, r, decision)[1]:
            first_illegal = legalize(t, r, decision)[1]
            reasked = True                                   # one re-ask with the legal action set spelled out
            msgs.append({"role": "user", "content": legal_options_text(t, r, arm)})
            continue
        break
    effective, illegal = legalize(t, r, decision)
    return decision, dict(effective=effective, illegal_first=first_illegal, reasked=reasked, illegal=illegal,
                          deterministic_fix=bool(illegal), messages=msgs, tool_calls=calls, tokens_in=tok_in,
                          tokens_out=tok_out, seconds=round(time.time() - t0, 2), rounds=rnd + 1, error=error,
                          prompt_version=PROMPT_VERSION, num_ctx=NUM_CTX,
                          variant={k: list(v) if isinstance(v, tuple) else v for k, v in VARIANT.items()},
                          accountant=adv_log)


def row_of(rec):
    """One row of the decision table from a logged decision."""
    eff = rec["effective"]
    return dict(fid=rec["fid"], sample=rec["sample"], ok=rec["decision"] is not None, n_tool_calls=len(rec["tool_calls"]),
                illegal_first=bool(rec["illegal_first"]), reasked=rec["reasked"], deterministic_fix=rec["deterministic_fix"],
                n_defaults=sum(len(c["defaults_filled"]) for c in rec["tool_calls"]), n_illegal=len(rec["illegal"]),
                tokens_in=rec["tokens_in"], tokens_out=rec["tokens_out"], seconds=rec["seconds"],
                **{k: (None if eff is None else eff.get(k))
                   for k in ("keep_operating", "hire_minimum_employee", "regime", "revenue_cap")})


def read_log(log):
    """Logged decisions, first record per (firm, sample); a truncated last line (job killed mid-write) is ignored."""
    recs = {}
    if log.exists():
        for line in open(log):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs.setdefault((rec.get("fid", rec.get("cui")), rec["sample"]), rec)   # logs before v1.4.1: cui
    return recs


def log_path(model, arm_name, t, tag=""):
    return LOGS / model.replace(":", "_").replace("/", "_") / (arm_name + tag) / f"{t}.jsonl"


def guard(t, official):
    if t in TEST_YEARS and not official:
        raise SystemExit(f"{t} is a test response year: LLM runs on it only in the official run (protocol v1.4.1)")


def run(backend, model, t, arm_name, firms, S=1, temperature=0.7, memory=None, tag="", workers=1, official=False):
    """Decisions for the given bundle firms (c6_bundle; forecast in fc10/fc50/fc90). S: int or one value per firm.
    Each decision is appended to the log as soon as it is made; (firm, sample) pairs already logged are skipped, so a
    killed run resumes where it stopped. Returns one row per firm × sample, in firm order."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    guard(t, official)
    arm = Arm(arm_name)
    info = backend.info(model)
    log = log_path(model, arm_name, t, tag)
    log.parent.mkdir(parents=True, exist_ok=True)
    done = read_log(log)
    Ss = np.full(len(firms), S) if np.isscalar(S) else np.asarray(S)
    jobs = [(i, r, s) for i, r in enumerate(firms.itertuples(index=False)) for s in range(int(Ss[i]))
            if (int(r.fid), s) not in done]

    def one(job):
        i, r, s = job
        seed = int(SEED + 1000 * s + int(r.seed_key))                # = SEED + 1000·sample + (CUI mod 997)
        fc = (r.fc10, r.fc50, r.fc90)
        return job, seed, decide(backend, model, t, arm, r, fc, (memory or {}).get(int(r.fid), []), temperature, seed)

    t0, n = time.time(), 0
    if jobs:
        lock = threading.Lock()
        with open(log, "a") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(one, j) for j in jobs]
            for fut in as_completed(futures):
                (i, r, s), seed, (dec, meta) = fut.result()
                rec = dict(model=model, **info, backend=backend.name, arm=arm_name, target_year=t, fid=int(r.fid),
                           sample=s, temperature=temperature, top_p=TOP_P if backend.name == "openai" else None,
                           seed=seed, workers=workers, decision=dec, **meta)
                with lock:
                    fh.write(json.dumps(rec, default=str) + "\n")
                    fh.flush()
                n += 1
        with open(log.with_suffix(".segments.jsonl"), "a") as fh:     # wall time per run segment (throughput)
            fh.write(json.dumps(dict(start=t0, wall_seconds=round(time.time() - t0, 1), decisions=n, workers=workers,
                                     host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"), **info)) + "\n")
    recs = read_log(log)
    order = {(int(r.fid), s): k for k, (i, r, s) in
             enumerate((i, r, s) for i, r in enumerate(firms.itertuples(index=False)) for s in range(int(Ss[i])))}
    D = pd.DataFrame([row_of(recs[k]) for k in sorted(order, key=order.get) if k in recs])
    D.attrs["wall_seconds"], D.attrs["new_decisions"] = time.time() - t0, n
    return D


def memory_from(D, t):
    """Effective decisions of year t (sample 0) as memory lines for year t+1."""
    mem = {}
    for r in D[D["sample"] == 0].itertuples(index=False):
        if getattr(r, "regime", None) is None:
            continue
        cap = "no revenue limit" if pd.isna(r.revenue_cap) else f"revenue limited to {r.revenue_cap:,.0f}"
        mem[int(r.fid)] = [(t, f"{r.regime.replace('_', ' ')}; hired a minimum-wage employee: "
                               f"{'yes' if r.hire_minimum_employee else 'no'}; {cap}")]
    return mem


def run_full(backend, model, arm_name, years=range(2017, 2027), kind="full", workers=4, temperature=0.7, limit=None,
             tag="", official=False, s_max=None):
    """Full C6 run for one arm on bundle `kind` ("full": general ∪ dense, S = 3 or 5; "dense": the 405B subsample,
    S = 1), years in order so that the memory of the previous year's decisions is available. Resumable: completed
    years are re-read from their logs. Writes the decision table next to each log; predictions are made locally
    (predict)."""
    for t in years:
        guard(t, official)
    memory = {}
    for t in years:
        firms = c6_bundle.load(kind, t)
        if limit:                                             # smoke tests only
            firms = firms.head(limit)
        if s_max:                                             # v1.5: S capped (S = 1 is sample 0 of the full design)
            firms = firms.assign(S=np.minimum(firms.S.values, s_max))
        D = run(backend, model, t, arm_name, firms, S=firms.S.values, temperature=temperature, memory=memory,
                workers=workers, tag=tag, official=official)
        D.to_csv(log_path(model, arm_name, t, tag).with_suffix(".csv"), index=False)
        memory = {**memory, **{k: memory.get(k, [])[-1:] + v for k, v in memory_from(D, t).items()}}  # last 2 years
        print(t, arm_name, summary(D), f"{D.attrs['new_decisions']} new in {D.attrs['wall_seconds'] / 3600:.2f} h",
              flush=True)


def predict(model, arm_name, years=range(2017, 2027), kind="full", tag="", s_max=None):
    """Here, not on the cluster: predictions from the logged decisions, with the natural draws recomputed from the
    same firms in the same order as the bundle. Saves C6_llm_<arm> (C6_llm_<kind>_<arm> for other bundles)."""
    for t in years:
        firms = c6_bundle.firms_for(kind, t)
        rstar, B = c6_bundle.natural(t, firms)                # draws do not depend on S
        if s_max:
            firms["S"] = np.minimum(firms.S.values, s_max)
        b = c6_bundle.load(kind, t)
        cui = c6_bundle.keys().set_index("fid").cui
        assert (b.fid.map(cui).values == firms.cui.values).all() and np.allclose(
            b.fc50.values, np.percentile(rstar, 50, axis=1)), f"bundle {kind}_{t} does not match the local draws"
        D = pd.read_csv(log_path(model, arm_name, t, tag).with_suffix(".csv"))
        D["cui"] = D.fid.map(cui)
        missing = int(firms.S.sum()) - len(D)
        assert missing == 0, f"{t}: {missing} decisions missing"
        p1, p3, p4, draws = to_predictions(t, arm_name, firms, D, rstar, B)
        save(f"C6_llm_{arm_name}" if kind == "full" else f"C6_llm_{kind}_{arm_name}", t, firms, p1, p3, p4, draws)


def to_predictions(t, arm_name, firms, D, rstar, B):
    """Common prediction format from S samples per firm (same conventions as C3–C5)."""
    arm = Arm(arm_name)
    D = D.set_index("cui")
    p1b, p3b = B.rates(firms)
    emp0 = firms.emp_tm1.fillna(0).values == 0
    elig = (firms.x_elig < 1).fillna(False).values
    g = D.groupby(level=0)
    share = lambda col: g[col].apply(lambda v: np.mean([bool(x) for x in v.dropna()]) if v.notna().any() else np.nan) \
        .reindex(firms.cui.values).values
    operate, hire, micro_choice = share("keep_operating"), share("hire_minimum_employee"), \
        g["regime"].apply(lambda v: np.mean(v == "micro")).reindex(firms.cui.values).values
    p_R1 = p1b * np.nan_to_num(operate, nan=1.0)
    p_R3 = np.where(emp0, p3b + (1 - p3b) * np.nan_to_num(hire, nan=0.0), np.nan)
    has_emp = np.where(emp0, np.nan_to_num(hire, nan=0.0), 1.0)
    p_R4 = np.nan_to_num(micro_choice, nan=elig.astype(float))   # effective (legalised) regime choices
    caps = g["revenue_cap"].apply(list).reindex(firms.cui.values)
    report = rstar.copy()
    for i, cl in enumerate(caps.values):     # the cap is taken per sample: draw k follows sample k mod S; no cap = inf
        cl = [arm.to_eur(float(c)) if pd.notna(c) else np.inf for c in (cl if isinstance(cl, list) else [])]
        if cl:
            cap = np.array([cl[k % len(cl)] for k in range(N_DRAWS)])
            report[i] = np.minimum(report[i], cap)
    return p_R1, p_R3, p_R4, sim.to_lei(t, report)


def pilot(backend, model, t=c6_bundle.PILOT_YEAR, S=1, temperature=0.7, workers=1, tag="_pilot", limit=None):
    """100 firms of the 2019 general sample (bundle "pilot"; same firms for every model), both arms."""
    firms = c6_bundle.load("pilot", t)
    if limit:
        firms = firms.head(limit)
    out = {}
    for arm in ("real", "anon"):
        D = run(backend, model, t, arm, firms, S=S, temperature=temperature, tag=tag, workers=workers)
        D.to_csv(log_path(model, arm, t).parent.parent / f"pilot{tag.replace('_pilot', '')}_{arm}_{t}.csv", index=False)
        out[arm] = D
        print(arm, summary(D), f"wall {D.attrs['wall_seconds']:.0f} s for {D.attrs['new_decisions']} new decisions",
              flush=True)
    return out


def summary(D):
    return dict(decisions=len(D), parsed=round(D.ok.mean(), 3), illegal_first=round(D.illegal_first.mean(), 3),
                reasked=round(D.reasked.mean(), 3), deterministic_fix=round(D.deterministic_fix.mean(), 3),
                calls_with_defaults=round((D.n_defaults > 0).mean(), 3), with_tool_call=round((D.n_tool_calls > 0).mean(), 3),
                mean_tool_calls=round(D.n_tool_calls.mean(), 2), sec_per_decision=round(D.seconds.mean(), 1),
                tokens_in=int(D.tokens_in.mean()), tokens_out=int(D.tokens_out.mean()),
                micro=round((D.regime == "micro").mean(), 3) if "regime" in D else None,
                hire=round(D.hire_minimum_employee.fillna(False).astype(bool).mean(), 3) if "hire_minimum_employee" in D else None,
                cap=round(D.revenue_cap.notna().mean(), 3) if "revenue_cap" in D else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Ollama model tag or the vLLM --served-model-name")
    ap.add_argument("--backend", choices=list(BACKENDS), default="ollama")
    ap.add_argument("--base-url", help="server URL (default: Ollama :11434, vLLM :8000)")
    ap.add_argument("--year", type=int, default=c6_bundle.PILOT_YEAR)
    ap.add_argument("--pilot", action="store_true", help="the 100-firm pilot on --year (bundle 'pilot')")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1, help="concurrent agent loops (vLLM batches them)")
    ap.add_argument("--tag", default=None, help="log directory suffix (default _pilot for pilots, none for runs)")
    ap.add_argument("--full", choices=["real", "anon"], help="full run for one arm")
    ap.add_argument("--kind", choices=["full", "dense"], default="full", help="bundle for --full / --predict")
    ap.add_argument("--years", type=int, nargs="+", default=list(c6_bundle.YEARS))
    ap.add_argument("--limit", type=int, help="first N firms per year only (smoke tests)")
    ap.add_argument("--official", action="store_true", help="official run: allows the test response years")
    ap.add_argument("--predict", choices=["real", "anon"], help="here: predictions from the logs of a full run")
    ap.add_argument("--s-max", type=int, help="cap samples per firm (v1.5 official A30 run: 1)")
    ap.add_argument("--context", nargs="*", default=[], choices=["macro", "news"], help="v1.6 context paragraphs")
    ap.add_argument("--persona", default="owner", choices=["owner", "owner_accountant"])
    ap.add_argument("--firm-info", default="full", choices=["full", "empty"])
    a = ap.parse_args()
    VARIANT.update(context=tuple(a.context), persona=a.persona, firm_info=a.firm_info)
    if a.predict:
        predict(a.model, a.predict, years=a.years, kind=a.kind, tag=a.tag or "", s_max=a.s_max)
    else:
        be = BACKENDS[a.backend](*([a.base_url] if a.base_url else []))
        if a.full:
            run_full(be, a.model, a.full, years=a.years, kind=a.kind, workers=a.workers, limit=a.limit,
                     tag=a.tag or "", official=a.official, s_max=a.s_max)
        elif a.pilot:
            pilot(be, a.model, a.year, S=a.samples, workers=a.workers, tag=a.tag or "_pilot", limit=a.limit)
        else:
            ap.error("choose --pilot, --full or --predict")
