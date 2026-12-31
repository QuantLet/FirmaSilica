"""C6-P — probabilistic, history-grounded LLM clone (PROTOCOL_clones.md v1.7 §4).

Same model, server, tool, rules text and news digest as the official C6 (c6_llm, v1.6.2); from v1.7.2 the prompt has
its own layout (user_text_p: numbered sections, year-level text first, firm last) and macro table (c6p_context). Three
changes of substance: (1) the agent states probabilities for each action instead of choosing (verbalised distribution;
Meister et al. 2025); (2) the firm profile shows up to 5 years of the firm's own statements; (3) a real-time outside
view gives what firms of the same cell did in the latest public year. No memory of earlier simulated decisions.
One LLM call per firm-year; an external sampler draws S = 5 decisions from the stated distribution (seeds as §8.2:
SEED + 1000·k + CUI mod 997), so predictions are made with c6_llm.to_predictions exactly as for C6.

Logs: date_firmsim/clones/c6_logs/<model>/<arm>_c6p<tag>/<t>.jsonl (one record per firm-year) and <t>.csv (one row
per firm × sample, same columns as C6 plus the stated probabilities).
Usage (calibration-year pilots, here or on the A30):
    python -m firmsim.clones.c6p_llm --backend openai --base-url http://localhost:8000 \
        --model qwen2.5-72b-instruct-awq --pilot 2019 --workers 16
  (test years, after v1.7 prompt freeze):  ... --test real|anon --official      then here:  --predict real|anon
"""
import argparse
import json
import re
import time

import numpy as np
import pandas as pd

from firmsim.clones import c6_bundle, c6_llm, c6p_bundle
from firmsim.clones.c6_llm import BACKENDS, MAX_ROUNDS, TOOL, VARIANT, legal_regimes, log_path, read_log, run_tools
from firmsim.clones.c6_rules_text import Arm
from firmsim.clones.common import SEED

PROMPT_VERSION = "v1.7.6"   # v1.7.6 (30 Oct, year-by-year legal review, each point checked on sources): 3% from the
# quarter the EUR 60,000 limit is passed (2024-25); the employee condition is checked at the turn of the year; no
# return to micro after leaving it after 1 Jan 2023; opt-out capital stated in RON (real arm); revenue-cap example.
# v1.7.5 (30 Oct, decision after checking art. 51(4)): the same equivalence applied to
# the 1% rate in 2016-2022 (administrator/mandate contract at >= the minimum wage, or part-time contracts adding up
# to one full-time post, count as 1 employee; Law 227/2015 as enacted): a rules line says so for those years.
# v1.7.4 (30 Oct, decision after a GPT-6 Sol review of the prompt): from 2023 the
# employee condition can also be met by an administrator (mandate) contract paid at least the minimum wage (Fiscal Code
# art. 51(4), art. 47): rules line, p_mandate, sampler legality and tool description say so.
# v1.7.3 (30 Oct, decision after the official C6 2023 logs were read): the tax tool's
# owner net income deducts the wage of employees added above current staff (v1.7.2 left it in a text note; Qwen hired
# at 78% of 0-employee firms in 2023 on that figure). Prompt text unchanged.
# v1.7.2 (29 Oct, development on 2019/2021 only): numbered sections, all year-level text before
# the firm, one macro table (two year-ends, four new series), news de-duplicated, firm record as a table, p_revenue_cap
# tied to the micro ceiling. v1.7.1: construct fix for exit, closing facts, more macro, events.
S = 5
P_MIN, P_MAX = 0.01, 0.99

SYSTEM = """You are the owner-manager of a small limited-liability company in {country}. Once a year you consider how \
to run the firm in the coming fiscal year, in your own financial interest as the owner. You can use the tax_calculator tool to \
compare options. All amounts are in {currency}.

When you have thought it through, reply with ONLY a JSON object, no other text, giving how LIKELY you are to do each \
thing this year (probabilities between 0 and 1):
{{"p_keep_operating": probability that the firm still exists at the end of this year and files its annual \
statements, whether it is active or kept dormant (it does not count as kept only if you formally close or liquidate \
it, or abandon it so that it stops filing),
  "p_hire_minimum_employee": probability that you hire one employee on a minimum-wage employment contract that you \
would not hire otherwise (null if the firm already has employees),
  "p_mandate": probability that you or a family member take an administrator (mandate) contract with the firm paid at \
least the minimum wage, to meet the micro regime's employee condition (null if the firm already has employees or the \
condition does not apply this year; before 2023 the condition is the one for the lower micro rate),
  "p_micro": probability that the firm is in the micro regime this year (1 if it is mandatory, 0 if unavailable),
  "p_revenue_cap": probability that you deliberately keep this year's revenue below the micro-regime revenue ceiling \
when it would otherwise exceed it (for example by turning down or delaying work),
  "revenue_cap": the revenue you would stay below, in {currency}, or null,
  "justification": "a few sentences"}}"""


EMPLOYEE_LINE = ("- Eligibility requires at least 1 employee with an employment contract (a firm without one must hire to "
                 "use the regime).")
MANDATE_LINE = ("- Eligibility requires at least 1 employee with an employment contract, or an administrator (mandate) "
                "contract paid at least the minimum gross wage (for example to the owner or a family member); "
                "part-time contracts adding up to one full-time post also count. The condition is checked at the turn "
                "of the year: a firm with none of these must hire or sign such a contract by then to use the regime "
                "this year; a hire later in the year does not give access for this year.")
def fix_line(x, arm):
    """v1.7.6: corrections to single lines of c6_rules_text (frozen for C6), checked against the Fiscal Code."""
    x = re.sub(r"— the 3% applies to all revenue once (.+?) is exceeded\.$",
               r"— once \1 is passed during the year, 3% applies from that quarter on (earlier quarters stay at 1%).", x)
    if x.startswith("- The micro regime is OPTIONAL"):
        x += f" A firm that leaves the micro regime after 1 January {arm.year(2023)} cannot return to it later."
    if arm.name == "real":
        x = re.sub(r"share capital of at least EUR ([\d,]+)", r"share capital of at least RON 45,000 (about EUR \1)", x)
    return x


RATE_LINE = ("- Microenterprise regime: tax on revenue instead of profit tax, at 1% of revenue with at least 1 employee, "
             "3% with no employees.")
RATE_NOTE = ("- For the 1% rate, an administrator (mandate) contract paid at least the minimum gross wage (for example to "
             "the owner or a family member), or part-time contracts adding up to one full-time post, count as 1 "
             "employee.")


# v1.7.1: institutional facts about closing a company (same text in both arms, no country named)
CLOSING = """5. CLOSING A COMPANY (facts)
- Formally closing a company (voluntary dissolution and liquidation) takes several months and has legal, \
accounting and registry costs.
- A company with little or no activity can stay registered at a low yearly cost (bookkeeping and the annual filings); \
it can be reactivated later.
- Tax losses of profit-tax years can be carried forward against future profits."""


TOOL_P = {"type": "function", "function": {
    **TOOL["function"],
    "description": "Tax owed by your firm and by you as owner (dividend tax), and your net income as owner, for a given "
                   "revenue, profit, number of employees and regime, under this year's rules or next year's known rules. "
                   "Profit is before the cost of any employees you add above your current staff; that cost is deducted "
                   "in the result. An administrator (mandate) contract paid at the minimum wage counts as 1 employee "
                   "here and costs about the same. Any parameter you omit is filled with your firm's own figures (expected revenue, last "
                   "year's profit margin, current employees, this year's rules)."}}


def tax_tool_p(t, arm, caen, defaults, regime, revenue=None, profit=None, employees=None, year="this_year"):
    """v1.7.3: c6_llm.tax_tool with the wage of added employees deducted before profit tax, dividend tax and the
    owner's net income (c6_llm, used by the official C6, is not changed)."""
    from firmsim.clones import rules, sim
    from firmsim.clones.c6_llm import CEILING, FX, KNOWN_TP1      # noqa: F401 (as tax_tool)
    revenue = defaults["revenue"] if revenue is None else revenue
    profit = float(revenue) * defaults["margin"] if profit is None else profit
    employees = defaults["employees"] if employees is None else employees
    ty = t + 1 if year == "next_year" and t in sim.RULES_OF_TP1_KNOWN and t + 1 in rules.DIVIDEND_TAX else t
    rev, prof, emp = arm.to_eur(float(revenue)), arm.to_eur(float(profit)), float(employees)
    extra = max(emp - defaults["employees"], 0)
    wage = extra * 12 * rules.MIN_WAGE_LEI[t] * rules.EMPLOYER_COST / FX[t - 1]
    prof_net = prof - wage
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
        rate, firm_tax = None, 0.16 * max(prof_net, 0)
    div = d * max(prof_net - firm_tax, 0)
    conv = (lambda x: round(x)) if arm.name == "real" else (lambda x: round(x * 2.7))
    out = {"inputs": {"revenue": conv(rev), "profit": conv(prof), "employees": int(emp), "regime": regime, "year": year}}
    if extra > 0:
        out.update({"cost_of_added_employees": conv(wage), "profit_after_added_employees": conv(prof_net)})
    out.update({"tax_paid_by_firm": conv(firm_tax), "dividend_tax_if_all_profit_paid_out": conv(div),
                "total_tax": conv(firm_tax + div),
                "owner_net_income_if_all_paid_out": conv(prof_net - firm_tax - div)})
    if extra > 0:
        out["net_wage_paid_to_the_employee"] = conv(wage / rules.EMPLOYER_COST * rules.NET_WAGE)
        out["note"] = (f"the {int(extra)} employee(s) above your current staff cost about {conv(wage)} per year at the "
                       f"minimum wage; this cost is already deducted from profit, taxes and your net income above. If "
                       f"the employee is you or a family member, the net wage paid to them stays in your household.")
    if prof_net - firm_tax - div < 0:
        out["warning_loss"] = "owner_net_income is negative: the firm makes a loss that you would have to finance"
    if rate is not None:
        out["micro_rate"] = f"{rate:.0%}"
    if note:
        out["warning"] = "; ".join(note)
    return out


def run_tools_p(backend, msgs, out, t, arm, r, defaults, calls):
    """c6_llm.run_tools with tax_tool_p."""
    for call_id, args in out["calls"]:
        try:
            if "__invalid__" in args:
                raise ValueError(f"arguments are not valid JSON ({args['__invalid__']})")
            args = {k: v for k, v in args.items() if v not in (None, "")}
            filled = [k for k in ("revenue", "profit", "employees", "year") if k not in args]
            res = tax_tool_p(t, arm, str(r.caen_rev2), defaults, **args)
        except Exception as e:          # malformed arguments are returned to the agent as an error
            res, filled = {"error": f"{type(e).__name__}: {e}"}, []
        calls.append({"arguments": args, "defaults_filled": filled, "result": res})
        msgs.append(backend.tool_message(call_id, json.dumps(res)))


def firm_table(r, arm, t, fc):
    """v1.7.2: profile, then the filed statements of up to 5 years as a table (h1 = t−1), then the revenue forecast."""
    m = lambda v: arm.money(v) if pd.notna(v) else "not reported"
    caen = str(r.caen_rev2) if pd.notna(r.caen_rev2) else ""
    sector = (c6_llm.NACE_EN if VARIANT.get("sector_names", "en") == "en" else c6_llm.CAEN_NAMES).get(caen, "unknown activity")
    regime = {1.0: "micro regime (tax on revenue)", 0.0: "standard profit tax"}.get(r.micro_tax_tm1, "not known")
    L = [f"6. YOUR FIRM at the start of fiscal year {arm.year(t)}",
         f"- Activity: {sector}" + (f" (code {caen})" if arm.name == "real" else ""),
         (f"- Age: {r.age_years:.0f} years" if pd.notna(r.age_years) else "- Age: not known")
         + f"; share capital {m(r.share_capital_eur_tm1)}; equity {m(r.equity_eur_tm1)}; liabilities {m(r.liabilities_eur_tm1)}",
         f"- Tax regime in {arm.year(t - 1)}: {regime}",
         "",
         "Filed statements:",
         f"{'':<10}{'revenue':>18}{'× micro ceiling':>17}{'net result':>18}{'employees':>11}   regime"]
    for k in range(5, 0, -1):
        rev = getattr(r, f"h{k}_rev_eur")
        if pd.isna(rev):
            continue
        ceil, res, emp, mic = (getattr(r, f"h{k}_{c}") for c in ("ceiling_eur", "result_eur", "emp", "micro"))
        rel = f"{rev / ceil:.2f}" if pd.notna(ceil) and ceil > 0 else "n/a"
        L.append(f"{arm.year(int(getattr(r, f'h{k}_year'))):<10}{arm.money(rev):>18}{rel:>17}{m(res):>18}"
                 f"{'n/a' if pd.isna(emp) else f'{emp:.0f}':>11}   "
                 f"{ {1.0: 'micro', 0.0: 'profit tax'}.get(mic, 'not known')}")
    L += ["", f"Expected revenue in {arm.year(t)} if you do nothing special: about {arm.money(fc[1])} "
              f"(plausibly between {arm.money(fc[0])} and {arm.money(fc[2])})."]
    return "\n".join(L)


def news_block(t, arm):
    """The C6 news digest, numbered heading, each story once: a headline is dropped when ≥ 50% of its words (Jaccard)
    are in a headline already kept (the digest repeats some stories in near-identical wording)."""
    from firmsim.clones import c6_context
    L = c6_context.news_text(t, arm).split("\n")
    if len(L) == 1:
        return "3. " + L[0]
    words = lambda s: set(re.findall(r"\w+", s.split(": ", 1)[-1].lower()))
    kept, out = [], [f"3. ECONOMIC AND TAX NEWS HEADLINES OF {arm.year(t - 1)} (as published, translated)"]
    for line in L[1:]:
        w = words(line)
        if all(len(w & k) / max(len(w | k), 1) < 0.5 for k in kept):
            kept.append(w)
            out.append(line)
    return "\n".join(out)


def user_text_p(t, arm, r, fc):
    """v1.7.2: year-level sections 1–5 (identical for every firm of a year and arm: one cached prefix), then the firm."""
    from firmsim.clones import c6p_context
    from firmsim.clones.c6_rules_text import announcements, rules_in_force
    p = arm.year(t - 1)
    rules = []
    for x in rules_in_force(t, arm).split("\n"):
        rules += [MANDATE_LINE] if x == EMPLOYEE_LINE else [x, RATE_NOTE] if x == RATE_LINE else [fix_line(x, arm)]
    parts = [c6p_context.economy_text(t, arm, f"1. THE ECONOMY (latest figures published by the end of each year)"),
             c6p_context.events_text(t, arm, f"2. MAJOR EVENTS OF {p} (as known at the end of {p})"),
             news_block(t, arm),
             "\n".join([f"4. TAX RULES FOR {arm.year(t)} ({arm.country})"] + rules[1:]
                       + ["Announced changes for next year:"] + announcements(t, arm).split("\n")),
             CLOSING,
             firm_table(r, arm, t, fc),
             outside_text(r, arm)]
    return "\n\n".join(x for x in parts if x) + f"\n\nGive your probabilities for fiscal year {arm.year(t)}."


def outside_text(r, arm):
    if pd.isna(r.ov_year):
        return ""
    L = [f"7. WHAT SIMILAR FIRMS DID IN {arm.year(int(r.ov_year))} (similar size relative to the micro ceiling, "
         f"{'no' if r.emp_tm1 == 0 else 'some'} employees; {int(r.ov_n):,} firms)"]
    if pd.notna(r.ov_exit):
        L.append(f"- stopped filing (closed or dormant): {r.ov_exit:.1%}")
    if pd.notna(r.ov_hire0):
        L.append(f"- went from no employees to at least one: {r.ov_hire0:.1%}")
    if pd.notna(r.ov_near):
        L.append(f"- ended the year with revenue just below the micro ceiling (90–100% of it): {r.ov_near:.1%}")
    if pd.notna(r.ov_micro):
        L.append(f"- were in the micro regime: {r.ov_micro:.1%}")
    return "\n".join(L)


def parse_probs(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    for k in ("p_keep_operating", "p_micro", "p_revenue_cap"):
        if not isinstance(d.get(k), (int, float)) or not 0 <= d[k] <= 1:
            return None
    for k in ("p_hire_minimum_employee", "p_mandate"):
        h = d.get(k)
        if h is not None and (not isinstance(h, (int, float)) or not 0 <= h <= 1):
            return None
    return d


def ask(backend, model, t, arm, r, temperature, seed):
    fc = (r.fc10, r.fc50, r.fc90)
    margin = float(np.clip(r.margin_tm1, -1, 0.9)) if pd.notna(r.margin_tm1) else 0.1
    defaults = {"revenue": fc[1] if arm.name == "real" else fc[1] * 2.7, "margin": margin, "employees": float(r.emp_tm1)}
    msgs = [{"role": "system", "content": SYSTEM.format(country=arm.country, currency=arm.currency)},
            {"role": "user", "content": user_text_p(t, arm, r, fc)}]
    calls, tok_in, tok_out, probs, t0, err = [], 0, 0, None, time.time(), None
    for rnd in range(MAX_ROUNDS + 1):
        final = rnd == MAX_ROUNDS
        if final:
            msgs.append({"role": "user", "content": "No more calculations are available. Reply now with ONLY the JSON "
                                                    "object described above."})
        out = backend.chat(model, msgs, None if final else [TOOL_P], temperature, seed)
        tok_in, tok_out = tok_in + out["tok_in"], tok_out + out["tok_out"]
        if out["message"] is None:
            err = out.get("error")
            break
        msgs.append(out["message"])
        if out["calls"] and not final:
            run_tools_p(backend, msgs, out, t, arm, r, defaults, calls)
            continue
        probs = parse_probs(out["content"])
        if probs is None and not final:
            msgs.append({"role": "user", "content": "Reply with ONLY the JSON object described above, with every "
                                                    "probability between 0 and 1."})
            continue
        break
    return probs, dict(messages=msgs, tool_calls=calls, tokens_in=tok_in, tokens_out=tok_out, rounds=rnd + 1,
                       seconds=round(time.time() - t0, 2), error=err, prompt_version=PROMPT_VERSION)


def draws(t, r, probs, seed_key):
    """S effective decisions from the stated probabilities, legal by construction (logged per sample)."""
    rows = []
    for k in range(S):
        rng = np.random.default_rng(int(SEED + 1000 * k + seed_key))
        u = rng.random(5)          # v1.7.4: a fifth uniform for the mandate route; the first four are unchanged
        if probs is None:
            rows.append(dict(sample=k, keep_operating=None, hire_minimum_employee=None, mandate=None, regime=None,
                             revenue_cap=None))
            continue
        clip = lambda p: float(np.clip(p, P_MIN, P_MAX))
        keep = bool(u[0] < clip(probs["p_keep_operating"]))
        hire = bool(r.emp_tm1 == 0 and probs.get("p_hire_minimum_employee") is not None
                    and u[1] < clip(probs["p_hire_minimum_employee"]))
        mandate = bool(r.emp_tm1 == 0 and not hire and probs.get("p_mandate") is not None
                       and u[4] < clip(probs["p_mandate"]))
        allowed = legal_regimes(t, r, hire or mandate)
        regime = ("micro" if u[2] < probs["p_micro"] else "profit_tax") if len(allowed) > 1 else next(iter(allowed))
        cap = probs.get("revenue_cap")
        cap = float(cap) if isinstance(cap, (int, float)) and cap >= 0 and u[3] < clip(probs["p_revenue_cap"]) else None
        rows.append(dict(sample=k, keep_operating=keep, hire_minimum_employee=hire, mandate=mandate, regime=regime,
                         revenue_cap=cap))
    return rows


def run(backend, model, t, arm_name, firms, tag="", workers=16, temperature=0.7, official=False):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    c6_llm.guard(t, official)
    arm = Arm(arm_name)
    info = backend.info(model)
    log = log_path(model, arm_name, t, "_c6p" + tag)
    log.parent.mkdir(parents=True, exist_ok=True)
    done = read_log(log)
    jobs = [r for r in firms.itertuples(index=False) if (int(r.fid), 0) not in done]

    def one(r):
        seed = int(SEED + int(r.seed_key))
        return r, seed, ask(backend, model, t, arm, r, temperature, seed)

    lock = threading.Lock()
    with open(log, "a") as fh, ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, r) for r in jobs]):
            r, seed, (probs, meta) = fut.result()
            rec = dict(model=model, **info, backend=backend.name, arm=arm_name, target_year=t, fid=int(r.fid), sample=0,
                       temperature=temperature, seed=seed, workers=workers, probabilities=probs,
                       draws=draws(t, r, probs, int(r.seed_key)), variant={k: list(v) if isinstance(v, tuple) else v
                                                                             for k, v in VARIANT.items()}, **meta)
            with lock:
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
    recs = read_log(log)
    rows = []
    for r in firms.itertuples(index=False):
        rec = recs.get((int(r.fid), 0))
        if rec is None:
            continue
        p = rec["probabilities"] or {}
        for d in rec["draws"]:
            rows.append(dict(fid=int(r.fid), ok=rec["probabilities"] is not None, n_tool_calls=len(rec["tool_calls"]),
                             tokens_in=rec["tokens_in"], tokens_out=rec["tokens_out"], seconds=rec["seconds"],
                             **{f"stated_{k}": p.get(k) for k in ("p_keep_operating", "p_hire_minimum_employee",
                                                                    "p_mandate", "p_micro", "p_revenue_cap")}, **d))
    D = pd.DataFrame(rows)
    D.to_csv(log.with_suffix(".csv"), index=False)
    return D


def summary(D):
    one = D[D["sample"] == 0]
    return dict(firms=len(one), parsed=round(one.ok.mean(), 3), tool_calls=round(one.n_tool_calls.mean(), 2),
                sec=round(one.seconds.mean(), 1), tok_in=int(one.tokens_in.mean()),
                p_keep=round(one.stated_p_keep_operating.mean(), 3),
                p_hire0=round(one.stated_p_hire_minimum_employee.mean(), 3),
                p_cap=round(one.stated_p_revenue_cap.mean(), 3), p_micro=round(one.stated_p_micro.mean(), 3))


def predict(model, arm_name, years=c6p_bundle.TEST_YEARS, tag=""):
    """Here: predictions from the C6-P logs, with the natural draws of the same firms (c6_llm.to_predictions)."""
    from firmsim.clones.common import load_X, save
    cui = c6_bundle.keys().set_index("fid").cui
    for t in years:
        b = c6p_bundle.load("test", t)
        X = load_X(t).set_index("cui")
        firms = c6_bundle.with_capital(X.loc[b.fid.map(cui).values].reset_index(), t)
        rstar, B = c6_bundle.natural(t, firms)
        assert np.allclose(b.fc50.values, np.percentile(rstar, 50, axis=1)), f"bundle test_{t} does not match the draws"
        D = pd.read_csv(log_path(model, arm_name, t, "_c6p" + tag).with_suffix(".csv"))
        D["cui"] = D.fid.map(cui)
        p1, p3, p4, dr = c6_llm.to_predictions(t, arm_name, firms, D, rstar, B)
        save(f"C6P_{arm_name}", t, firms, p1, p3, p4, dr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=list(BACKENDS), default="openai")
    ap.add_argument("--base-url")
    ap.add_argument("--pilot", type=int, choices=c6p_bundle.PILOT_YEARS)
    ap.add_argument("--test", choices=["real", "anon"])
    ap.add_argument("--predict", choices=["real", "anon"])
    ap.add_argument("--years", type=int, nargs="+", default=list(c6p_bundle.TEST_YEARS))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--official", action="store_true")
    a = ap.parse_args()
    VARIANT.update(context=("macro", "news"), persona="owner", firm_info="full")      # as the v1.6.2 main configuration
    if a.predict:
        predict(a.model, a.predict, a.years, a.tag)
    else:
        be = BACKENDS[a.backend](*([a.base_url] if a.base_url else []))
        if a.pilot:
            firms = c6p_bundle.load("pilot", a.pilot).head(a.limit or 100)
            for arm in ("real", "anon"):
                print(arm, summary(run(be, a.model, a.pilot, arm, firms, tag="_pilot" + a.tag, workers=a.workers)),
                      flush=True)
        elif a.test:
            for t in a.years:
                firms = c6p_bundle.load("test", t).head(a.limit) if a.limit else c6p_bundle.load("test", t)
                print(t, a.test, summary(run(be, a.model, t, a.test, firms, tag=a.tag, workers=a.workers,
                                             official=a.official)), flush=True)
        else:
            ap.error("choose --pilot, --test or --predict")
