"""The tax calculator that the language models can call during the interview (function tax_calculator of the prompt).

For a regime and a scenario of revenue, profit and employees it returns the tax paid by the firm, the dividend tax if all profit
is paid out, and the net income of the owner, in kora. Missing arguments are taken from the accounts shown to the model. An
employee added above the reported staff costs the minimum wage of the year. The calculator applies the rates of the forecast
year; with preceding=True it applies the ceiling and the rates of the year before (2024 and 2025). It warns when the scenario
is above the revenue ceiling or has no employee; it does not establish eligibility."""
import json
from pathlib import Path

C = json.loads((Path(__file__).resolve().parent / "consts.json").read_text())
FX = {int(k): v for k, v in C["FX"].items()}; CEILING = {int(k): v for k, v in C["CEILING"].items()}
MIN_WAGE_LEI = {int(k): v for k, v in C["MIN_WAGE_LEI"].items()}; DIVIDEND_TAX = {int(k): v for k, v in C["DIVIDEND_TAX"].items()}
RATE_THRESHOLD = {int(k): v for k, v in C["RATE_THRESHOLD"].items()}; CAEN_3PCT = set(C["CAEN_3PCT"])
EMPLOYER_COST = C["EMPLOYER_COST"]; NET_WAGE = C["NET_WAGE"]; EMPLOYEE_RULE_FROM = C["EMPLOYEE_RULE_FROM"]; F = C["FACTOR"]
HOTEL = {"5510", "5520", "5530", "5590", "5610", "5621", "5629", "5630"}
TOOL = C["TOOL"]   # the description of the function, as the models receive it


def money(eur): return f"{eur * F:,.0f} kora"


def micro_rate(t, emp, rev, caen):
    """Rate of the microenterprise tax in year t; revenue in euro."""
    if t <= 2015: return 0.03
    if t == 2016: return 0.01 if emp >= 2 else 0.02 if emp == 1 else 0.03
    if t <= 2022: return 0.01 if emp >= 1 else 0.03
    if t in RATE_THRESHOLD: return 0.03 if (rev > RATE_THRESHOLD[t] or str(caen) in CAEN_3PCT) else 0.01
    return 0.01


def tax_calculator(t, caen, defaults, regime, revenue=None, profit=None, employees=None, year="this_year", preceding=False):
    """t forecast year; caen activity code; defaults the revenue, margin and employees of the accounts shown; amounts in kora."""
    assert year == "this_year"
    revenue = defaults["revenue"] if revenue is None else revenue
    profit = float(revenue) * defaults["margin"] if profit is None else profit
    employees = defaults["employees"] if employees is None else employees
    rev, prof, emp = float(revenue) / F, float(profit) / F, float(employees)
    extra = max(emp - defaults["employees"], 0)
    wage = extra * 12 * MIN_WAGE_LEI[t] * EMPLOYER_COST / FX[t - 1]
    prof_net = prof - wage
    d = DIVIDEND_TAX[t]
    if preceding: assert t in (2024, 2025)
    ceiling = 500000 if preceding else CEILING[t]
    note = []
    if regime == "micro":
        if rev >= ceiling:
            note.append(f"revenue is at or above the ceiling ({money(ceiling)}): the micro regime is not available")
        if t >= EMPLOYEE_RULE_FROM and emp < 1:
            note.append("the micro regime requires at least 1 employee")
        rate = float(micro_rate(t - 1 if preceding else t, emp, rev, caen))
        firm_tax = rate * rev
    else:
        rate, firm_tax = None, 0.16 * max(prof_net, 0)
    div = d * max(prof_net - firm_tax, 0)
    conv = lambda x: round(x * F)
    out = {"inputs": {"revenue": conv(rev), "profit": conv(prof), "employees": int(emp), "regime": regime, "year": year}}
    if extra > 0:
        out.update({"cost_of_added_employees": conv(wage), "profit_after_added_employees": conv(prof_net)})
    out.update({"tax_paid_by_firm": conv(firm_tax), "dividend_tax_if_all_profit_paid_out": conv(div),
                "total_tax": conv(firm_tax + div),
                "owner_net_income_if_all_paid_out": conv(prof_net - firm_tax - div)})
    if extra > 0:
        out["net_wage_paid_to_the_employee"] = conv(wage / EMPLOYER_COST * NET_WAGE)
        out["note"] = (f"the {int(extra)} employee(s) above your current staff cost about {conv(wage)} per year at the "
                       f"minimum wage; this cost is already deducted from profit, taxes and your net income above. If "
                       f"the employee is you or a family member, the net wage paid to them stays in your household.")
    if prof_net - firm_tax - div < 0:
        out["warning_loss"] = "owner_net_income is negative: the firm makes a loss that you would have to finance"
    if rate is not None:
        out["micro_rate"] = f"{rate:.0%}"
    if note and not (preceding and t == 2024 and regime == "micro" and str(caen) in HOTEL):   # under the rules of 2023 these activities had a special option
        out["warning"] = "; ".join(note)
    return out
