"""The question put to the AI owner: one text per firm and year, built from the texts in prompt_texts.json and the facts of the firm.

The text has six parts: the forecast date; the economy, as published by the end of the preceding year; the tax rules of the year;
the firm (its last registration in the tax register and its accounts of two years before, t-2); the historical comparison that
follows the prior registration; and the question, which asks for one probability. Amounts are shown in a neutral unit, the kora:
an amount in lei is converted to euro at the exchange rate that the panel uses for the year of the accounts, multiplied by 2.7 and rounded to three
significant digits. prompt(..., rules="preceding") gives the same text with the rules of the year before, for 2024 and 2025;
neutral_labels() replaces the calendar years of the three years up to the forecast year by neutral labels."""
import json
import re
from pathlib import Path

T = json.loads((Path(__file__).resolve().parent / "prompt_texts.json").read_text())
SYSTEM, QUESTION, INSTRUCTION, OUTPUT = T["system"], T["question"], T["instruction"], T["output"]
FACTOR = 2.7
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
FIRM_LINES = ("Activity code:", "Average employees:", "Revenue:", "Accounting profit before tax:")


def kora(lei, eur_ron):
    """Amount in lei as shown to the model."""
    return float(f"{lei / eur_ron * FACTOR:.3g}")


def prior_line(year, prior, prior_2020=None):
    """First line of the firm: the registration in the last register before the forecast date."""
    y = T["years"][str(year)]; when = y["prior_source"]
    if prior == "micro": return when + " listed the company as a microenterprise."
    if prior == "profit": return when + " listed the company under the standard profit tax."
    if year == 2022 and prior_2020 in ("micro", "profit"):   # the register of June 2021 is a partial list; the last complete one is shown
        return y["partial_register"] + (" listed the company as a microenterprise." if prior_2020 == "micro" else " listed the company under the standard profit tax.")
    return "Its prior registration is uncertain."


def prompt(year, prior=None, prior_2020=None, activity="", employees=None, revenue=None, profit=None, capital=None, rules="enacted"):
    """Text of the question for one firm. prior and prior_2020 are 'micro', 'profit' or None; amounts are in kora; a fact that
    the accounts do not report is None and its line is left out. Subscribed capital is shown up to 2022, when the option for
    profit tax depended on it."""
    y = T["years"][str(year)]; fields = []
    if activity: fields.append(f"Activity code: {activity}.")
    if employees is not None: fields.append(f"Average employees: {int(employees)}.")
    items = [("Revenue", revenue), ("Accounting profit before tax", profit)] + ([("Subscribed capital", capital)] if year <= 2022 else [])
    fields += [f"{label}: {x:,.0f} kora." for label, x in items if x is not None]
    known = prior or (prior_2020 if year == 2022 else None)
    comparison = y["comparison"].get(known) if known else None
    firm = "YOUR FIRM\n" + prior_line(year, prior, prior_2020) + "\n" + (y["accounts"] + "\n" + "\n".join(fields) if fields else "No dated company accounts are available.")
    law = y["rules"] if rules == "enacted" else y["rules_preceding"]
    ask = QUESTION.format(target=y["target"]) + "\n" + INSTRUCTION + "\n" + OUTPUT
    return "\n\n".join([y["forecast_date"], y["economy"], "Tax rules for this scenario\n" + law, firm] + ([comparison] if comparison else []) + [ask])


def neutral_labels(text, year):
    """The same text with Year n in place of the calendar years t-2 to t (n counts from 2008); the lines with the firm's figures are kept."""
    out = []
    for line in text.split("\n"):
        if not line.startswith(FIRM_LINES):
            line = re.sub(r"\b(20\d\d)\b", lambda m: f"Year {int(m[1]) - 2008}" if year - 2 <= int(m[1]) <= year else m[0], line)
            line = re.sub(rf"\b({MONTHS}) Year ", r"\1 of Year ", line)
        out.append(line)
    return "\n".join(out)
