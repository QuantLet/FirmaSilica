"""Writes the question put to the AI owner for an illustrative firm and a table of the tax calculator.
The firm is invented: a microenterprise with one employee, revenue of 486,000 kora (180,000 EUR) and profit of 54,000 kora.
example_prompts.txt holds the system text and the question of 2026, the question of 2024 under the preceding rules and the
question of 2024 with neutral labels in place of the calendar years. calculator_examples.csv holds the answer of the calculator
for the same firm under each regime, in every year, and under the preceding rules of 2024 and 2025. No language model is called;
interview.py holds the loop that puts the question to a model."""
import sys
sys.dont_write_bytecode = True
import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE); sys.path.insert(0, str(HERE))
from owner_prompt import SYSTEM, neutral_labels, prompt
from tax_calculator import tax_calculator

FIRM = dict(prior="micro", activity="4711", employees=1, revenue=486000.0, profit=54000.0, capital=110.0)   # invented figures, in kora
parts = [("System text", SYSTEM), ("Question of 2026", prompt(2026, **FIRM)), ("Question of 2024 under the preceding rules", prompt(2024, rules="preceding", **FIRM)),
         ("Question of 2024 with neutral labels", neutral_labels(prompt(2024, **FIRM), 2024))]
Path("example_prompts.txt").write_text("Illustrative firm with invented figures.\n\n" + "\n\n".join(f"===== {title} =====\n{text}" for title, text in parts) + "\n")
defaults = dict(revenue=FIRM["revenue"], margin=FIRM["profit"] / FIRM["revenue"], employees=FIRM["employees"]); rows = []
for year in range(2018, 2027):
    for rules in ("enacted", "preceding") if year in (2024, 2025) else ("enacted",):
        for regime in ("micro", "profit_tax"):
            r = tax_calculator(year, FIRM["activity"], defaults, regime, preceding=rules == "preceding")
            rows.append(dict(year=year, rules=rules, regime=regime, micro_rate=r.get("micro_rate", ""), tax_paid_by_firm=r["tax_paid_by_firm"], dividend_tax=r["dividend_tax_if_all_profit_paid_out"],
                             total_tax=r["total_tax"], owner_net_income=r["owner_net_income_if_all_paid_out"], warning=r.get("warning", "")))
with open("calculator_examples.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(parts[1][1]); print()
for r in rows: print(r)
