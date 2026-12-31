"""Table 7. Absolute errors in combined tax liability from stored annual aggregates."""
from pathlib import Path
import csv
from decimal import Decimal
from statistics import mean

ROOT = Path(__file__).resolve().parent
YEARS = [str(x) for x in range(2018, 2027)]
def series(file, value, year="year", model=None):
    with (ROOT / file).open(encoding="utf-8") as src:
        pairs = [(r[year], Decimal(r[value])) for r in csv.DictReader(src)
                 if r[year] in YEARS and (model is None or r["model"] == model)]
    if len(pairs) != 9 or set(dict(pairs)) != set(YEARS):
        raise ValueError(f"{file}: expected one aggregate for every year")
    return [dict(pairs)[t] for t in YEARS]

def compute():
    models = {"Claude Haiku 5.5": "haiku", "GPT-6 Sol": "sol", "Qwen 4": "qwen",
              "gpt-oss-120b": "gptoss", "Nemotron 3.5": "nemotron"}
    errors = {label: series("models_by_period.csv","err_model",model=model)
              for label,model in models.items()}
    # The error of the probability average differs from the average of the errors.
    errors["Average of Claude Haiku 5.5 and GPT-6 Sol"] = series(
        "averages.csv", "err", year="period", model="pair_equal")
    errors["Matched historical forecast"] = series("law_versions.csv", "err_tm2m_pooled")
    # Use t-2 accounts. Unknown prior regime is micro. Keep regime if staff is missing.
    errors["Mechanical rule"] = series("mechanical_accounts_t2.csv", "err_mech_t2_m_k")
    errors["Logistic regression"] = series("accounts_t2.csv", "err_regression_t2")
    errors["Boosting"] = series("accounts_t2.csv", "err_boosting_t2")
    if any(not x.is_finite() or x < 0 for row in errors.values() for x in row):
        raise ValueError("Invalid absolute error")
    return [(label, values+[mean(values)]) for label, values in sorted(
        errors.items(), key=lambda item: mean(item[1]))]

def write_tables():
    results=compute()
    for filename,digits in [("errors_by_year.csv", 6), ("table_7.csv", 0)]:
        with (ROOT / filename).open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["forecast",*YEARS,"mean"])
            for name, row in results:
                w.writerow([name]+[f"{x:.{digits}f}" for x in row])
    print("Table 7. Ten forecasts, nine years and their arithmetic means, million lei.")

if __name__=="__main__":
    write_tables()

