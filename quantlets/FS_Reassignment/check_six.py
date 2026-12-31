"""Reproduce Table H.16 and check the earlier two randomisation series using aggregates."""
from pathlib import Path
import csv
from statistics import mean

HERE = Path(__file__).resolve().parent
NAMES = dict(haiku="Claude Haiku 5.5", sol="GPT-6 Sol", qwen="Qwen 4", gptoss="gpt-oss-120b",
             nemotron="Nemotron 3.5", tm2m_pooled="Matched historical forecast")
YEARS = range(2018, 2027)


def rows(path):
    with (HERE / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify():
    ann = rows("six_annual.csv")
    six = {(r["model"], int(r["year"])): r for r in ann}
    check(len(ann) == 54 and set(six) == {(m, y) for m in NAMES for y in YEARS}, "annual coverage")
    base = {(r["forecast"], int(r["year"])): r for r in rows("../FS_Decomposition/decomposition_annual.csv") if r["group"] == "all"}
    joint = {(r["model"], int(r["year"])): r for r in rows("../FS_Decomposition/reassignment_decomposition.csv")}
    h = {int(r["year"]): r for r in rows("reassign_haiku_direct.csv") if r["kind"] == "direct"}
    for k, r in six.items():
        m, t = k
        check(int(r["draws"]) == 10000 and int(r["seed"]) == 1219+t, "permutation design")
        check(int(r["valued"]) == float(base[k]["firms"]) and int(r["cells"]) == int(h[t]["cells"]), "firms or cells")
        check(0 <= int(r["varying_cells"]) <= int(r["cells"]) and 0 <= int(r["movable"]) <= int(r["valued"]), "cell counts")
        check(abs(float(r["signed"]) - float(base[k]["direct"])) < 1e-7, "signed baseline")
        check(abs(float(r["original"]) - abs(float(r["signed"]))) < 1e-7, "absolute error")
        check(float(r["max_count_roundoff"]) < 1e-8, "count invariance")
        if m in ("haiku", "sol"):
            for new, old in [("mean","absolute_mean_after"), ("lo","absolute_lo"), ("hi","absolute_hi"), ("closer","closer")]:
                check(abs(float(r[new])-float(joint[k][old])) < 1e-7, "companion series "+new)
        if m == "haiku":
            check(int(h[t]["seed"]) == 20261216+t, "H.14 seed")
            check(abs(float(r["expected_signed"])-float(h[t]["expected_signed"])) < 1e-7, "H.14 exact expectation")
            check(abs(float(r["signed"])-float(h[t]["observed_signed"])) < 1e-7, "H.14 original")
    print("54 annual errors, 18 companion distributions and 9 exact expectations agree.")
    return six


def fmt(x):
    return f"{x:.1f}".replace("-", "$-$")


def table(data):
    lines = [r"""\begin{table}[!htb]\centering\footnotesize
\caption{Reassigning the probabilities of the five models and the matched historical forecast}\label{tab:sixshuffle}
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule
Forecast & \shortstack[r]{Firm-years\\(\%)} & Original & Reassigned & Change & \shortstack[r]{One year\\omitted} & \shortstack[r]{Years with\\an increase}\\\midrule"""]
    for model, label in NAMES.items():
        a = [data[model, t] for t in YEARS]
        x, y = [[float(r[k]) for r in a] for k in ("original", "mean")]
        d = [j-i for i,j in zip(x,y)]
        omissions = [(sum(d)-i)/8 for i in d]
        pct = 100 * sum(int(r["movable"]) for r in a) / sum(int(r["valued"]) for r in a)
        bounds = f"[{fmt(min(omissions))}, {fmt(max(omissions))}]"
        if model == "tm2m_pooled":
            lines.append(r"\midrule")
        lines.append(" & ".join([label, fmt(pct), fmt(mean(x)), fmt(mean(y)), fmt(mean(d)),
                                 bounds, str(sum(i > 0 for i in d))]) + r" \\")
    lines.append(r"""\bottomrule\end{tabular*}\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Mean annual absolute errors in combined tax liability, million lei, 2018--2026. The percentage is the share of the 108{,}217 firm-years with both tax bills in cells where the forecast assigns at least two different probabilities. We use the same 10{,}000 permutations per year for all six forecasts. The change is the reassigned error less the original error, calculated before rounding. The range gives the extremes on omitting one year at a time. The permutations hold the sample fixed. Neither the range nor the permutation percentiles measure sampling uncertainty. The last column counts years in which the mean over the permutations exceeds the original absolute error.
\end{minipage}\end{table}""")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    result = table(verify())
    (HERE/"six.tex").write_text(result, encoding="utf-8")
    check(result.strip() == (HERE/"../FS_Results/Table_H.16.tex").read_text(encoding="utf-8").strip(), "Table H.16")
    print("Table H.16 reproduced.")
