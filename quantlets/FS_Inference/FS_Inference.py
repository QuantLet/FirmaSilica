"""Tables with the two-step confidence intervals (paper: when_models.tex, quantity.tex, fifteen.tex; Online Appendix: inference_compare.tex,
inference_contrast.tex, inference_coverage.tex). Reads aggregate files only, from the folder of the inference check."""
import re
from pathlib import Path
import quantity_inputs
import numpy as np, pandas as pd
H = Path(__file__).parent; I = H
A = pd.read_csv(I / "two_step_all.csv", dtype={"period": str}).set_index(["quantity", "model", "against", "period"]); C = pd.read_csv(I / "reform_less_no_reform.csv").set_index(["model", "period"])
B = pd.read_csv(I / "fifteen_alternatives.csv").set_index(["model", "period", "comparisons"]); z = np.load(I / "covariance_exact.npz")
P = {(q, int(t), k): v for q, t, k, v in zip(z["quantity"], z["year"], z["forecast"], z["point"])}
N = {"haiku": "Claude Haiku 5.5", "sol": "GPT-6 Sol", "pair": "Average of Claude Haiku 5.5 and GPT-6 Sol", "qwen": "Qwen 4", "gptoss": "gpt-oss-120b", "nemotron": "Nemotron 3.5"}
S = {"haiku": "Claude Haiku 5.5", "sol": "GPT-6 Sol", "qwen": "Qwen 4", "gptoss": "gpt-oss-120b", "nemotron": "Nemotron 3.5"}
Hm = "tm2m_pooled"; REFORM = [2018, 2023, 2024, 2025, 2026]; PLAIN = [2019, 2020, 2021, 2022]; ALL = list(range(2018, 2027))
f = lambda x: f"{x:,.1f}".replace(",", "{,}").replace("-", "$-$"); iv = lambda lo, hi: f"[{f(lo)}, {f(hi)}]"
def err(name, years):
    parts = name.split("+"); return float(np.mean([abs(sum(P["combined", t, k] for k in parts) / len(parts)) for t in years]))
def g(q, m, p, h=Hm): return A.loc[(q, m, h, p)]
def write(name, text): (H / name).write_text(text)

# paper: gain by kind of year
rows = []
for k in ("haiku", "sol", "pair", "qwen", "gptoss", "nemotron"):
    x = [g("combined", k, p) for p in ("no change of rules", "change of rules", "2018-2026")]; rows.append(f"{'Average of the two models' if k == 'pair' else N[k]} & {f(err(k, ALL))} & " + " & ".join(f"{f(r.estimate)} & {iv(r.two_step_lo, r.two_step_hi)}" for r in x) + r"\\")
write("when_models.tex", r"""\begin{table}[htbp]\centering\footnotesize
\caption{Gain of each language model over the matched historical forecast by kind of year}\label{tab:whenmodels}
\setlength{\tabcolsep}{0.5pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrlrlrl@{}}\toprule
 & Mean annual & \multicolumn{2}{c}{No change, 2019--2022} & \multicolumn{2}{c}{Change, 2018 and 2023--2026} & \multicolumn{2}{c}{All years, 2018--2026}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Model & error & Gain & 95\% CI & Gain & 95\% CI & Gain & 95\% CI\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular*}\par\smallskip
\begin{minipage}{\linewidth}\footnotesize Million lei a year. The mean annual error of the model in combined tax liability covers all nine years, and each gain is a mean over the years named. The matched historical forecast uses the same accounts of $t-2$ as the models. The gain is its absolute error less that of the model, so positive values favour the model. The matched historical forecast has mean annual errors of """ + ", ".join(f(err(Hm, y)) for y in (PLAIN, REFORM))[::-1].replace(" ,", " dna ", 1)[::-1] .replace(" and ", " and ") + r""" million lei in the first two periods and """ + f(err(Hm, ALL)) + r""" million over the nine years. Brackets give two-step 95\% confidence intervals (Section~\ref{sec:inference}), each for a single comparison. The average uses equal weights on the probabilities of Claude Haiku 5.5 and GPT-6 Sol. Nemotron 3.5 answers a yes-or-no question in a single pass and cannot call the calculator, so its row reflects both the model and the way the probability is obtained (Online Appendix Table~\sref{tab:nemotron}).\end{minipage}\end{table}
""")

# paper: the fifteen alternatives in the years with a change of rules
alts = list(S) + [a + "+" + b for i, a in enumerate(S) for b in list(S)[i + 1:]]; name = lambda k: " and ".join(S[x] for x in k.split("+")) if "+" in k else S[k]
rows = []
for k in sorted(alts, key=lambda k: err(k, REFORM)):
    one = g("combined", "pair" if k == "haiku+sol" else k, "change of rules"); sim = B.loc[(k, "change of rules", 15)]; assert abs(one.estimate - sim.estimate) < 1e-6
    rows.append(("Average of " if "+" in k else "") + f"{name(k)} & {f(err(k, REFORM))} & {f(one.estimate)} & {iv(one.two_step_lo, one.two_step_hi)} & {iv(sim.two_step_lo, sim.two_step_hi)}" + r"\\")
write("fifteen.tex", r"""\begin{table}[!htbp]\centering\footnotesize
\caption{The five language models and their ten averages of two in the years with a change of rules}\label{tab:fifteen}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrll@{}}\toprule
Forecast & \shortstack[r]{Mean annual\\error} & Gain & \shortstack[l]{95\% confidence\\interval,\\one comparison} & \shortstack[l]{95\% confidence\\interval,\\fifteen comparisons}\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular*}\par\smallskip
\begin{minipage}{\linewidth}\footnotesize Million lei a year, combined tax liability in 2018 and 2023--2026. Each average uses equal weights on the probabilities of two models for each firm. The gain is the mean annual absolute error of the matched historical forecast, """ + f(err(Hm, REFORM)) + r""" million lei, less that of the forecast. Both confidence intervals are two-step confidence intervals (Section~\ref{sec:inference}). The first has a level of 95\% for the comparison taken alone. The second divides the error level by fifteen, so the fifteen confidence intervals hold jointly with a probability of at least 95\%. Forecasts are ordered by their error.\end{minipage}\end{table}
""")

# paper: quantity table, panel B with the two-step confidence intervals
q = (H / "quantity_inputs.tex").read_text(); a, b = g("micro", "haiku", "2018-2026"), g("micro", "sol", "2018-2026")
q2 = re.sub(r"\{288\.9 \[[^\]]*\]\}", lambda m: "{" + f"{f(a.estimate)} {iv(a.two_step_lo, a.two_step_hi)}" + "}", q); q2 = re.sub(r"\{138\.1 \[[^\]]*\]\}", lambda m: "{" + f"{f(b.estimate)} {iv(b.two_step_lo, b.two_step_hi)}" + "}", q2)
assert q2 != q and "Brackets give paired 95\\% confidence intervals." in q2; write("quantity.tex", q2.replace("Brackets give paired 95\\% confidence intervals.", "Brackets give two-step 95\\% confidence intervals (Section~\\ref{sec:inference})."))

# Online Appendix: percentile and two-step confidence intervals side by side
rows = []
for k in ("haiku", "sol", "pair"):
    rows.append(r"\multicolumn{4}{@{}l}{\emph{" + N[k] + r"}}\\")
    for p, lab in (("2018-2026", "2018--2026"), ("change of rules", "Years with a change of rules"), ("no change of rules", "Years without a change"), ("2023-2026", "2023--2026"), ("2024-2026", "2024--2026"), ("without 2023", "Without 2023"), ("2023", "2023")):
        r = g("combined", k, p); rows.append(f"{lab} & {f(r.estimate)} & {iv(r.percentile_lo, r.percentile_hi)} & {iv(r.two_step_lo, r.two_step_hi)}" + r"\\")
rows.append(r"\multicolumn{4}{@{}l}{\emph{Other models, 2018--2026}}\\")
for k in ("qwen", "gptoss", "nemotron"):
    r = g("combined", k, "2018-2026"); rows.append(f"{N[k]} & {f(r.estimate)} & {iv(r.percentile_lo, r.percentile_hi)} & {iv(r.two_step_lo, r.two_step_hi)}" + r"\\")
rows.append(r"\multicolumn{4}{@{}l}{\emph{Between the models, 2018--2026}}\\")
for m, h, lab in (("sol", "haiku", "GPT-6 Sol over Claude Haiku 5.5"), ("pair", "haiku", "Average over Claude Haiku 5.5"), ("pair", "sol", "Average over GPT-6 Sol")):
    r = g("combined", m, "2018-2026", h).copy()
    if m == "pair":
        # The paired limits for the two rows in G.1 also appear in I.4.
        pairs = pd.read_csv(H / "averages.csv", dtype={"period": str}).set_index(["model","period"])
        entry = pairs.loc[("pair_equal","2018-2026")]
        r.percentile_lo, r.percentile_hi = entry["lo_"+h]/9, entry["hi_"+h]/9
    rows.append(f"{lab} & {f(r.estimate)} & {iv(r.percentile_lo, r.percentile_hi)} & {iv(r.two_step_lo, r.two_step_hi)}" + r"\\")
pub = A[A.published_lo.notna()].reset_index(); d = pub.drop_duplicates("distinct"); cnt = d.groupby("quantity").changes.agg(["size", "sum"])
write("inference_compare.tex", r"""\begin{table}[H]\centering\footnotesize
\caption{Percentile and two-step confidence intervals for gains in combined tax liability}\label{tab:inferencecompare}
\begin{tabular*}{.9\linewidth}{@{\extracolsep{\fill}}lrll@{}}\toprule
Period & Gain & \shortstack[l]{Percentile\\confidence interval} & \shortstack[l]{Two-step\\confidence interval}\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular*}\par\smallskip
\begin{minipage}{.9\linewidth}\footnotesize Million lei a year, combined tax liability. The gain is the mean annual absolute error of the forecast used for comparison less that of the forecast evaluated. The percentile confidence interval runs between the 2.5th and 97.5th percentiles of the gain recalculated in 3{,}000 replicates. The last two percentile confidence intervals use the same paired replicates as Table~\ref{tab:combine}. The two-step confidence interval is defined in this subsection. Of the """ + str(int(cnt.loc["combined", "size"])) + r""" distinct comparisons of combined tax liability between forecasts and periods that we computed, """ + str(int(cnt.loc["combined", "sum"])) + r""" have a percentile confidence interval that excludes zero and a two-step confidence interval that includes it. No comparison changes sign.\end{minipage}\end{table}
""")

rows = []
for k in ("haiku", "sol", "pair", "qwen", "gptoss", "nemotron"):
    a, b = C.loc[(k, "all nine years")], C.loc[(k, "without 2023")]; rows.append(f"{'Average of the two models' if k == 'pair' else N[k]} & {f(a.estimate)} & {iv(a.two_step_lo, a.two_step_hi)} & {f(b.estimate)} & {iv(b.two_step_lo, b.two_step_hi)}" + r"\\")
write("inference_contrast.tex", r"""\begin{table}[H]\centering\footnotesize
\caption{Gain in the years with a change of rules less gain in the years without}\label{tab:inferencecontrast}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrlrl@{}}\toprule
 & \multicolumn{2}{c}{2018 and 2023--2026 less 2019--2022} & \multicolumn{2}{c}{2018 and 2024--2026 less 2019--2022}\\\cmidrule(lr){2-3}\cmidrule(l){4-5}
Model & Difference & \shortstack[l]{95\% confidence\\interval} & Difference & \shortstack[l]{95\% confidence\\interval}\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular*}\par\smallskip
\begin{minipage}{\linewidth}\footnotesize Million lei a year. The average is that of Claude Haiku 5.5 and GPT-6 Sol. Each entry is the mean annual gain over the matched historical forecast in the years with a change of rules less the mean annual gain in the four years without one, as a single statistic over all the years involved. Brackets give two-step 95\% confidence intervals. The second pair of columns leaves out 2023.\end{minipage}\end{table}
""")

# Online Appendix: coverage in the simulations
G_ = pd.read_csv(I / "mc_gaussian_pair.csv"); D_ = pd.read_csv(I / "mc_design.csv"); D_ = D_[D_.kind == "gain"]; M_ = pd.read_csv(I / "mc_calibrated.csv"); c3 = lambda x: f"{x:.3f}"
def line(lab, X): return f"{lab} & {c3(X[X.method == 'percentile'].coverage.min())} & {c3(X[X.method == 'two_step_sup'].coverage.min())}" + r"\\"
rows = [r"\multicolumn{3}{@{}l}{\emph{A. Two normal errors in one year, five correlations from $-0.9$ to 0.9}}\\"]
rows += [line(lab, G_[G_.case == k]) for k, lab in (("both zero", "Both errors zero"), ("both near zero, unequal", "Both within half a standard error of zero"), ("equal, same sign", "Equal errors of the same sign"), ("equal, opposite signs", "Equal errors of opposite signs"), ("model zero, reference away", "Error of the model zero"), ("reference zero, model away", "Error of the reference zero"), ("model near zero, reference far", "Error of the model near zero, the other far"), ("both far, unequal", "Both far from zero"))]
rows += [r"\midrule", r"\multicolumn{3}{@{}l}{\emph{B. Repeated stratified samples from a population rebuilt from the panel}}\\", line("Annual gains, 36 comparisons", D_)]
rows += [r"\midrule", r"\multicolumn{3}{@{}l}{\emph{C. Gains over several years, covariance of the replicates}}\\"]
rows += [line(lab, M_[M_.truth == k]) for k, lab in (("estimates", "True errors equal to the estimates"), ("near zero set to zero", "Errors below one standard error set to zero"), ("equal each year", "Equal absolute errors in every year"), ("equal mean", "Equal mean absolute errors"), ("all zero", "All errors zero"), ("adverse: reference zero but one year", "Reference exact in all years but one"))]
write("inference_coverage.tex", r"""\begin{table}[H]\centering\footnotesize
\caption{Lowest simulated coverage of the 95\% confidence intervals for a gain}\label{tab:inferencecoverage}
\begin{tabular*}{.9\linewidth}{@{\extracolsep{\fill}}lrr@{}}\toprule
Configuration & \shortstack[r]{Percentile\\confidence interval} & \shortstack[r]{Two-step\\confidence interval}\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular*}\par\smallskip
\begin{minipage}{.9\linewidth}\footnotesize Share of simulated samples in which the confidence interval contains the true gain; each entry is the lowest share over the configurations of the row. Panel A uses 10{,}000 samples for each of 35 pairs of true errors and five correlations. Panel B draws 2{,}000 stratified samples without replacement for each year, with the stratum sizes of the frame, for Claude Haiku 5.5, GPT-6 Sol and their average against the matched historical forecast and for the two models against each other. Panel C uses 4{,}000 samples for five comparisons and five periods. The Monte Carlo standard error of an entry is at most 0.011.\end{minipage}\end{table}
""")
print(cnt)
