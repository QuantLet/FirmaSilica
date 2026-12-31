"""Tables of the decomposition of the error into the number of exits and their allocation (paper: decomposition.tex; Online
Appendix: decomposition_years.tex), from the aggregate files of this folder."""
from pathlib import Path
import pandas as pd
H = Path(__file__).parent; S = pd.read_csv(H / "decomposition_intervals_summary.csv").set_index(["period", "forecast"]); A = pd.read_csv(H / "decomposition_intervals_annual.csv").set_index(["forecast", "year"])
N = {"haiku": "Claude Haiku 5.5", "sol": "GPT-6 Sol", "pair": "Average of Claude Haiku 5.5 and GPT-6 Sol", "qwen": "Qwen 4", "gptoss": "gpt-oss-120b", "nemotron": "Nemotron 3.5", "tm2m_pooled": "Matched historical forecast"}
f = lambda x: f"{x:.1f}".replace("-", "$-$")
rows = []
subsets = []
for k, n in N.items():
    a = S.loc[("2018-2026", k)]
    comp = A.loc[k, ["number","allocation","error"]].abs()
    if sorted(comp.index) != list(range(2018,2027)):
        raise ValueError(k)
    eight = (comp.sum() - comp) / 8
    for yr, line in eight.iterrows():
        subsets.append([k,yr,*line.tolist()])
    def span(field):
        return f"{eight[field].min():.1f}--{eight[field].max():.1f}"
    n = "Average of the two models" if k == "pair" else n
    rows.append(f"{n} & {f(a.mean_abs_number)} & {f(a.mean_abs_allocation)} & {f(a.mean_abs_error)} & {a.pooled_offsetting:.2f} & {span('number')} & {span('allocation')} & {span('error')}\\\\")
    if k == "nemotron": rows.append("\\midrule")
pd.DataFrame(subsets, columns=["forecast","year_omitted","number","allocation","error"]).to_csv(H / "decomposition_omissions.csv", index=False)
(H / "decomposition.tex").write_text(r"""\begin{table}[!htbp]\centering\footnotesize
\caption{Number and allocation components of the error in combined tax liability}\label{tab:decomposition}
\setlength{\tabcolsep}{1.5pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{2018--2026} & \multicolumn{3}{c}{One year omitted}\\\cmidrule(lr){2-5}\cmidrule(l){6-8}
Forecast & Number & Allocation & Error & \shortstack{Offsetting\\index} & Number & Allocation & Error\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Million lei. For each year we sum each component over the three groups of prior regime. We then average its absolute value over the years. The last three columns give the minimum and maximum of the nine eight-year means obtained by omitting one year at a time. The offsetting index is one less the ratio of the sum of the absolute annual errors to the sum of the absolute values of the two annual components. It is descriptive and has no confidence interval. The means of the two components do not add up to the mean error.
\end{minipage}
\end{table}
""")
iv = lambda k, t, c: f"{f(A.loc[(k, t), c])} [{f(A.loc[(k, t), c + '_lo'])}, {f(A.loc[(k, t), c + '_hi'])}]"
K = ["tm2m_pooled", "haiku", "sol", "pair"]; body = []
for c, title in (("number", "Number component"), ("allocation", "Allocation component")):
    body.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\")
    body += [f"{t} & " + " & ".join(iv(k, t, c) for k in K) + "\\\\" for t in range(2018, 2027)]
    if c == "number": body.append("\\midrule")
(H / "decomposition_years.tex").write_text(r"""\begin{table}[H]\centering\scriptsize
\caption{Number and allocation components by year}\label{tab:decompyears}
\setlength{\tabcolsep}{1.5pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
Year & \shortstack[r]{Matched historical\\forecast} & Claude Haiku 5.5 & GPT-6 Sol & \shortstack[r]{Average of\\the two models}\\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Million lei, signed, summed over the three groups of prior regime. The two components of a forecast in a year add up to its signed error in combined tax liability. Brackets give 95\% confidence intervals from the replicates.
\end{minipage}
\end{table}
""")
