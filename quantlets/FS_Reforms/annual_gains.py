"""Appendix table: gain of each language model over the matched historical forecast, year by year.
Reads one aggregate result file (no firm-level data) and writes when_models_annual.tex."""
import pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
R = H
d = pd.read_csv(R / 'when_models_sol_20261219.csv', dtype={'year': str})   # the file behind Table tab:whenmodels
q = pd.read_csv(R / 'law_variants_periods_20261219.csv', dtype={'year': str}).set_index('year')
years = [str(t) for t in range(2018, 2027)]
BLOCKS = ((('haiku', 'Claude Haiku 5.5'), ('sol', 'GPT-6 Sol'), ('qwen', 'Qwen 4')), (('gptoss', 'gpt-oss-120b'), ('nemotron', 'Nemotron 3.5')))
h = d[d.model == 'haiku'].set_index('year')
for t in years:   # the Claude Haiku 5.5 column must reproduce the matched column of Table tab:when
    assert all(abs(h.loc[t, c + 'tm2m_pooled'] - q.loc[t, c + 'tm2m_pooled']) < 1e-9 for c in ('gain_', 'lo_', 'hi_')), t
n = lambda x: f'{x:,.1f}'.replace('-', '$-$')
cell = lambda k, t: (lambda r: f"{n(r['gain_tm2m_pooled'])} & [{n(r['lo_tm2m_pooled'])}, {n(r['hi_tm2m_pooled'])}]")(d[(d.model == k) & (d.year == t)].iloc[0])
L = [r'\begin{table}[htbp]\centering\footnotesize',
     r'\caption{Annual gain of each language model over the matched historical forecast}\label{tab:whenmodelsannual}',
     r'\setlength{\tabcolsep}{2pt}']
for b, M in enumerate(BLOCKS):
    pad = 3 - len(M)   # the second block leaves the last pair of columns empty, so both blocks align
    L += [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrlrlrl@{}}' + (r'\toprule' if b == 0 else r'\midrule'),
          ' & ' + ' & '.join([r'\multicolumn{2}{c}{' + lab + '}' for _, lab in M] + [r'\multicolumn{2}{c}{}'] * pad) + r'\\' + ''.join(r'\cmidrule(lr){%d-%d}' % (2 + 2 * j, 3 + 2 * j) for j in range(len(M))),
          'Year & ' + ' & '.join([r'Gain & 95\% confidence interval'] * len(M) + [' & '] * pad) + r'\\\midrule']
    L += [t + ' & ' + ' & '.join([cell(k, t) for k, _ in M] + [' & '] * pad) + r'\\' for t in years]
    L += [(r'\bottomrule' if b == len(BLOCKS) - 1 else '') + r'\end{tabular*}' + (r'\par\smallskip' if b == len(BLOCKS) - 1 else r'\par')]
L += [r"\begin{minipage}{\linewidth}\footnotesize Million lei. The gain is the absolute error of the matched historical forecast in combined tax liability less that of the model, so positive values favour the model. Brackets give paired 95\% confidence intervals from 3{,}000 replicates, on the same firms and weights as Table~\mref{tab:whenmodels} of the paper. The Claude Haiku 5.5 columns repeat the first gain and its confidence interval in Table~\ref{tab:when}. Nemotron 3.5 is asked in yes-or-no form and cannot call the calculator (Table~\ref{tab:nemotron}).\end{minipage}\end{table}"]
(H / 'when_models_annual.tex').write_text('\n'.join(L) + '\n')
print((H / 'when_models_annual.tex').read_text())

# R2 caption. A direct comparison with the two-step limits for 2024.
import re
limits = pd.read_csv(H / "two_step_2024.csv").set_index("model")
out = H / "when_models_annual.tex"
format_num = lambda x: f"{x:.1f}".replace("-", "$-$")
def conf(name):
    pair = limits.loc[name]
    return "[" + format_num(pair.two_step_lo) + ", " + format_num(pair.two_step_hi) + "]"
note = '\\begin{minipage}{\\linewidth}\\footnotesize Million lei. The gain is the absolute error of the matched historical forecast in combined tax liability less that of the model, so positive values favour the model. Brackets give paired 95\\% percentile confidence intervals from 3{,}000 replicates. The firms and weights are those of Table~\\mref{tab:whenmodels}. For 2024 the two-step confidence intervals are @HAIKU@ for Claude Haiku 5.5 and @SOL@ for GPT-6 Sol. Table~\\ref{tab:when} also reports the gains of Claude Haiku 5.5. Nemotron 3.5 is asked in yes-or-no form and cannot call the calculator (Table~\\ref{tab:nemotron}).\\end{minipage}\\end{table}'
out.write_text(out.read_text().split(r'\begin{minipage}')[0]+note.replace("@HAIKU@",conf("haiku")).replace("@SOL@",conf("sol"))+"\n")
