"""Appendix table: averages of the probabilities of the language models. Reads combine_20261219.csv and writes combine.tex."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / 'combine_20261219.csv')
g = lambda m, p='2018-2026': d[(d.model == m) & (d.period == p)].iloc[0]
n = lambda x: f'{x:,.1f}'.replace('-', '$-$'); c = lambda r, h: f"{n(r['gain_' + h])} & [{n(r['lo_' + h])}, {n(r['hi_' + h])}]"
assert n(g('pair_equal')['err']) == '454.2' and n(g('pair_prior')['err']) == '524.4' and n(g('four_equal')['err']) == '1,302.6' and n(g('median_five')['err']) == '1,438.6'
assert abs(g('pair_equal')['gain_sol'] - 93.9) < .06 and abs(g('pair_equal', 'without 2024')['gain_sol'] + 21.1) < .06
ROWS = [('pair_equal', 'Two models, equal weights'), ('pair_prior', 'Two models, estimated weight'), ('four_equal', 'Four models, equal weights'), ('median_five', 'Median of five models')]
L = [r'\begin{table}[H]\centering\footnotesize', r'\caption{Averages of the probabilities of the language models}\label{tab:combine}', r'\setlength{\tabcolsep}{1pt}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrlrlrl@{}}\toprule',
     r' & & \multicolumn{6}{c}{Gain over}\\\cmidrule(l){3-8}',
     r' & Mean annual & \multicolumn{2}{c}{historical forecast} & \multicolumn{2}{c}{Claude Haiku 5.5} & \multicolumn{2}{c}{GPT-6 Sol}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}',
     r'Average & error & Gain & 95\% interval & Gain & 95\% interval & Gain & 95\% interval\\\midrule']
for k, lab in ROWS:
    r = g(k).copy(); num = [c0 for c0 in r.index if c0.startswith(('err', 'gain', 'lo_', 'hi_'))]; r[num] = r[num].astype(float) / 9; L.append(f"{lab} & {n(r['err'])} & {c(r, 'tm2m_pooled')} & {c(r, 'haiku')} & {c(r, 'sol')}\\\\")
L += [r'\bottomrule\end{tabular*}\par\smallskip', r'\begin{minipage}{\linewidth}\footnotesize',
      r"Million lei a year, means over 2018--2026. The two models are Claude Haiku 5.5 and GPT-6 Sol, and the four models are those that share the prompt. The probabilities are averaged firm by firm before the tax liability is computed. The gain is the absolute error of the comparison forecast less that of the average, so positive values favour the average. The historical forecast is the matched one. Intervals are paired, from the same replicates as Table~\mref{tab:whenmodels} of the paper. In the second row the weight is estimated on earlier years only: that of Claude Haiku 5.5 for year $t$ minimises the cumulative absolute error of the years before $t$. It is one half in 2018 and 0.12 or 0.13 in each later year.",
      r'\end{minipage}\end{table}', '']
(HERE / 'combine.tex').write_text('\n'.join(L)); print('\n'.join(L[7:11]))
