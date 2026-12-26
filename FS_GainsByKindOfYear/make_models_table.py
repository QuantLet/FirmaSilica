"""Table of the gain of each language model over the matched historical forecast by kind of year.
Reads one aggregate result file (no firm-level data) and writes when_models.tex."""
import pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
R = H   # the aggregate files are in this folder
d = pd.read_csv(R / 'when_models_sol_20261219.csv', dtype={'year': str})   # four decimals, same replicates and seed as Table tab:when
q = pd.read_csv(R / 'law_variants_periods_20261219.csv', dtype={'year': str}).set_index('year')
per = [('2019-2022', 'No change, 2019--2022'), ('2018,2023-2026', 'Change, 2018 and 2023--2026'), ('2018-2026', 'All years, 2018--2026')]
NY = {'2019-2022': 4, '2018,2023-2026': 5, '2018-2026': 9}   # periods: mean per year
h = d[d.model == 'haiku'].set_index('year')
for t, _ in per:   # the Claude Haiku 5.5 row must reproduce the matched column of Table tab:when
    assert all(abs(h.loc[t, c + 'tm2m_pooled'] - q.loc[t, c + 'tm2m_pooled']) < 1e-9 for c in ('gain_', 'lo_', 'hi_')), t
n = lambda x: f'{x:,.1f}'.replace('-', '$-$')
L = [r'\begin{table}[htbp]\centering\footnotesize',
     r'\caption{Gain of each language model over the matched historical forecast by kind of year}\label{tab:whenmodels}',
     r'\setlength{\tabcolsep}{2pt}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrlrlrl@{}}\toprule',
     ' & Mean annual & ' + ' & '.join(r'\multicolumn{2}{c}{' + lab + '}' for _, lab in per) + r'\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
     r'Model & error & Gain & 95\% interval & Gain & 95\% interval & Gain & 95\% interval\\\midrule']
for key, name in (('haiku', 'Claude Haiku 5.5'), ('sol', 'GPT-6 Sol'), ('qwen', 'Qwen 4'), ('gptoss', 'gpt-oss-120b'), ('nemotron', 'Nemotron 3.5')):
    m = d[d.model == key].set_index('year')
    L.append(f"{name} & {n(m.loc['2018-2026', 'err_model'] / 9)} & " + ' & '.join(f"{n(m.loc[t, 'gain_tm2m_pooled'] / NY[t])} & [{n(m.loc[t, 'lo_tm2m_pooled'] / NY[t])}, {n(m.loc[t, 'hi_tm2m_pooled'] / NY[t])}]" for t, _ in per) + r'\\')
L += [r'\bottomrule\end{tabular*}\par\smallskip',
      r"\begin{minipage}{\linewidth}\footnotesize Million lei a year. The mean annual error of the model in combined tax liability covers all nine years, and each gain is a mean over the years named. The matched historical forecast uses the same accounts of $t-2$ as the models. The gain is its absolute error less that of the model, so positive values favour the model. The matched historical forecast has mean annual errors of " + n(h.loc['2019-2022', 'err_tm2m_pooled'] / 4) + ", " + n(h.loc['2018,2023-2026', 'err_tm2m_pooled'] / 5).replace(',', '{,}') + " and " + n(h.loc['2018-2026', 'err_tm2m_pooled'] / 9).replace(',', '{,}') + r" million lei in the three periods. Brackets give paired 95\% intervals from 3{,}000 replicates, on the same firms and weights as Online Appendix Table~\sref{tab:when}. Nemotron 3.5 answers a yes-or-no question in a single pass and cannot call the calculator, so its row reflects both the model and the way the probability is obtained (Online Appendix Table~\sref{tab:nemotron}).\end{minipage}\end{table}"]
(H / 'when_models.tex').write_text('\n'.join(L) + '\n')
print((H / 'when_models.tex').read_text())

# aggregate values behind figures/models_gain.pdf
F = [dict(model=name, period=lab, gain=round(d[d.model == key].set_index('year').loc[t, 'gain_tm2m_pooled'] / NY[t], 1), lo=round(d[d.model == key].set_index('year').loc[t, 'lo_tm2m_pooled'] / NY[t], 1), hi=round(d[d.model == key].set_index('year').loc[t, 'hi_tm2m_pooled'] / NY[t], 1))
     for key, name in sorted((('haiku', 'Claude Haiku 5.5'), ('sol', 'GPT-6 Sol'), ('qwen', 'Qwen 4'), ('gptoss', 'gpt-oss-120b'), ('nemotron', 'Nemotron 3.5')), key=lambda m: d[d.model == m[0]].set_index('year').loc['2018-2026', 'err_model']) for t, lab in per[:2]]   # models ordered by mean annual error
pd.DataFrame(F).to_csv(H / 'models_gain.csv', index=False)
