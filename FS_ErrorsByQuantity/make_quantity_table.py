"""Main-text table: mean annual error by quantity forecast, 2018-2026, for the five language models and the matched historical forecast,
with the paired gains of Claude Haiku 5.5 and GPT-6 Sol on microenterprise tax alone. Reads two aggregate result files
(no firm-level data) and writes quantity.tex."""
import pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
R = H   # the aggregate files are in this folder
d = pd.read_csv(R / 'by_quantity_20261222.csv').set_index('forecast'); g = pd.read_csv(R / 'by_quantity_gains_20261222.csv').set_index(['model', 'against'])
n = lambda x: f'{x:,.1f}'.replace('-', '$-$').replace(',', '{,}'); i = lambda x: f'{int(round(x)):,}'.replace(',', '{,}')
ROWS = [('haiku', 'Claude Haiku 5.5', '$t-2$'), ('sol', 'GPT-6 Sol', '$t-2$'), ('qwen', 'Qwen 4', '$t-2$'), ('gptoss', 'gpt-oss-120b', '$t-2$'), ('nemotron', 'Nemotron 3.5', '$t-2$'),
        ('tm2m_pooled', 'Matched historical forecast', '$t-2$')]
for k, v in (('haiku', 97.0), ('sol', 60.9), ('qwen', 288.6), ('gptoss', 312.9), ('nemotron', 300.0), ('tm2m_pooled', 164.3)): assert abs(d.loc[k, 'combined'] - v) < .05   # Table tab:summary
for k, v in (('haiku', 93.7), ('sol', 245.6)): assert abs(d.loc[k, 'micro'] - v) < .05                                                          # Table tab:solextra
L = [r'\begin{table}[!htbp]\centering\footnotesize',
     r'\caption{Mean annual error by quantity forecast, 2018--2026}\label{tab:quantity}',
     r'\setlength{\tabcolsep}{3pt}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule',
     r'Forecast & \shortstack[r]{Combined\\liability} & \shortstack[r]{Microenterprise\\tax} & \shortstack[r]{Profit\\tax} & Exits & \shortstack[r]{Brier\\score}\\\midrule',
     r'\multicolumn{6}{@{}l}{\emph{A. Mean annual absolute errors and Brier scores}}\\']
for j, (k, name, acc) in enumerate(ROWS):
    if j == 5: L.append(r'\addlinespace')
    L.append(f"{name} & {n(d.loc[k, 'combined'])} & {n(d.loc[k, 'micro'])} & {n(d.loc[k, 'profit'])} & {i(d.loc[k, 'exits'])} & {d.loc[k, 'brier']:.3f}" + r'\\')
L += [r'\midrule', r'\multicolumn{6}{@{}l}{\emph{B. Reduction of the error in microenterprise tax}}\\',
      r' & \multicolumn{2}{r}{Claude Haiku 5.5} & \multicolumn{3}{r}{GPT-6 Sol}\\']
c = lambda m, h: f"{n(g.loc[(m, h), 'micro'])} [{n(g.loc[(m, h), 'micro_lo'])}, {n(g.loc[(m, h), 'micro_hi'])}]"
for k, name, acc in ROWS[5:]:
    L.append(f"{name} & " + r'\multicolumn{2}{r}{' + c('haiku', k) + r'} & \multicolumn{3}{r}{' + c('sol', k) + r'}\\')
L += [r'\bottomrule\end{tabular*}\par\smallskip',
      r"\begin{minipage}{\linewidth}\footnotesize Million lei, except exits (firms) and the Brier score. Each cell of Panel A is the mean of the nine annual absolute errors; for the Brier score it is the mean of the nine annual scores. All forecasts predict registration from the accounts of $t-2$ and value both taxes on those of $t-1$, for firms with both tax bills available (Table~\ref{tab:valuationcoverage}). Exit errors are survey-weighted counts among the firms that were microenterprises in the preceding year. The Brier score covers all sampled firms, and a lower score indicates more accurate probabilities. Panel B gives the error of the matched historical forecast less that of the model on microenterprise tax alone, so positive values favour the model. Brackets give paired 95\% intervals. Differences use unrounded errors.\end{minipage}\end{table}"]
(H / 'quantity.tex').write_text('\n'.join(L) + '\n'); print((H / 'quantity.tex').read_text())
