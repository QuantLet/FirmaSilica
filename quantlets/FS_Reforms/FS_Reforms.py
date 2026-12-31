"""Simulated change in tax liability of the reforms of 2024 and 2025 for the language models: main table (combined liability by component),
appendix table (each tax) and the values of figures/sim_choice_models.pdf. Reads one aggregate file, impact_models_20261222.csv, and writes impact.tex and impact_tax.tex;
an optional argument names another file and a second one another folder for the output."""
import sys
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent
R = H
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else R / 'impact_models_20261222.csv').set_index(['model', 'year', 'component', 'tax_line'])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None   # another folder for the output
NAME = {'haiku': 'Claude Haiku 5.5', 'sol': 'GPT-6 Sol', 'qwen': 'Qwen 4', 'gptoss': 'gpt-oss-120b', 'nemotron': 'Nemotron 3.5', 'pair': 'Average of the first two'}
assert len(NAME) == d.index.get_level_values(0).nunique() or len(sys.argv) > 1, 'a model is missing'
M = [k for k in NAME if k in d.index.get_level_values(0)]
FIX, CHG, TOT = 'schedule_at_old_choices', 'change_in_choices', 'scenario_change'
for (y, c, l), v in {(2024, FIX, 'combined'): 2943.4, (2024, CHG, 'combined'): -220.1, (2024, TOT, 'combined'): 2723.3, (2025, FIX, 'combined'): 266.7, (2025, CHG, 'combined'): -41.0, (2025, TOT, 'combined'): 225.7,
                     (2024, CHG, 'micro'): -1124.9, (2024, CHG, 'profit'): 904.8, (2025, CHG, 'micro'): -615.1, (2025, CHG, 'profit'): 574.1}.items():
    assert abs(d.loc[('haiku', y, c, l), 'mn_lei'] - v) < .051, (y, c, l)
for k in M:
    for y in (2024, 2025):
        for l in ('micro', 'profit', 'combined'): assert abs(d.loc[(k, y, FIX, l), 'mn_lei'] + d.loc[(k, y, CHG, l), 'mn_lei'] - d.loc[(k, y, TOT, l), 'mn_lei']) < .001
n = lambda x: ('$-$' if round(x, 1) < 0 else '$+$' if round(x, 1) > 0 else '') + f'{abs(x):,.1f}'
b = lambda x: ('$-$' if round(x, 1) < 0 else '') + f'{abs(x):,.1f}'
def cell(k, y, c, l): r = d.loc[(k, y, c, l)]; return f"{n(r.mn_lei)} & [{b(r.lo95)}, {b(r.hi95)}]"
HEAD = {2024: '2024, introduction of the higher rate', 2025: '2025, reduction in the eligibility ceiling'}
def table(cols, caption, label, top, note, size):
    L = [r'\begin{table}[!tb]\centering' + size, r'\caption{' + caption + r'}\label{' + label + '}', r'\setlength{\tabcolsep}{2pt}', r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'rl' * len(cols) + r'@{}}\toprule'] + top
    for y in (2024, 2025):
        L += [('' if y == 2024 else r'\midrule ') + r'\multicolumn{%d}{@{}l}{\emph{%s}}\\' % (1 + 2 * len(cols), HEAD[y])] + [NAME[k] + ' & ' + ' & '.join(cell(k, y, c, l) for c, l in cols) + r'\\' for k in M]
    return '\n'.join(L + [r'\bottomrule\end{tabular*}\par\smallskip', r'\begin{minipage}{\linewidth}\footnotesize ' + note + r'\end{minipage}\end{table}', ''])
a = table([(FIX, 'combined'), (CHG, 'combined'), (TOT, 'combined')], 'Simulated changes in combined tax liability on the panel', 'tab:ownerchanges',
    [r' & \multicolumn{2}{c}{Enacted rules,} & \multicolumn{2}{c}{Change in} & \multicolumn{2}{c}{Total change}\\', r'Model & \multicolumn{2}{c}{probabilities fixed} & \multicolumn{2}{c}{probabilities} & \multicolumn{2}{c}{}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}'],
    r"Million lei, with 95\% confidence intervals in brackets. We use survey weights and value liabilities on the accounts of the preceding year for the 12{,}240 firms with both tax bills in 2024 and 12{,}268 in 2025. The first pair of columns gives the change in liability when the enacted rates and ceiling replace the preceding ones and each firm keeps the probability given under the preceding rules. The second pair gives the further change when the probability given under the enacted rules replaces it, and the third is their sum. The confidence intervals use 3{,}000 paired replicates and hold the answers fixed. Totals use unrounded amounts. The last row of each panel averages the probabilities of Claude Haiku 5.5 and GPT-6 Sol. Under the preceding rules GPT-6 Sol and gpt-oss-120b are asked only about the firms whose two tax bills differ under either set of rules, 10{,}079 in 2024 and 10{,}275 in 2025. The answers of the other firms cannot change combined tax liability. The first calculation changes only the rates in 2024 and the ceiling in 2025. The second uses the registration probabilities under the full set of rules in each prompt. Online Appendix Table~\sref{tab:ownerchangestax} gives each tax.", r'\footnotesize')
NOTE = r"Million lei, with 95\% confidence intervals in brackets. The firms, the weights, the replicates and the components are those of Table~\mref{tab:ownerchanges} of the paper. The last row of each panel averages the probabilities of Claude Haiku 5.5 and GPT-6 Sol. In each year the difference between the total change and the change in probabilities is the effect of the enacted rules with the probabilities held fixed."
L = [r'\begin{table}[!htbp]\centering\footnotesize', r'\caption{Simulated changes in each tax}\label{tab:ownerchangestax}', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrlrl@{}}\toprule',
     r'Model & \multicolumn{2}{c}{Micro tax} & \multicolumn{2}{c}{Profit tax}\\\midrule']
for i, (y, c, h) in enumerate((y, c, h) for y in (2024, 2025) for c, h in ((CHG, 'change in probabilities'), (TOT, 'total change'))):
    L += [('' if i == 0 else r'\midrule ') + r'\multicolumn{5}{@{}l}{\emph{%s, %s}}\\' % (HEAD[y], h)] + [NAME[k] + ' & ' + cell(k, y, c, 'micro') + ' & ' + cell(k, y, c, 'profit') + r'\\' for k in M]
c = '\n'.join(L + [r'\bottomrule\end{tabular*}\par\smallskip', r'\begin{minipage}{\linewidth}\footnotesize ' + NOTE + r'\end{minipage}\end{table}', ''])
for f, t in (('impact.tex', a), ('impact_tax.tex', c)): ((OUT or H) / f).write_text(t)
rows = [dict(year=y, model=NAME[k].replace('the first two', 'Claude Haiku 5.5 and GPT-6 Sol'), change=d.loc[(k, y, CHG, 'combined'), 'mn_lei'], lower=d.loc[(k, y, CHG, 'combined'), 'lo95'], upper=d.loc[(k, y, CHG, 'combined'), 'hi95']) for y in (2024, 2025) for k in M]
pd.DataFrame(rows).round(2).to_csv((OUT or H) / 'sim_choice_models.csv', index=False); print(a); print(c)
