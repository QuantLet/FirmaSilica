"""Table of absolute errors in combined tax liability by year for every forecast, shaded from green (small) to red (large).
Reads aggregate result files only (no firm-level data) and writes error_heat.tex. The same figures feed the table of the accuracy page of Firma Silica."""
import colorsys
import pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
R = H   # the aggregate files are in this folder
Y = [str(t) for t in range(2018, 2027)]
rd = lambda f, k='year': pd.read_csv(R / f, dtype={k: str})
a = rd('haiku_allyears_20261212.csv').set_index('year')
lv = rd('law_variants_20261214.csv').set_index('year')
w = rd('when_models_sol_20261219.csv')
c = rd('combine_20261219.csv', 'period'); c = c[c.model == 'pair_equal'].set_index('period')
u = rd('mechanical_t2_20261215.csv').set_index('year'); i2 = rd('info_t2_20261214.csv').set_index('year')
m = lambda k: w[w.model == k].set_index('year')['err_model']
# the five models from the unrounded file behind Table tab:whenmodels (the annual file of gpt-oss-120b is rounded to 0.1)
ROWS = [('Claude Haiku 5.5', m('haiku')), ('GPT-6 Sol', m('sol')), ('Qwen 4', m('qwen')), ('gpt-oss-120b', m('gptoss')), ('Nemotron 3.5', m('nemotron')),
        ('Average of Claude Haiku 5.5 and GPT-6 Sol', c['err']),
        ('Matched historical forecast', lv['err_tm2m_pooled']),
        ('Mechanical rule', u['err_mech_t2_m_k']), ('Logistic regression', i2['err_regression_t2']), ('Boosting', i2['err_boosting_t2'])]   # all on the accounts of t-2
T = [(lab, [float(s[t]) for t in Y]) for lab, s in ROWS]
# checks against the nine-year sums printed in Table tab:summary
for lab, want in (('Claude Haiku 5.5', 872.9), ('GPT-6 Sol', 548.0), ('Qwen 4', 2597.6), ('gpt-oss-120b', 2816.2), ('Nemotron 3.5', 2699.9), ('Matched historical forecast', 1478.4),
                  ('Average of Claude Haiku 5.5 and GPT-6 Sol', 454.2), ('Mechanical rule', 2616.4),
                  ('Logistic regression', 4422.9), ('Boosting', 3059.5)):
    got = sum(dict(T)[lab]); assert abs(got - want) < 0.06, (lab, got, want)   # the file of the average keeps annual errors to 0.01
assert all(abs(a.loc[t, 'err_haiku'] - m('haiku')[t]) < .006 for t in Y)
T = sorted([(lab, v, sum(v) / 9) for lab, v in T], key=lambda r: r[2])
mx = max(x for _, v, _ in T for x in v)
def shade(x):   # the scale of the simulator: hue from green (130) to red (0), on (x / largest cell) ** 0.4
    t = (x / mx) ** 0.4; e = abs(2 * t - 1)
    r, gg, b = colorsys.hls_to_rgb(130 * (1 - t) / 360, (44 + 16 * (1 - e)) / 100, .72)
    return r'\cellcolor[RGB]{%d,%d,%d}' % (round(255 * r), round(255 * gg), round(255 * b)) + (r'\color{white}' if t > .8 else '')   # white figures only on the dark red cells
n = lambda x: f'{x:,.0f}'
L = [r'\begin{table}[htbp]\centering\footnotesize',
     r'\caption{Absolute error in combined tax liability by year and forecast}\label{tab:errheat}',
     r'\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{1.25}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' + 'r' * 10 + '@{}}', r'\toprule',
     'Forecast & ' + ' & '.join(Y) + r' & Mean\\', r'\midrule']
L += [lab + ' & ' + ' & '.join(shade(x) + n(x) for x in v) + ' & ' + shade(mn) + r'\textbf{' + n(mn) + r'}\\' for lab, v, mn in T]
L += [r'\bottomrule\end{tabular*}\par\smallskip',
      r"\begin{minipage}{\linewidth}\footnotesize Million lei, on the same firms and weights as Table~\ref{tab:summary}. The last column gives the mean annual error. Forecasts are ordered by the mean. Shading runs from green for small errors through yellow to red for large ones, on one scale for all cells. The 2021 error covers only the observed part of the register. All forecasts predict registration from the accounts of $t-2$. The mechanical rule counts firms with an unknown prior regime as microenterprises and, from 2023, keeps in their regime the firms whose accounts give no number of employees (Online Appendix~\sref{app:unchanged}). Online Appendix~\sref{app:tminus2} describes the regression and the boosting.\end{minipage}\end{table}"]
(H / 'error_heat.tex').write_text('\n'.join(L) + '\n')
print('\n'.join(f'{lab:45s} {mn:7.1f}' for lab, _, mn in T))
