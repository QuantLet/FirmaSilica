"""Online Appendix tables in which every forecast of registration uses the accounts of t-2: the comparator is the matched historical
forecast. Reads aggregate result files only (no firm-level data) and writes the .tex files of this folder."""
import pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent
R = H   # the aggregate files are in this folder
G = pd.read_csv(R / 't2_gains_20261225.csv'); Y = pd.read_csv(R / 't2_years_20261225.csv'); S = pd.read_csv(R / 't2_subsample_20261225.csv', dtype={'year': str})
M = 'tm2m_pooled'; YEARS = list(range(2018, 2027))
n = lambda x: f'{x:,.1f}'.replace('-', '$-$'); i = lambda x: f'{int(round(x)):,}'.replace(',', '{,}')
def g(model, against, period, quantity='combined'):
    x = G[(G.quantity == quantity) & (G.model == model) & (G.against == against) & (G.period == str(period))]; assert len(x) == 1, (model, against, period, quantity); return x.iloc[0]
ci = lambda r: f'{n(r.gain)} [{n(r.lo)}, {n(r.hi)}]'
def write(name, L): (H / name).write_text('\n'.join(L) + '\n'); print(name, len(L), 'lines')
SAMPLE = r'The firms, the weights and the valuation are those of Table~\mref{tab:errheat} of the paper.'
NAME = dict(sol='GPT-6 Sol', qwen='Qwen 4', gptoss='gpt-oss-120b', nemotron='Nemotron 3.5')
PER3 = [(str(t), str(t)) for t in YEARS] + [('2018-2026', 'Mean, 2018--2026'), ('2023-2026', 'Mean, 2023--2026')]

# --- one language model next to the matched historical forecast and Claude Haiku 5.5 (tab:sol, tab:qwen, tab:gptoss, tab:nemotron)
EXTRA = dict(sol='Both models answer as AI owners for all 12{,}800 firms each year.', qwen='Both models answer as AI owners for all 12{,}800 firms each year.',
             gptoss='The gpt-oss-120b model answers as the AI owner for all 12{,}800 firms each year, at its lowest reasoning level.',
             nemotron='Nemotron 3.5 Decision 8B answers as the AI owner for all 12{,}800 firms each year. It receives the prompt given to Claude Haiku 5.5 without the sentence on the calculator, answers a yes-or-no question and returns the probability of a positive answer.')
for k, nm in NAME.items():
    L = [r'\begin{table}[!htbp]\centering\footnotesize', r'\caption{Combined tax liability forecasts for ' + nm + r' and Claude Haiku 5.5}\label{tab:' + k + '}', r'\smallskip', r'\setlength{\tabcolsep}{2pt}',
         r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule',
         r' & \multicolumn{3}{c}{Absolute error} & \multicolumn{2}{c}{Reduction in error from using ' + nm + r'}\\\cmidrule(lr){2-4}\cmidrule(l){5-6}',
         r'Period & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & ' + nm + r' & \shortstack{Relative to\\the matched\\historical} & \shortstack{Relative to\\Claude\\Haiku 5.5}\\\midrule']
    for p, lab in PER3:
        a = g(k, M, p); b = g(k, 'haiku', p); assert abs(a.err_model - b.err_model) < 1e-6
        if p == '2018-2026': L.append(r'\midrule')
        L.append(f'{lab} & {n(a.err_against)} & {n(b.err_against)} & {n(a.err_model)} & {ci(a)} & {ci(b)}' + r'\\')
    L += [r'\bottomrule\end{tabular*}\par\smallskip',
          r'\begin{minipage}{\linewidth}\footnotesize Million lei. ' + SAMPLE + ' ' + EXTRA[k] + r" The last two columns give the comparator's absolute error less that of " + nm + r', with paired 95\% intervals from 3{,}000 replicates. Positive values favour ' + nm + r'. The last two rows give means per year over the years named.\end{minipage}\end{table}']
    write(k + '.tex', L)

# --- subsamples with reasoning (tab:qwenthink, tab:gptossthink)
SUB = dict(qwen_think=('qwen_on_qwen_think', 'qwenthink', r'Qwen 4 with and without reasoning on a subsample of 1{,}280 firms a year', r'\shortstack{Qwen 4,\\reasoning} & \shortstack{Qwen 4,\\no reasoning}', 'Qwen 4 with reasoning', '2pt'),
           gptoss_high=('gptoss_low_on_gptoss_high', 'gptossthink', r'gpt-oss-120b with high and low reasoning on a subsample of 1{,}280 firms a year', r'\shortstack{gpt-oss-120b,\\high reasoning} & \shortstack{gpt-oss-120b,\\low reasoning}', 'gpt-oss-120b with high reasoning', '1.4pt'))
for hi, (lo, lab, cap, head, nm, sep) in SUB.items():
    a = S[S.model == hi].set_index('year'); b = S[S.model == lo].set_index('year'); ans = int(a.answered.iloc[0])
    L = [r'\begin{table}[!htbp]\centering\footnotesize', r'\caption{' + cap + r'}\label{tab:' + lab + '}', r'\smallskip', r'\setlength{\tabcolsep}{' + sep + '}',
         r'\scriptsize' + r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule',
         r' & \multicolumn{4}{c}{Absolute error} & \multicolumn{2}{c}{Reduction from ' + nm + r'}\\\cmidrule(lr){2-5}\cmidrule(l){6-7}',
         r'Period & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & ' + head + r' & \shortstack{Relative to\\the matched\\historical} & \shortstack{Relative to\\Claude\\Haiku 5.5}\\\midrule']
    for p, lb in PER3:
        m = {'2018-2026': 9, '2023-2026': 4, 'without 2024-2025': 7}.get(p, 1); r = a.loc[p]; q = b.loc[p]
        assert abs(r.err_matched - q.err_matched) < .051 and abs(r.err_haiku - q.err_haiku) < .051
        if p == '2018-2026': L.append(r'\midrule')
        L.append(f'{lb} & {n(r.err_matched / m)} & {n(r.err_haiku / m)} & {n(r.err_model / m)} & {n(q.err_model / m)} & {n(r.gain_vs_matched / m)} [{n(r.lo_matched / m)}, {n(r.hi_matched / m)}] & {n(r.gain_vs_haiku / m)} [{n(r.lo_haiku / m)}, {n(r.hi_haiku / m)}]' + r'\\')
    first = r'The subsample is the first 1{,}280 firms of each annual draw in a fixed random order; within each stratum the weights are rescaled to the full draw.' if hi == 'qwen_think' else r'The subsample and the weights are those of Table~\ref{tab:qwenthink}.'
    L += [r'\bottomrule\end{tabular*}\par\smallskip',
          r'\begin{minipage}{\linewidth}\footnotesize Million lei. ' + first + f' All four forecasts are evaluated on the firms with a valid answer from {nm} ({i(ans)} of 11' + r"{,}520). The last two columns give the comparator's absolute error less that of " + nm + r', with paired 95\% intervals from 3{,}000 replicates. Means use unrounded errors.\end{minipage}\end{table}']
    write(lab + '.tex', L)

# --- years left out (tab:leaveout)
LO = [('2018-2026', 'All years, 2018--2026')] + [(f'without {t}', f'Without {t}') for t in YEARS] + [('without 2024, 2025', 'Without 2024, 2025'), ('without 2024, 2026', 'Without 2024, 2026'), ('without 2025, 2026', 'Without 2025, 2026'),
      ('without 2024, 2025, 2026', 'Without 2024, 2025, 2026'), ('2023-2026', '2023--2026 only'), ('2024-2026', '2024--2026 only')]
for k, nm in (('haiku', 'Claude Haiku 5.5'), ('sol', 'GPT-6 Sol')): pass
L = [r'\begin{table}[H]\centering\footnotesize', r'\caption{Claude Haiku 5.5, GPT-6 Sol and the matched historical forecast with years left out}\label{tab:leaveout}', r'\setlength{\tabcolsep}{3pt}',
     r'\begin{tabular}{lrrrrr}\toprule', r' & \multicolumn{3}{c}{Mean annual error} & \multicolumn{2}{c}{Reduction relative to the matched historical}\\\cmidrule(lr){2-4}\cmidrule(l){5-6}',
     r'Years evaluated & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & \shortstack{GPT-6\\Sol} & Claude Haiku 5.5 & GPT-6 Sol\\\midrule']
for p, lab in LO:
    a = g('haiku', M, p); b = g('sol', M, p); L.append(f'{lab} & {n(a.err_against)} & {n(a.err_model)} & {n(b.err_model)} & {ci(a)} & {ci(b)}' + r'\\')
L += [r'\bottomrule\end{tabular}\par\smallskip', r"\begin{minipage}{.97\linewidth}\footnotesize Mean annual error in combined tax over the years evaluated, million lei. We keep the original forecasts fixed and vary only the years included in the mean. The reduction is the matched historical forecast's error less the model's, with a paired 95\% interval from 3{,}000 replicates.\end{minipage}\end{table}"]
write('leaveout.tex', L)

# --- microenterprise tax alone (tab:microline)
MOD = ['haiku', 'sol', 'qwen', 'gptoss', 'nemotron']
L = [r'\begin{table}[H]\centering\footnotesize', r'\caption{Microenterprise tax alone}\label{tab:microline}', r'\setlength{\tabcolsep}{3pt}\begin{tabular}{lrrrrrrr}\toprule',
     r'Year & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & \shortstack{GPT-6\\Sol} & Qwen 4 & \shortstack{gpt-oss-\\120b} & \shortstack{Nemotron\\3.5} & \shortstack{Matched historical\\less Claude\\Haiku 5.5}\\\midrule']
for p, lab in [(str(t), str(t)) for t in YEARS] + [('2018-2026', 'Mean, 2018--2026')]:
    a = g('haiku', M, p, 'micro')
    if p == '2018-2026': L.append(r'\midrule')
    L.append(f'{lab} & {n(a.err_against)} & ' + ' & '.join(n(g(k, M, p, 'micro').err_model) for k in MOD) + f' & {ci(a)}' + r'\\')
L += [r'\bottomrule\end{tabular}\par\smallskip', r'\begin{minipage}{.97\linewidth}\footnotesize Absolute error in microenterprise tax, million lei, calculated on the same accounts as combined tax and excluding the profit tax of firms that leave the regime. The last column gives paired 95\% intervals from 3{,}000 replicates. Means use unrounded errors.\end{minipage}\end{table}']
write('microline.tex', L)

# --- exits (tab:exitsallyears)
y = Y.pivot(index='year', columns='forecast', values='exits'); reg = Y.groupby('year').exits_register.first()
L = [r'\begin{table}[htbp]\centering\footnotesize', r'\caption{Exits from the microenterprise regime and absolute forecast errors}\label{tab:exitsallyears}', r'\setlength{\tabcolsep}{3pt}',
     r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule', r' & \multicolumn{4}{c}{Number of exits} & \multicolumn{3}{c}{Absolute error}\\\cmidrule(lr){2-5}\cmidrule(l){6-8}',
     r'Year & Register & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & \shortstack{GPT-6\\Sol} & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & \shortstack{GPT-6\\Sol}\\\midrule']
ae = {k: [] for k in (M, 'haiku', 'sol')}
for t in YEARS:
    r0 = round(reg[t]); v = {k: round(y.loc[t, k]) for k in ae}
    for k in ae: ae[k].append(abs(v[k] - r0))
    L.append(f'{t} & {i(r0)} & {i(v[M])} & {i(v["haiku"])} & {i(v["sol"])} & {i(ae[M][-1])} & {i(ae["haiku"][-1])} & {i(ae["sol"][-1])}' + r'\\')
L += [r'\midrule', f'Mean & & & & & {i(g("haiku", M, "2018-2026", "exits").err_against)} & {i(g("haiku", M, "2018-2026", "exits").err_model)} & {i(g("sol", M, "2018-2026", "exits").err_model)}' + r'\\',
      r'\bottomrule\end{tabular*}\par\smallskip', r'\begin{minipage}{\linewidth}\footnotesize The counts use survey weights and cover firms identified as microenterprises in the preceding year, including those for which the two tax liabilities cannot be calculated. The incomplete register of June 2021 limits the coverage of exits in 2021 and 2022. Annual absolute errors are calculated from the displayed counts and the means from unrounded counts.\end{minipage}\end{table}']
write('exits.tex', L)
closer = {k: sum(ae[M][j] < ae[k][j] for j in range(9)) for k in ('haiku', 'sol')}; print('years in which the matched historical forecast is closer on exits:', closer, 'exceptions', {k: [YEARS[j] for j in range(9) if ae[M][j] >= ae[k][j]] for k in closer})

# --- GPT-6 Sol: microenterprise tax, exits, Brier (tab:solextra)
sm = Y.pivot(index='year', columns='forecast', values='signed_micro').abs(); br = Y.pivot(index='year', columns='forecast', values='brier')
L = [r'\begin{table}[!htbp]\centering\footnotesize', r'\caption{Microenterprise tax alone and Brier scores for GPT-6 Sol, Claude Haiku 5.5 and the matched historical forecast}\label{tab:solextra}', r'\setlength{\tabcolsep}{3pt}',
     r'\begin{tabular*}{.9\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule', r' & \multicolumn{3}{c}{Error in microenterprise tax} & \multicolumn{3}{c}{Brier score}\\\cmidrule(lr){2-4}\cmidrule(l){5-7}',
     r'Year & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & \shortstack{GPT-6\\Sol} & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & \shortstack{GPT-6\\Sol}\\\midrule']
for t in YEARS: L.append(f'{t} & {n(sm.loc[t, M])} & {n(sm.loc[t, "haiku"])} & {n(sm.loc[t, "sol"])} & {br.loc[t, M]:.3f} & {br.loc[t, "haiku"]:.3f} & {br.loc[t, "sol"]:.3f}' + r'\\')
L += [r'\midrule', f'Mean & {n(sm[M].mean())} & {n(sm["haiku"].mean())} & {n(sm["sol"].mean())} & {br[M].mean():.3f} & {br["haiku"].mean():.3f} & {br["sol"].mean():.3f}' + r'\\', r'\bottomrule\end{tabular*}\par\smallskip',
      r'\begin{minipage}{.9\linewidth}\footnotesize The errors in microenterprise tax use the firms, weights and accounts of Table~\ref{tab:sol} and are absolute errors in million lei, as in Table~\ref{tab:microline}. Brier scores cover all sampled firms, including those without both tax bills. The Brier score is the weighted mean squared difference between the stated probability and the registered regime. Table~\ref{tab:exitsallyears} gives the number of exits.\end{minipage}\end{table}']
write('sol_extra.tex', L)
print('Brier: years in which the matched historical forecast is below', {k: [t for t in YEARS if br.loc[t, M] < br.loc[t, k]] for k in ('haiku', 'sol')}, 'sol below haiku', [t for t in YEARS if br.loc[t, 'sol'] < br.loc[t, 'haiku']])
print('signed errors 2024, 2025:', Y[Y.year.isin([2024, 2025]) & Y.forecast.isin([M, 'haiku'])][['year', 'forecast', 'signed_micro', 'signed_profit', 'signed_combined', 'brier']].round(4).to_string(index=False))

# --- offsetting across groups formed on the accounts of t-2 (tab:offsetmain, tab:soloffset in one table)
o = pd.read_csv(R / 'offsetting_law_versions_20261214.csv'); o = o[o.groups == 'tm2']; s = pd.read_csv(R / 'sol_groups_20261221_annual.csv'); s = s[s.groups == 'tm2']
def q(d, k, yrs): x = d[(d.forecast == k) & d.year.isin(yrs)]; assert len(x) == len(yrs); return x
for t in YEARS:   # the two files agree on the forecasts they share
    for k in (M, 'haiku'): assert abs(q(o, k, [t]).iloc[0].sum_abs_groups - q(s, k, [t]).iloc[0].sum_abs_groups) < .011
c3 = lambda x: f'{x:.3f}'; cols = [(o, M), (o, 'haiku'), (s, 'sol')]
L = [r'\begin{table}[htbp]\centering\footnotesize', r'\caption{Offsetting across five groups of firms and the sum of absolute group errors}\label{tab:offsetmain}\label{tab:soloffset}', r'\smallskip',
     r'\begin{tabular*}{.9\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule', r' & \multicolumn{3}{c}{Share offset, $C_t$} & \multicolumn{3}{c}{Sum of absolute group errors, $G_t$}\\\cmidrule(lr){2-4}\cmidrule(l){5-7}',
     r'Year & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & \shortstack{GPT-6\\Sol} & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & \shortstack{GPT-6\\Sol}\\\midrule']
for t in YEARS: L.append(f'{t} & ' + ' & '.join(c3(q(d, k, [t]).iloc[0].offset_index) for d, k in cols) + ' & ' + ' & '.join(n(q(d, k, [t]).iloc[0].sum_abs_groups) for d, k in cols) + r'\\')
L.append(r'\midrule'); tot = {}
for lab, yrs in (('2018--2026', YEARS), ('Excl. 2023', [t for t in YEARS if t != 2023])):
    xs = [q(d, k, yrs) for d, k in cols]; tot[lab] = [x.sum_abs_groups.sum() for x in xs]
    L.append(f'{lab} & ' + ' & '.join(c3(1 - x.net_abs.sum() / x.sum_abs_groups.sum()) for x in xs) + ' & ' + ' & '.join(n(x.sum_abs_groups.sum()) for x in xs) + r'\\')
L += [r'\bottomrule\end{tabular*}\par\smallskip', r'\begin{minipage}{.9\linewidth}\footnotesize $G_t$ is in million lei. The groups are formed on the accounts of $t-2$. The last two rows give totals and pool all nine years and the eight years excluding 2023, respectively. Differences are calculated before rounding the table entries.\end{minipage}\end{table}']
write('offset.tex', L); print('G totals', {k: [round(x, 1) for x in v] for k, v in tot.items()})

# --- exposure to a change of rules and the exposure rule (tab:exposure)
e = pd.read_csv(R / 'ai_use_indicator_annual_20261219.csv').set_index('year'); x = pd.read_csv(R / 'exposure_admitted_20261219.csv').set_index('year'); er = pd.read_csv(R / 'sol_exposure_rule_20261221.csv'); er = er[er.alternative == M].set_index('model')
adm = lambda t: '0' if x.loc[t, 'share_affected'] == 0 else f"{x.loc[t, 'share_affected'] - x.loc[t, 'points_excluded_under_both']:.1f}"; p = lambda v: '0' if v == 0 else f'{100 * v:.1f}'
L = [r'\begin{table}[htbp]\centering\footnotesize', r'\caption{Exposure to a change of rules and the exposure rule}\label{tab:exposure}', r'\setlength{\tabcolsep}{3.5pt}\begin{tabular}{lrrrlrrrrr}\toprule',
     r' & \multicolumn{3}{c}{Exposed firms (\%)} & & & \multicolumn{2}{c}{Claude Haiku 5.5} & \multicolumn{2}{c}{GPT-6 Sol}\\\cmidrule(lr){2-4}\cmidrule(lr){7-8}\cmidrule(l){9-10}',
     r'Year & Micro tax & \shortstack{Of which\\admitted} & \shortstack{With dividend\\tax} & Forecast used & \shortstack{Matched\\historical} & Model & Rule & Model & Rule\\\midrule']
for t in YEARS:
    ai = e.loc[t, 'micro_rule_uses'] == 'AI'; m = g('haiku', M, t).err_against; h = g('haiku', M, t).err_model; so = g('sol', M, t).err_model
    assert abs((h if ai else m) - er.loc['haiku', f'rule_{t}']) < .051 and abs((so if ai else m) - er.loc['sol', f'rule_{t}']) < .051
    L.append(f"{t} & {p(e.loc[t, 'Em_firms'])} & {adm(t)} & {p(e.loc[t, 'E_firms'])} & {'Language model' if ai else 'Historical'} & {n(m)} & {n(h)} & {n(h if ai else m)} & {n(so)} & {n(so if ai else m)}" + r'\\')
L += [r'\midrule', f"Mean & & & & & {n(er.loc['haiku', 'err_alt'] / 9)} & {n(er.loc['haiku', 'err_model'] / 9)} & {n(er.loc['haiku', 'err_rule'] / 9)} & {n(er.loc['sol', 'err_model'] / 9)} & {n(er.loc['sol', 'err_rule'] / 9)}" + r'\\', r'\bottomrule\end{tabular}\par\smallskip',
      r"\begin{minipage}{.95\linewidth}\footnotesize Absolute errors in combined tax, million lei. A firm is exposed, and counted as affected in Table~\ref{tab:when}, when its microenterprise tax, its rate or its eligibility differs between the rules of year $t$ and those of $t-1$. The tax calculator returns the three on the accounts shown in the prompt. Eligibility refers to the revenue ceiling and the employment condition, and a firm with no reported number of employees is counted as having none. The calculator returns a rate for every firm, so the first share also counts a firm that fails either test under both sets of rules when its rate or the test it fails changes. The second share leaves these firms out. The third share also counts a change in the tax on dividends. The rule uses the language model in the years marked and the matched historical forecast in the others.\end{minipage}\end{table}"]
write('exposure.tex', L)
print('exposure rule', er[['err_rule', 'err_model', 'err_alt', 'gain_vs_alt', 'lo_alt', 'hi_alt', 'gain_vs_model', 'lo_model', 'hi_model']].div(9).round(1).to_string())

# --- Claude Haiku 5.5's gain by year and the share of firms affected (tab:when)
L = [r'\begin{table}[htbp]\centering\footnotesize', r"\caption{Claude Haiku 5.5's gain by year and the share of firms affected by the change of rules}\label{tab:when}",
     r'\begin{tabular*}{.8\linewidth}{@{\extracolsep{\fill}}lrrrrl@{}}\toprule', r' & Firms & \multicolumn{2}{c}{Absolute error} & \multicolumn{2}{c}{Gain of Claude Haiku 5.5}\\\cmidrule(lr){3-4}\cmidrule(l){5-6}',
     r'Year & affected (\%) & \shortstack{Matched\\historical} & \shortstack{Claude\\Haiku 5.5} & Gain & 95\% interval\\\midrule']
for t in YEARS: a = g('haiku', M, t); L.append(f"{t} & {p(e.loc[t, 'Em_firms'])} & {n(a.err_against)} & {n(a.err_model)} & {n(a.gain)} & [{n(a.lo)}, {n(a.hi)}]" + r'\\')
L.append(r'\midrule')
for pp, lab in (('no change of rules', 'No change, 2019--2022'), ('change of rules', 'Change, 2018 and 2023--2026'), ('2018-2026', 'All years, 2018--2026')):
    a = g('haiku', M, pp); L.append(r'\multicolumn{2}{@{}l}{' + lab + f'}} & {n(a.err_against)} & {n(a.err_model)} & {n(a.gain)} & [{n(a.lo)}, {n(a.hi)}]' + r'\\')
L += [r'\bottomrule\end{tabular*}\par\smallskip', r"\begin{minipage}{.8\linewidth}\footnotesize Million lei. Claude Haiku 5.5 and the matched historical forecast use the accounts of $t-2$ for year $t$. The gain is the absolute error of the historical forecast in combined tax liability less that of Claude Haiku 5.5, so positive values favour Claude Haiku 5.5. Brackets give paired 95\% intervals from 3{,}000 replicates, which reflect the sampling of firms with the answers of the model held fixed. A firm is affected when its eligibility, its rate of microenterprise tax or the amount of that tax differs between the rules of year $t$ and those of $t-1$. Both sets of rules are applied to the accounts shown in the prompt. Eligibility refers to the revenue ceiling and the employment condition, and a firm with no reported number of employees is counted as having none. The share leaves out the option to pay profit tax of 2018 and the choice of regime opened in 2023. It also leaves out the limits on ownership and on consulting revenue of 2023, and the tighter ownership limit and the joint test on linked firms of 2024. It counts a firm that fails the ceiling or the employment condition under both sets of rules when its rate or the test it fails changes. Shares use the survey weights and refer to firms of any prior regime whose prompt reports revenue and activity, between 81\% and 92\% of the weighted panel (Appendix~\ref{app:exposure}). The last three rows give means per year.\end{minipage}\end{table}"]
write('when_helps.tex', L)
