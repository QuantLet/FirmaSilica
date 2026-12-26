"""Table: absolute error in combined tax after reassigning GPT-6 Sol's probabilities. Reads reassign_haiku_sol_20261219.csv and writes sol_reassign.tex."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / 'reassign_haiku_sol_20261219.csv')
h = d[d.model == 'haiku']; s = d[d.model == 'sol']
PAPER = {2018: 392.42, 2019: 68.13, 2020: 154.80, 2021: 25.03, 2022: 585.98, 2023: 110.69, 2024: 583.14, 2025: 252.04, 2026: 74.37}   # Claude Haiku 5.5 table of the paper
assert all(abs(r['mean'] - PAPER[r.year]) < 2.0 for _, r in h.iterrows()) and abs(h['mean'].sum() - 2246.61) < 4 and abs(h.original.sum() - 872.90) < .02
assert abs(s.original.sum() - 548.04) < .02
n = lambda x: f'{x:,.2f}'
L = [r'\begin{table}[H]\centering\footnotesize', r"\caption{Absolute error in combined tax after reassigning GPT-6 Sol's probabilities}\label{tab:solshuffle}", r'\begin{tabular}{@{}lrrrrr@{}}\toprule',
     r'& & & \multicolumn{3}{c}{Random reassignments}\\', r'\cmidrule(l){4-6}', r'Year & Firms & Original & Mean & Middle 95\% & As close or closer\\\midrule']
for _, r in s.iterrows(): L.append(f"{r.year} & {r.firms:,} & {n(r.original)} & {n(r['mean'])} & [{n(r.lo)}, {n(r.hi)}] & {r.closer:,} \\\\")
L += [r'\midrule', f"Mean & & {n(s.original.sum() / 9)} & {n(s['mean'].sum() / 9)} & & \\\\", r'\bottomrule\end{tabular}\par\smallskip', r'\begin{minipage}{.94\linewidth}\footnotesize',
      r'Errors are in million lei. The cells, the number of reassignments and the columns are those of Table~\ref{tab:directshuffle}.', r'\end{minipage}\end{table}', '']
(HERE / 'sol_reassign.tex').write_text('\n'.join(L)); print(s[['year', 'original', 'mean', 'lo', 'hi', 'closer']].to_string(index=False)); print(round(s['mean'].sum(), 2))
