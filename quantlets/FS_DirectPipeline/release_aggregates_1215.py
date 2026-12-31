"""Aggregates behind the descriptive table and the table of sampling frames of the paper (15 Dec 2026). Aggregates only.
descriptive_table.csv: one column per reform year t (2018, 2023, 2024, 2025): firms filing for t-1, share also filing for t, median revenue,
  share with zero average employment, share of microenterprises in t-1 and among filers in t, firms with revenue of t-1 within 0.25-4 and
  0.8-1.2 times the ceiling of t, and the tax expense of year t (gross less net result, not below zero) of the firms in the wider band.
sampling_frames.csv: per panel year, firms filing for t-1, firms in the sampling frame (sum of stratum sizes), sampled firms with both
  liabilities and their weighted coverage.
Needs the firm-level panel and the sampling design, which are not distributed."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from firmsim.clones.common import DATA, load_X, load_Y
from firmsim.legal import CEILING
OUT = DATA / 'results/budget_sim/direct_owner_panel_20261211'
sys.path.insert(0, str(Path.home() / 'c6mac/ft/owners12800/direct-allyears-1212'))
import score as S

rows = []
for t in (2018, 2023, 2024, 2025):
    X, Y = load_X(t), load_Y(t); d = X.merge(Y[['cui', 'R1', 'R4']], on='cui', how='left'); x = d.rev_eur_tm1 / CEILING[t]
    wide = (x >= 0.25) & (x <= 4)
    P = pd.read_parquet(DATA / 'panel/firm_panel.parquet', filters=[('year', '=', t)], columns=['cui', 'gross_profit', 'gross_loss', 'net_profit', 'net_loss']).drop_duplicates('cui')
    P = P[P.cui.isin(d.cui[wide])].fillna(0); tax = ((P.gross_profit - P.gross_loss) - (P.net_profit - P.net_loss)).clip(lower=0)
    rows.append(dict(year=t, ceiling_eur=CEILING[t], firms_filing_tm1=len(d), also_filing_t_pct=round(100 * d.R1.mean(), 1), median_revenue_tm1_eur=round(float(d.rev_eur_tm1.median())),
                     zero_employment_tm1_pct=round(100 * (d.emp_tm1.fillna(0) == 0).mean(), 1), micro_tm1_pct=round(100 * d.micro_tax_tm1.mean(), 1),
                     micro_among_filers_t_pct=round(100 * d.R4[d.R1 == 1].mean(), 1), firms_025_to_4_ceiling=int(wide.sum()), firms_08_to_12_ceiling=int(((x >= 0.8) & (x <= 1.2)).sum()),
                     tax_expense_t_wider_band_bn_lei=round(tax.sum() / 1e9, 2)))
pd.DataFrame(rows).to_csv(OUT / 'descriptive_table_20261215.csv', index=False); print(pd.DataFrame(rows).T.to_string())
rows = []
for t in S.ALL:
    ids, groups, drawn, pop = S.design[str(t)].T; v = np.load(S.O / f'valuation/{t}.npz'); a = v['available'].astype(bool); w = v['weight']
    rows.append(dict(year=t, firms_filing_tm1=len(load_X(t)), firms_in_frame=int(sum(pop[np.flatnonzero(groups == h)[0]] for h in np.unique(groups))), sampled=len(ids),
                     sampled_with_both_liabilities=int(a.sum()), weighted_coverage_pct=round(100 * w[a].sum() / w.sum(), 1)))
pd.DataFrame(rows).to_csv(OUT / 'sampling_frames_20261215.csv', index=False); print(pd.DataFrame(rows).to_string(index=False))
