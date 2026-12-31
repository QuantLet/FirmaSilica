"""Level check: microenterprise tax implied by the panel against published cash collections on line 02.01.06 (docs/OFFICIAL_FIGURES_CHECK_20261123.md). Aggregates only."""
import importlib.util, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('score', HERE / 'score.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
COLLECTED = {2018: 2324.218, 2019: 2711.709, 2020: 2442.211, 2021: 3275.525, 2022: 3746.510, 2023: 3136.426, 2024: 3478.851, 2025: 2673.778}   # mn lei, column "Realizari"
PROGRAMME = {2018: 2077.790, 2019: 2644.929, 2020: 3009.643, 2021: 2668.958, 2022: 3601.081, 2023: 2825.806, 2024: 5429.179, 2025: 2291.623, 2026: 1423.516}
rows = []
for t in S.ALL:
    v = np.load(S.O / f'valuation/{t}.npz'); a = v['available'].astype(bool); w = v['weight']; m = np.where(a, v['micro'], 0.)
    h = S.haiku(t).reindex(v['anon']).to_numpy(); tot = lambda q: float((w * q * m).sum() / 1e6)
    rows.append(dict(year=t, valued=int(a.sum()), weighted_share_valued=round(float(w[a].sum() / w.sum()), 4), panel_register=round(tot(v['y']), 1), panel_owner=round(tot(h), 1),
                     collected=COLLECTED.get(t), programme=PROGRAMME.get(t)))
d = pd.DataFrame(rows); d['register_to_collected'] = (d.panel_register / d.collected).round(3)
for k in ('panel_register', 'panel_owner', 'collected', 'programme'): d['chg_' + k] = d[k].diff().round(1)
print(d.to_string(index=False))
y = d[d.collected.notna()]; print('correlation of annual changes, panel register vs collected:', round(y.chg_panel_register.corr(y.chg_collected), 3), 'n', int(y.chg_collected.notna().sum()))
print('correlation of levels:', round(y.panel_register.corr(y.collected), 3))
d.to_csv(HERE / 'level_check_collections.csv', index=False)
