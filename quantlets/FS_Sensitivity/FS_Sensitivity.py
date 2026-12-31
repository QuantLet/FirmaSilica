"""Reproduce the retrospective checks in B, H, I and J from published aggregates.

Run from an extracted package. All errors are in million lei. No model or
network calls. The confidence intervals are read from the paired inference output.
"""
from pathlib import Path
from statistics import mean
from math import isclose
import csv

HERE = Path(__file__).resolve().parent
Q = HERE.parent
YEARS = range(2018, 2027)
LATER = range(2023, 2027)
REFORMS = (2018, *LATER)
MODELS = ('haiku', 'sol', 'qwen', 'gptoss', 'nemotron')
HIST = 'tm2m_pooled'


def rows(path):
    with (Q / path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write(name, columns, data):
    with (HERE / (name + '.csv')).open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(columns.split())
        for line in data:
            w.writerow([f'{v:.9f}' if isinstance(v, float) else v for v in line])


def check(a, b, label, tol=1e-7):
    if not isclose(a, b, abs_tol=tol, rel_tol=0):
        raise ValueError(f'{label}: {a} versus {b}')


E = {(int(r['year']), r['forecast']): float(r['signed'])
     for r in rows('FS_Inference/annual_errors_intervals.csv')}
G = {r['period']: r for r in rows('FS_Inference/two_step_all.csv')
     if (r['quantity'], r['model'], r['against']) == ('combined', 'pair', HIST)}


def mix(t, a, b, weight=0.5):
    # The same firms, weights and two tax bills enter every forecast.
    return weight * E[t, a] + (1 - weight) * E[t, b]


def mae(model, years):
    return mean(abs(E[t, model]) for t in years)


def prior_weight(t):
    if t == 2018:
        return 0.5
    # Same 0.01 grid and lowest minimising weight as in combine_1219.py.
    return min((j / 100 for j in range(101)),
               key=lambda w: sum(abs(mix(y, 'haiku', 'sol', w)) for y in range(2018, t)))


def select(end):
    history = range(2018, end + 1)
    return sorted(MODELS, key=lambda m: (mae(m, history), m))[:2]


def selection():
    for t in YEARS:
        check(mix(t, 'haiku', 'sol'), E[t, 'pair'], ('equal weights', t))
        check(mix(t, 'haiku', 'sol', prior_weight(t)), E[t, 'pair_prior'], ('earlier weights', t))
    fixed = select(2022)
    annual, ranking = [], []
    for t in LATER:
        ranking.extend((t, t - 1, m, mae(m, range(2018, t))) for m in MODELS)
        rolling = select(t - 1)
        annual.append((t, *fixed, *rolling, prior_weight(t), abs(E[t, HIST]),
                       abs(mix(t, *fixed)), abs(mix(t, *rolling)), abs(E[t, 'pair_prior']),
                       abs(E[t, 'pair']), abs(E[t, 'sol'])))
    write('ranking', 'evaluation_year last_year model earlier_mae', ranking)
    cols = 'historical fixed_pair updated_pair prior_weight equal_weight sol'
    write('selection', 'year fixed_1 fixed_2 updated_1 updated_2 haiku_weight ' + cols, annual)
    write('selection_means', 'period ' + cols, [('2023-2026', *[mean(c) for c in list(zip(*annual))[6:]])])


def omissions():
    summary = []
    for omit in [None, *YEARS]:
        years = [y for y in YEARS if y != omit]
        r = G['2018-2026' if omit is None else f'without {omit}']
        historical, pair = mae(HIST, years), mae('pair', years)
        gain = historical - pair
        check(gain, float(r['estimate']), ('omission', omit))
        summary.append((omit or 'None', historical, pair, gain,
                        float(r['two_step_lo']), float(r['two_step_hi'])))
    write('omissions', 'omitted historical pair gain lower upper', summary)


def permutations():
    # Match the precise runs tabulated for each model, which used different seeds.
    h = {int(r['year']): float(r['mean_abs']) for r in rows('FS_Reassignment/reassign_haiku_direct.csv')
         if r['kind'] == 'direct'}
    s = {int(r['year']): float(r['mean']) for r in rows('FS_Reassignment/reassign_haiku_sol.csv')
         if r['model'] == 'sol'}
    out = []
    for model, perm in [('haiku', h), ('sol', s)]:
        for omitted in [None, *YEARS]:
            period = 'All' if omitted is None else f'Without {omitted}'
            years = [y for y in YEARS if y != omitted]
            out.append((model, period, mae(model, years), mean(perm[t] for t in years)))
    write('reassignment', 'model period original reassigned', out)


def reforms():
    exposure = {int(r['year']): 100 * float(r['Em_firms'])
                for r in rows('FS_ExposureRule/exposure_six_decimals.csv')}
    coverage = {int(r['year']): float(r['weighted_coverage_pct'])
                for r in rows('FS_Descriptives/sampling_frames.csv')}
    components = {int(r['year']): (float(r['number']), float(r['allocation']))
                  for r in rows('FS_Decomposition/decomposition_annual.csv')
                  if r['forecast'] == 'pair' and r['group'] == 'all' and
                  r['sample'] == 'valued firms of the panel'}
    series = []
    for t in REFORMS:
        n, a = components[t]
        check(n + a, E[t, 'pair'], ('decomposition', t))
        gain = abs(E[t, HIST]) - abs(n + a)
        check(gain, float(G[str(t)]['estimate']), ('annual gain', t))
        series.append((t, exposure[t], coverage[t], n, a, abs(E[t, HIST]), abs(n+a), gain))
    write('reforms', 'year exposure_pct coverage_pct number allocation historical pair gain', series)
    total = sum(r[-1] for r in series)
    check(total / len(series), float(G['change of rules']['estimate']), 'reforms')
    write('contribution', 'year annual_gain cumulative_gain share_pct',
          [(r[0], r[-1], total, 100 * r[-1] / total) for r in series])



def sections():
    """Write LaTeX rows for direct comparison with the published appendix."""
    def readfile(f):
        return rows(HERE.name + '/' + f + '.csv')

    def number(x, digits=1):
        return f'{float(x):.{digits}f}'.replace('-', '$-$')

    def emit(name, lines):
        text = ''.join(' & '.join(row) + r'\\' + '\n' for row in lines)
        (HERE / (name + '.tex')).write_text(text, encoding='utf-8')

    def interval(r):
        return '[' + number(r['lower']) + ', ' + number(r['upper']) + ']'

    def panel(r, fields):
        return [number(r[k]) for k in fields.split()]

    emit('omissions', [[r['omitted'], *panel(r, 'historical pair gain'), interval(r)]
                       for r in readfile('omissions')])
    dates = readfile('dates')
    emit('calendar', [[r[k] for k in ('year', 'publication_of_prompt_rules', 'prompt_date',
                                       'snapshot_month', 'resource_creation')] for r in dates])
    # Earliest public register resource compared with the reported cut-off.
    # An equal month does not establish which event came first.
    def status(row, cutoff):
        if not cutoff:
            return '?'
        y = int(row['year'])
        def period(s):
            day, month, year = s.split()
            return (int(year), 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split().index(month) + 1,
                    int(day))
        first = period(row['resource_creation'].split(' and ')[0] + ' ' + str(y))
        law = period(row['publication_of_prompt_rules'].replace(' and ', ', ').split(', ')[0] +
                     ((' ' + str(y-1)) if y in (2023, 2024) else ''))
        parts = cutoff.split()
        lo = period(('1 ' if len(parts) == 2 else '') + cutoff)
        hi = period(('31 ' if len(parts) == 2 else '') + cutoff)
        if hi < law:
            return 'Neither'
        if hi < first:
            return 'Rules'
        if lo <= first:
            return 'Rules$^{*}$'
        return 'Both'
    emit('cutoffs', [[r['model'], r['cutoff'] or '--', *[status(d, r['cutoff']) for d in dates]]
                     for r in readfile('models')])
    change = {r['year']: r['main_change'] for r in dates}
    emit('reforms', [[r['year'], change[r['year']],
                      *panel(r, 'exposure_pct coverage_pct number allocation gain')]
                     for r in readfile('reforms')])
    names = {'haiku': 'Haiku', 'sol': 'Sol', 'qwen': 'Qwen', 'nemotron': 'Nemotron',
             'gptoss': 'gpt-oss'}
    lines = []
    for r in readfile('selection'):
        partner = names[r['updated_2']]
        if r['updated_1'] != 'sol' or (r['fixed_1'], r['fixed_2']) != ('sol', 'nemotron'):
            raise ValueError('Check pair labels in Table I.4')
        lines.append([r['year'], partner, number(r['haiku_weight'], 2),
                      *panel(r, 'historical fixed_pair updated_pair prior_weight equal_weight sol')])
    lines.append(['Mean', '', '', *panel(readfile('selection_means')[0],
                                        'historical fixed_pair updated_pair prior_weight equal_weight sol')])
    emit('selection', lines)
    for model in ['haiku', 'sol']:
        annual = [r for r in readfile('reassignment') if r['model']==model and r['period']!='All']
        if len(annual) != 9:
            raise ValueError('Missing omission')
        def span(field):
            x = [float(r[field]) for r in annual]
            return f'{min(x):.1f}--{max(x):.1f}'
        emit(model, [['One year omitted', '', span('original'), span('reassigned'), '', '']])

if __name__ == '__main__':
    selection()
    omissions()
    permutations()
    reforms()
    sections()
