"""Rebuild selected tables from stored aggregates. No panel, network or model calls."""
from pathlib import Path
import csv
import os
import re
import subprocess
import sys
import tempfile
from decimal import Decimal
from statistics import mean

ROOT = Path(__file__).resolve().parent
Q = ROOT / 'quantlets'
T = Q / 'FS_Results'
YEAR = Q / 'FS_ErrorsByYear'
def require(ok, label):
    if not ok:
        raise ValueError(label)
def read(file):
    return file.read_text(encoding="utf-8")
def run(path):
    result = subprocess.run([sys.executable,path.name], cwd=path.parent, capture_output=True, text=True,
                            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))
    require(result.returncode == 0, f"{path.name}: {result.stderr[-700:]}")
def numbers(s):
    # Compare every numeric item in the tabular body, preserving signs and decimals.
    return re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?',s.split('\\toprule')[-1].split('\\bottomrule')[0].replace('{,}',',').replace('$-$','-').replace('$+$','+'))
def target(n):
    return read(T/('Table_'+n+'.tex'))
def annual(table):
    lines=[line.strip().split(' & ') for line in table.splitlines()
           if re.match(r'^(201[89]|202[0-6]|Mean, 2018--2026) & ',line.strip())]
    require(len(lines)==10,"Appendix years")
    return lines
def at_cell(lines,col):
    return [Decimal(l[col].replace(',','').replace('\\','').strip()) for l in lines]
def year_check():
    run(YEAR/'FS_ErrorsByYear.py')
    with (YEAR/'table_7.csv').open() as f:
        rows=list(csv.reader(f))[1:]
    table=[[u.strip().replace('\\textbf{','').replace('}','').rstrip('\\').replace(',','') if i else u.strip()
            for i,u in enumerate(l.split(' & '))] for l in target('7').splitlines() if '\\textbf' in l]
    require(len(rows)==10 and all(len(r)==11 for r in rows) and table==rows,'Table 7')
    print("Table 7 matches all 100 displayed annual errors and means.")
    checks=[('accounts_t2.csv','err_regression_t2','C.1',1),('accounts_t2.csv','err_boosting_t2','C.1',2),
            ('mechanical_accounts_t2.csv','err_mech_t2_m_k','H.2',4)]
    for file,key,number,col in checks:
        with (YEAR/file).open() as f:
            data={r['year']:Decimal(r[key]) for r in csv.DictReader(f) if r['year'].isdigit()}
        exact=[data[str(y)] for y in range(2018,2027)]
        expected=at_cell(annual(target(number)),col)
        for val,display in zip(exact+[mean(exact)],expected):
            require(abs(val-display)<=Decimal('0.051'),number+' '+key)
    print("Tables C.1 and H.2 match all 30 benchmark errors and means at one decimal place.")
def sensitivity():
    path = Q/'FS_Sensitivity'
    run(path/'FS_Sensitivity.py')
    for part, table in [('omissions','B.2'), ('calendar','H.1'), ('cutoffs','H.1'),
                        ('haiku','H.14'), ('sol','H.15'), ('selection','I.4'), ('reforms','J.1')]:
        text = read(path/(part+'.tex')).strip()
        require(bool(text) and text in target(table), f'Table {table} {part}')
    with (path/'contribution.csv').open() as f:
        shares = list(csv.DictReader(f))
        require([int(r['year']) for r in shares]==[2018,2023,2024,2025,2026], 'Reform years')
        require(abs(sum(float(r['share_pct']) for r in shares)-100)<1e-6,'Reform shares')
    with (Q/'FS_Inference/two_step_all.csv').open() as f:
        gains = [r for r in csv.DictReader(f) if r['quantity']=='combined' and
                 r['against']=='tm2m_pooled' and r['model']=='gptoss' and r['period'] in ('2025','2026')]
    require(len(gains)==2, 'gpt-oss-120b gains')
    for r in gains:
        band = '[{:.1f}, {:.1f}]'.format(float(r['two_step_lo']),float(r['two_step_hi']))
        require(band + ' in ' + r['period'] in target('H.9').replace('$-$','-'), 'Table H.9 limit')
    print("B.2, H.1, H.9, H.14, H.15, I.4 and J.1 match the added rows or confidence intervals.")
    print("All five annual contributions reconcile with the total gain.")

def other_checks():
    files={
     'FS_Inference': {'when_models':'8','fifteen':'9','quantity':'12','inference_compare':'G.1','inference_contrast':'G.2','inference_coverage':'G.3'},
     'FS_Decomposition': {'decomposition':'10','decomposition_years':'H.13'},
     'FS_Reforms': {'impact':'14','impact_tax':'H.5','when_models_annual':'J.2'}}
    for folder,pairs in files.items():
        path=Q/folder
        run(path/(folder+'.py'))
        if folder=='FS_Reforms':run(path/'annual_gains.py')
        for file,num in pairs.items():
            rebuilt=numbers(read(path/(file+'.tex')))
            require(rebuilt and rebuilt==numbers(target(num)),num+' '+file)
        print(folder, 'matches tables', ', '.join(pairs.values()))
if __name__=='__main__':
    year_check()
    sensitivity()
    run(Q/"FS_Selection/FS_Selection.py")
    print("I.5 matches the earlier rankings and simulation summaries for eight selection variants and the direct fixed comparison.")
    run(Q/"FS_Reassignment/check_six.py")
    print("H.16 matches the six annual series.")
    if '--annual-only' not in sys.argv:
        other_checks()
        if '--figures' in sys.argv:
            with tempfile.TemporaryDirectory() as cache:
                os.environ['MPLCONFIGDIR']=cache
                run(Q/'FS_Figures/FS_Figures.py')
            print("Rebuilt Figures 2, F.1 and J.1.")
