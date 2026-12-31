"""Repeat all simulation draws from the extracted R3.6 aggregate inputs."""
from pathlib import Path
import tempfile, zipfile, csv, sys
import numpy as np
from selection import main, DRAWS, SEED
from FS_Selection import build
HERE=Path(__file__).resolve().parent
DATA=('FS_Inference/covariance_exact.npz','FS_Inference/annual_errors_intervals.csv',
      'FS_Inference/audit_variance.csv','FS_Sensitivity/selection.csv','FS_Sensitivity/ranking.csv')

def read(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def repeat():
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        with zipfile.ZipFile(tmp/'input.zip','w') as z:
            for n in DATA:
                z.write(HERE.parent/n,'quantlets/'+n)
        main(tmp/'input.zip',tmp/'simulation')
        # Compare solutions without overwriting the archived figures.
        reference=read(HERE/'summary.csv')
        fresh=read(tmp/'simulation/summary.csv')
        if len(reference)!=8 or len(fresh)!=8:
            raise ValueError('missing rows')
        for k in ('mae','gain','historical','pct_gain','wins','eligible_paths'):
            if any(abs(float(x[k])-float(y[k]))>1.e-7 for x,y in zip(reference,fresh)):
                raise ValueError(k)
        if any((x['rule'],x['schedule'],x['estimates'])!=(y['rule'],y['schedule'],y['estimates']) for x,y in zip(reference,fresh)):
            raise ValueError('choices')
        for label,fields in [('CI', [k for k in reference[0] if k.startswith(('ci_','joint_'))]),
                             ('reselection percentiles',[k for k in reference[0] if k.startswith('reselect_')]),
                             ('frequency',['same_path'])]:
            delta=max(abs(float(x[k])-float(y[k])) for x,y in zip(reference,fresh) for k in fields)
            print(label,'maximum absolute difference from archived simulation',delta)
        if '--strict' in sys.argv:
            for name in ['summary','ranking','annual','critical_values','stability']:
                x=read(HERE/(name+'.csv'))
                y=read(tmp/'simulation'/(name+'.csv'))
                if len(x)!=len(y):raise ValueError(name)
                for row,test in zip(x,y):
                    for key,v in row.items():
                        if v!=test[key] and not np.isclose(float(v),float(test[key]),rtol=0,atol=1.e-7):
                            raise ValueError((name,key))
            print("Strict comparison passed.")
    print('Draws',DRAWS,'seed',SEED,'NumPy',np.__version__)

if __name__=='__main__':
    build()
    repeat()
