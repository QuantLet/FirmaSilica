"""Paired difference in Table I.5. Run python3 contrast.py from an extracted package."""
from pathlib import Path
import tempfile, zipfile, sys, csv
import numpy as np
from selection import (batches, root_cov, checkclose, check, inputs, evaluate,
                       W, DRAWS, SEED, OPTIONS)
from rerun import DATA
HERE=Path(__file__).resolve().parent

def compute(path):
    e,S,earlier,ranks=inputs(path)
    signed,chosen,errors,_=evaluate(e,earlier,ranks)
    single,pair=chosen[0,0,0],chosen[0,2,0]
    check(single<5 and 5<=pair<15,'fixed choices')
    point=(errors[0,2]-errors[0,0]).mean()
    R=root_cov(S)
    var=np.stack([np.diag(W @ S[t*6:t*6+6,t*6:t*6+6] @ W.T)[:15] for t in range(5,9)])
    se=np.sqrt(var)
    check((se>0).all(),'positive standard deviations')
    m=np.empty(DRAWS)
    for slab,z in batches(R):
        m[slab]=np.max(np.abs(z[:,5:,:15])/se,axis=(1,2))
    kappa=np.quantile(m,.99)
    left=signed[5:,:15]-kappa*se
    right=signed[5:,:15]+kappa*se
    lower=np.empty(DRAWS)
    upper=np.empty(DRAWS)
    for slab,draws in batches(R):
        z=draws[:,5:,:15]
        a=np.abs(left+z)-np.abs(left)
        b=np.abs(right+z)-np.abs(right)
        low=np.minimum(a,b).mean(axis=1)
        high=np.maximum(a,b).mean(axis=1)
        # Each candidate stays fixed for four years. Separate extrema give
        # the same bounds as enumerating the 10 x 5 differences.
        lower[slab]=low[:,5:].min(axis=1)-high[:,:5].max(axis=1)
        upper[slab]=high[:,5:].max(axis=1)-low[:,:5].min(axis=1)
        if slab.start==0:
            checkclose(lower[slab],(low[:,5:,None]-high[:,None,:5]).min(axis=(1,2)),'lower envelope')
            checkclose(upper[slab],(high[:,5:,None]-low[:,None,:5]).max(axis=(1,2)),'upper envelope')
    q02=np.quantile(lower,.02)
    q98=np.quantile(upper,.98)
    check((lower<=upper).all() and q02<0<q98,'ordered bounds')
    return dict(single=OPTIONS[single],pair=OPTIONS[pair],through=2022,first=2023,last=2026,
                contrasts=50,draws=DRAWS,seed=SEED,kappa=kappa,q02=q02,q98=q98,
                pair_minus_single=point,ci_lo=point-q98,ci_hi=point-q02)

def run(out=None,strict=False):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'inputs.zip'
        with zipfile.ZipFile(path,'w') as z:
            for n in DATA:z.write(HERE.parent/n,'quantlets/'+n)
        row=compute(path)
    if out:
        with Path(out).open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row,lineterminator='\n')
            writer.writeheader()
            writer.writerow(row)
    else:
        with (HERE/'contrast.csv').open(encoding='utf-8') as f:
            archived,=csv.DictReader(f)
        for k,v in row.items():
            if k in ('single','pair'): check(v==archived[k],k)
            elif strict or k not in ('kappa','q02','q98','ci_lo','ci_hi'):
                checkclose(v,float(archived[k]),k)
            else: print(k, 'difference from archive', v-float(archived[k]))
    print('Pair less single MAE and 95% confidence interval, million lei:',*(float(row[k]) for k in ('pair_minus_single','ci_lo','ci_hi')))
    return row

if __name__=='__main__':
    run(strict='--strict' in sys.argv)
