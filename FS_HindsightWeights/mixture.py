"""Reproduce the appendix on combinations. Run with Python 3, NumPy and SciPy.
Inputs are annual signed errors rounded to 0.01 million lei. No refitting.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import csv
here=Path(__file__).resolve().parent
def read(n):
    with (here/n).open() as f:
        return {int(r['year']):r for r in csv.DictReader(f) if r['year'].isdigit() and 2018<=int(r['year'])<=2026}
law=read('law_variants_20261214.csv')
stat=read('info_t2_20261214.csv')
years=list(range(2018,2027))
assert set(years)==set(law)==set(stat)
hist=['tm2_stored','tm2_pooled','tm2m_stored','tm2m_pooled']
stats=['regression_t2','boosting_t2']
def val(t,k):
    src=stat[t] if k in stats else law[t]
    z=float(src['signed_'+k])
    assert abs(z)==float(src['err_'+k])
    return z
def optimum(A):
    n,m=A.shape
    # Primal, minimize summed absolute errors with common nonnegative weights
    p=linprog([0]*m+[1]*n,A_ub=np.block([[A,-np.eye(n)],[-A,-np.eye(n)]]),b_ub=np.zeros(2*n),A_eq=[[1]*m+[0]*n],b_eq=[1])
    assert p.success
    w=p.x[:m]
    assert min(w)>=-1e-8 and abs(w.sum()-1)<1e-8
    fixed=abs(A@w).sum()
    # Independent lower certificate, max_{|u|<=1} min_j (A' u)_j
    d=linprog([0]*n+[-1],A_ub=np.column_stack((-A.T,np.ones(m))),b_ub=np.zeros(m),bounds=[(-1,1)]*n+[(None,None)])
    assert d.success and abs(fixed-min(A.T@d.x[:n]))<1e-6
    # Minimize over the annual signed interval, check against separate LPs.
    annual=np.maximum(0,np.maximum(A.min(1),-A.max(1)))
    for a,z in zip(A,annual):
        t=linprog([0]*m+[1],A_ub=[list(a)+[-1],list(-a)+[-1]],b_ub=[0,0],A_eq=[[1]*m+[0]],b_eq=[1])
        assert t.success and abs(t.fun-z)<1e-6
    assert sum(annual)<=fixed+1e-7 and fixed<=abs(A).sum(0).min()+1e-7
    return fixed,annual.sum(),w
periods={'2018-2026':years,'2023-2026':years[5:],'2024-2026':years[6:]}
for t in years: periods['omit '+str(t)]=[a for a in years if a!=t]
with (here/'mixture.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['period','haiku','fixed4','annual4','fixed6','annual6']+['w4_'+k for k in hist]+['w6_'+k for k in hist+stats])
    for name,Y in periods.items():
        A=np.array([[val(t,k) for k in hist+stats] for t in Y])
        assert all(val(t,'haiku')==float(stat[t]['signed_haiku']) for t in Y)
        h=sum(abs(val(t,'haiku')) for t in Y)
        p,q,w=optimum(A[:,:4]);r,s,v=optimum(A)
        writer.writerow([name]+[round(x,9) for x in [h,p,q,r,s,*w,*v]])
        print(name,*[round(x,2) for x in [h,p,q,r,s]])
