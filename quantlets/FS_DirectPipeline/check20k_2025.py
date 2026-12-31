"""The two annual comparisons of 2025 with a lower limit near zero (boosting on t-2 less Haiku; law on t-2 with rates of all earlier years less Haiku),
recomputed with 20,000 replicates under five seeds. The first seed, 121212, is the seed of every other confidence interval. Aggregates only.
usage: python check20k_2025.py  (writes interval_check_20000_2025.csv beside it)"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
F=Path.home()/'c6mac/ft'; O=F/'owners12800'; path=O/'info-t2-1214/info_t2.py'   # on the data host
_to_csv=pd.DataFrame.to_csv; pd.DataFrame.to_csv=lambda self,*a,**k: None   # info_t2.py is run in memory and writes nothing
src=path.read_text(); a="cols=np.column_stack([(FC[k]-y)*g*w for k in FC]);"; assert src.count(a)==1
sys.path.insert(0,str(path.parent)); sys.path.insert(0,str(O/'direct-allyears-1212')); C={}
g={'__name__':'__main__','__file__':str(path),'__C':C}
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src.replace(a,a+" __C[t]=(cols.copy(),list(FC));"),str(path),'exec'),g)
S=g['S']; t=2025; cols,names=C[t]; print(names)
v=np.load(O/f'valuation/{t}.npz'); ids,groups,drawn,pop=S.design[str(t)].T; z=np.load(O/f'review2-1214/lawvar_{t}.npz'); o=pd.Series(np.arange(len(z['id'])),index=z['id']).loc[ids].to_numpy()
gg=np.where(v['available'].astype(bool),v['combined'],0.); law2=(z['tm2_pooled'][o]-v['y'])*gg*v['weight']
jh=names.index('haiku'); jb=[i for i,n in enumerate(names) if 'boost' in n and '2' in n][0]; M=np.column_stack([cols[:,jb],law2,cols[:,jh]]); point=M.sum(0)
print('gains (mn lei): boosting t-2 less Haiku',round((abs(point[0])-abs(point[2]))/1e6,2),'| law t-2 all years less Haiku',round((abs(point[1])-abs(point[2]))/1e6,2))
B=20000; rows=[]
for seed in (121212,7,2026,31415,99):
    A=np.random.default_rng(seed).standard_normal((B,len(ids))); sim=np.tile(point,(B,1))
    for hh in np.unique(groups):
        ix=np.flatnonzero(groups==hh); n=len(ix); N=pop[ix[0]]
        if n==N or n<2: continue
        sim+=A[:,ix]@((M[ix]-M[ix].mean(0))*np.sqrt((1-n/N)*n/(n-1)))
    s=np.abs(sim); out=[]
    for j,nm in ((0,'boosting_t2'),(1,'law_t2_all_earlier_years')):
        gd=(s[:,j]-s[:,2])/1e6; rows.append(dict(year=2025,comparison=nm+' less haiku',gain=round((abs(point[j])-abs(point[2]))/1e6,2),replicates=B,seed=seed,lo=round(float(np.quantile(gd,.025)),2),hi=round(float(np.quantile(gd,.975)),2),share_at_or_below_zero=round(float((gd<=0).mean()),4))); out.append('[%.2f, %.2f] share<=0 %.4f'%(np.quantile(gd,.025),np.quantile(gd,.975),(gd<=0).mean()))
    print('seed',seed,'| boosting t-2:',out[0],'| law t-2 all years:',out[1])
_to_csv(pd.DataFrame(rows),Path(__file__).resolve().parent/'interval_check_20000_2025.csv',index=False)
