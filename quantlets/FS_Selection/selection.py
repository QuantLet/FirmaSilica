"""Selection in the R3.6 panel, 2018--2022 training and 2023--2026 evaluation.
No private inputs. Usage: python selection.py /path/to/Quantlet_Anonymous.zip OUT
Requires Python 3.10+ and NumPy. See README.md for estimands and confidence levels.
"""
import csv
import hashlib
import io
import itertools
from pathlib import Path
import sys
import zipfile
import numpy as np

MODEL = ('gptoss','haiku','nemotron','qwen','sol')
BASE = 'tm2m_pooled'
YEARS = tuple(range(2018,2027))
TEST = YEARS[5:]
PAIRS = list(itertools.combinations(range(5), 2))
OPTIONS = MODEL+tuple(MODEL[a]+'+'+MODEL[b] for a,b in PAIRS)
SET = [slice(0,5),slice(5,15),slice(0,15)]
FAM = [0,1,1,2]
RULE = ('single','top_two','best_pair','best_of_15')
WHEN = ('fixed','updated')
DRAWS, SEED, BATCH = 1_000_000, 20261231, 10_000
A = np.eye(6)[list(range(5))]
W = np.vstack((A,[(A[a]+A[b])/2 for a,b in PAIRS],np.eye(6)[5]))
PAIR_INDEX = np.full((5,5),-1,dtype=int)
for j,(a,b) in enumerate(PAIRS,5):
    PAIR_INDEX[a,b]=PAIR_INDEX[b,a]=j

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def checkclose(a,b,label,tol=1.e-7):
    check(np.allclose(a,b,rtol=0,atol=tol),label)

def inputs(path):
    with zipfile.ZipFile(path) as archive:
        check(archive.testzip() is None, "corrupt zip")
        def data(f):
            return archive.read("quantlets/"+f)
        def rows(f):
            return list(csv.DictReader(io.StringIO(data(f).decode('utf-8-sig'))))
        with np.load(io.BytesIO(data('FS_Inference/covariance_exact.npz')),allow_pickle=False) as z:
            ix={(int(t),m):i for i,(q,t,m) in enumerate(zip(z['quantity'],z['year'],z['forecast'])) if q=='combined'}
            keys = [(y,m) for y in YEARS for m in MODEL+(BASE,)]
            ind = [ix[k] for k in keys]
            e=z['point'][ind].reshape(9,6)
            S=z['sigma'][np.ix_(ind,ind)]
            signed={(int(r['year']),r['forecast']):float(r['signed']) for r in rows('FS_Inference/annual_errors_intervals.csv')}
            checkclose(e.ravel(), [signed[k] for k in keys],"54 published totals")
            checkclose((e[:,1]+e[:,4])/2,[signed[y,'pair'] for y in YEARS],"equal average")
            # Verify the full cross-covariance of the derived Haiku-Sol series.
            pcov=z['sigma'][np.ix_([ix[y,'pair'] for y in YEARS],ind)]
            checkclose((S[1::6]+S[4::6])/2,pcov,"pair covariance",1.e-6)
            for r in rows('FS_Inference/audit_variance.csv'):
                k=keys.index((int(r['year']),r['forecast']))
                checkclose(np.sqrt(S[k,k]),float(r['se_formula']),"formula SE",1.e-6)
        checkclose(S,S.T,"symmetry")
        check(np.all(np.isfinite(S)) and np.all(np.isfinite(e)), "nonfinite")
        return e,S,rows('FS_Sensitivity/selection.csv'),rows('FS_Sensitivity/ranking.csv')

def choose(errors):
    """errors: B x 9 x 16 signed. Output B x 2 schedules x 4 rules x 4 test years."""
    score=np.cumsum(np.abs(errors[:,:8,:15]),axis=1)[:,4:8,:]
    first=np.argsort(score[:,:,:5],axis=2,kind='stable')[:,:,:2]
    two=PAIR_INDEX[first[:,:,0],first[:,:,1]]
    best=score.argmin(axis=2)
    pair=5+score[:,:,5:].argmin(axis=2)
    updating=np.stack((first[:,:,0],two,pair,best),axis=1)
    return np.stack((np.repeat(updating[:,:,:1],4,axis=2),updating),axis=1)

def losses(errors,idx):
    values=np.take_along_axis(errors[:,None,None,5:,:],idx[...,None],axis=-1)[...,0]
    return np.abs(values)

def evaluate(e,check4,ranking):
    all_e=e @ W.T
    chosen=choose(all_e[None])
    err=losses(all_e[None],chosen)[0]
    ids=chosen[0]
    base=np.abs(all_e[5:,15])
    checkclose(base,[float(r['historical']) for r in check4],'I.4 matched')
    checkclose(np.abs(e[5:,4]),[float(r['sol']) for r in check4],'I.4 Sol')
    for s,k in enumerate(('fixed','updated')):
        checkclose(err[s,1],[float(r[k+'_pair']) for r in check4],'I.4 '+k)
        for t,r in enumerate(check4):
            check(set(OPTIONS[ids[s,1,t]].split('+'))=={r[k+'_1'],r[k+'_2']},'I.4 selection')
    for row in ranking:
        t=YEARS.index(int(row['evaluation_year']))
        check(int(row['last_year'])==YEARS[t]-1,'timing')
        checkclose(np.abs(e[:t,MODEL.index(row['model'])]).mean(),float(row['earlier_mae']),'I.4 ranking')
    check(np.array_equal(ids[0,:,0],ids[1,:,0]),"same initial choice")
    for j in range(4):
        changed=all_e.copy()
        changed[5+j:]=123456.
        check(np.array_equal(choose(changed[None])[0,:,:,j],ids[:,:,j]),'look-ahead')
    return all_e,ids,err,base

def root_cov(S):
    eig,v=np.linalg.eigh((S+S.T)/2)
    check(eig.min()>-1e-10*eig.max(),'non-PSD covariance')
    R=v*np.sqrt(np.maximum(eig,0))
    checkclose(R@R.T,S,"root",1.e-6)
    return R

def batches(R):
    rng=np.random.default_rng(SEED)
    for start in range(0,DRAWS,BATCH):
        n=min(DRAWS-start,BATCH)
        noise=(rng.standard_normal((n,54))@R.T).reshape(n,9,6)
        yield slice(start,start+n),noise @ W.T

def simulate(all_e,S,ids):
    R=root_cov(S)
    var=np.stack([np.diag(W @ S[t*6:t*6+6,t*6:t*6+6] @ W.T) for t in range(5,9)])
    check((var>0).all(),"positive variances")
    se=np.sqrt(var)
    maxz=np.empty((DRAWS,3))
    # Empirical sensitivity, not a coverage claim at ties.
    boot=np.empty((DRAWS,2,4,2))
    freq=np.zeros((2,4,4,15),dtype=np.int64)
    same=np.zeros((2,4),dtype=np.int64)
    for slab,z in batches(R):
        r=all_e[None]+z
        picks=choose(r)
        check((picks[:,0,:,0]==picks[:,1,:,0]).all(),"initial agreement")
        check(np.isin(picks[:,:,3,:],np.arange(15)).all(),"valid choices")
        m=losses(r,picks).mean(-1)
        h=np.abs(r[:,5:,15]).mean(axis=1)
        boot[slab,:,:,0]=m
        boot[slab,:,:,1]=h[:,None,None]-m
        same+=(picks==ids[None]).all(-1).sum(0)
        for s,k,t in np.ndindex(2,4,4):
            freq[s,k,t]+=np.bincount(picks[:,s,k,t],minlength=15)
        u=np.abs(z[:,5:,:])/se
        for f,cand in enumerate(SET):
            maxz[slab,f]=np.maximum(u[:,:,15].max(axis=1),u[:,:,cand].max(axis=(1,2)))
    check((freq.sum(axis=3)==DRAWS).all(),'draw counts')
    check((freq[0,:,0,:]==freq[1,:,0,:]).all(),'first year frequencies')
    kappa=np.quantile(maxz,.99,axis=0)
    bootq=np.quantile(boot,[.025,.975],axis=0)
    print("Reselection complete. First-step critical values:", kappa,flush=True)
    del boot,maxz
    # Second step: protect every eligible evaluation path, even if selected on the same panel.
    # Columns: [low, high] errors of estimation for [MAE, gain].
    limits=np.empty((DRAWS,2,3,2,2))
    for slab,zall in batches(R):
        z=zall[:,5:,:]
        for f,cand in enumerate(SET):
            left=all_e[5:]-kappa[f]*se
            right=all_e[5:]+kappa[f]*se
            da=np.abs(left+z)-np.abs(left)
            db=np.abs(right+z)-np.abs(right)
            low=np.minimum(da,db)
            high=np.maximum(da,db)
            check((low<=high).all(),'bounds')
            hmin=low[:,:,15].mean(axis=1)
            hmax=high[:,:,15].mean(axis=1)
            for s in range(2):
                if s==0:
                    lo=low[:,:,cand].mean(axis=1).min(axis=1)
                    hi=high[:,:,cand].mean(axis=1).max(axis=1)
                else:
                    lo=low[:,:,cand].min(axis=2).mean(axis=1)
                    hi=high[:,:,cand].max(axis=2).mean(axis=1)
                limits[slab,s,f,0,0]=lo
                limits[slab,s,f,0,1]=hi
                limits[slab,s,f,1,0]=hmin-hi
                limits[slab,s,f,1,1]=hmax-lo
    check((limits[:,0,:,:,0]>=limits[:,1,:,:,0]-1.e-8).all(),'rolling lower')
    check((limits[:,0,:,:,1]<=limits[:,1,:,:,1]+1.e-8).all(),'rolling upper')
    adjust=np.stack((np.quantile(limits[...,1],.98,axis=0), np.quantile(limits[...,0],.02,axis=0)),axis=-1)
    return freq,same/DRAWS,bootq,kappa,adjust

def export(dst,archive,all_e,ids,err,base,res):
    freq,same,boot,kappa,adjust=res
    tables={}
    annual=[]; summaries=[]; stability=[]; ranks=[]
    for j in range(4):
        means=np.abs(all_e[:5+j,:15]).mean(axis=0)
        for k in range(15):
            ranks.append(dict(through=2022+j,option=OPTIONS[k],earlier_mae=means[k],rank_15=1+int((means<means[k]).sum())))
    for s,k in np.ndindex(2,4):
        for j,t in enumerate(TEST):
            i=ids[s,k,j]
            annual.append(dict(schedule=WHEN[s],rule=RULE[k],year=t,through=2022+s*j,selected=OPTIONS[i],
                signed=all_e[5+j,i],absolute=err[s,k,j],historical=base[j],gain=base[j]-err[s,k,j],
                selection_frequency=freq[s,k,j,i]/DRAWS))
            for a,c in enumerate(freq[s,k,j]):
                if c:
                    stability.append(dict(schedule=WHEN[s],rule=RULE[k],year=t,option=OPTIONS[a],draws=c,frequency=c/DRAWS))
        mae=err[s,k].mean()
        gain=base.mean()-mae
        row=dict(schedule=WHEN[s],rule=RULE[k],estimates=' / '.join(OPTIONS[x] for x in ids[s,k]),historical=base.mean(),
                 mae=mae,gain=gain,pct_gain=100*gain/base.mean(),wins=int((base>err[s,k]).sum()),
                 same_path=same[s,k],eligible_paths=(5,10,10,15)[k]**(1 if s==0 else 4))
        for metric,(val,name) in enumerate([(mae,'mae'),(gain,'gain')]):
            for prefix,bounds in [('ci',val-adjust[s,FAM[k],metric]),('joint',val-adjust[1,2,metric]),('reselect',boot[:,s,k,metric])]:
                low,high=bounds
                if metric==0:low=max(0.,low)
                check(low<=high,'ordered')
                row[prefix+'_'+name+'_lo']=low
                row[prefix+'_'+name+'_hi']=high
            check(row['joint_'+name+'_lo']<=row['ci_'+name+'_lo']+1e-8 and row['joint_'+name+'_hi']>=row['ci_'+name+'_hi']-1e-8,'nested')
        summaries.append(row)
        print(WHEN[s],RULE[k],row['estimates'],*(round(row[n],2) for n in ('mae','gain','ci_gain_lo','ci_gain_hi','joint_gain_lo','joint_gain_hi','reselect_gain_lo','reselect_gain_hi','same_path')),flush=True)
    tables['summary']=summaries
    tables['annual']=annual
    tables['ranking']=ranks
    tables['stability']=stability
    tables['critical_values']=[dict(schedule=WHEN[s],candidates=(5,10,15)[f],kappa=kappa[f],
        metric=('mae','gain')[metric],lower_correction=adjust[s,f,metric,0],upper_correction=adjust[s,f,metric,1])
        for s,f,metric in np.ndindex(2,3,2)]
    dst.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        with (dst/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (dst/'run.txt').write_text(f"{archive.name} SHA-256 {hashlib.sha256(archive.read_bytes()).hexdigest()}\nNumPy {np.__version__}, Python {sys.version.split()[0]}, seed {SEED}, draws {DRAWS}, batch {BATCH}.\nMatched historical MAE {base.mean():.9f} million lei.\n",encoding="utf-8")

def main(archive,dst):
    e,S,check4,ranking=inputs(archive)
    all_e,ids,err,base=evaluate(e,check4,ranking)
    print("R3.6 inputs and I.4 checks passed. MAE:",err.mean(-1),flush=True)
    res=simulate(all_e,S,ids)
    export(dst,archive,all_e,ids,err,base,res)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
