"""One arm, in one process. Keep account histories and logs private to the data host."""
from pathlib import Path
import argparse,hashlib,json,os,sys,urllib.request
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('year',type=int);p.add_argument('arm',choices=('regplus','regplus_cf'))
p.add_argument('--model',choices=['Qwen3.8-Flash-Next-mixed-3_8bit','qwen3.8-27b-fp8'],default='Qwen3.8-Flash-Next-mixed-3_8bit')
p.add_argument('--port',type=int,default=8003);p.add_argument('--limit',type=int);p.add_argument('--workers',type=int,default=6)
a=p.parse_args()
P=Path.home()/'Documents/2026 Digital Clone';root=Path.home()/'c6mac/ft/owners12800';data=root/'bundles';os.umask(0o077)
os.environ['FIRMSIM_DATA']=str(P/'date_firmsim_v2');sys.path.insert(0,str(P))
from firmsim.clones import c6_llm,c6p_llm,c6p_ablate,episodes_rules
c6_llm.guard(a.year,False)
url='http://127.0.0.1:'+str(a.port)
models=json.load(urllib.request.urlopen(url+'/v1/models',timeout=6))
assert a.model in [m['id'] for m in models['data']]
manifest=json.loads((data/f'{a.year}.ready').read_text())
bundle=data/f'regplus_{a.year}.parquet'
assert hashlib.sha256(bundle.read_bytes()).hexdigest()==manifest['bundle_sha256']
b=pd.read_parquet(bundle);assert len(b)==12800 and b.fid.is_unique
# Same prompt, calculator and counterfactual wrapper as the paired-law study.
episodes_rules.HORECA_FIDS=set(b.loc[pd.to_numeric(b.caen_rev2,errors='coerce').floordiv(100).isin([55,56]),'fid'])
c6p_ablate.OUT=data;c6_llm.LOGS=root/'answers'
c6_llm.VARIANT.update(context=('macro','news'),persona='owner',firm_info='full')
c6p_ablate.apply(a.arm)
# Both Macs save to this data host. Serialize writers to the same year and law.
import fcntl
lockdir = root / 'locks'
lockdir.mkdir(exist_ok=True)
writer_lock = (lockdir / f'{a.model}.{a.year}.{a.arm}.lock').open('a')
fcntl.flock(writer_lock, fcntl.LOCK_EX)
if a.limit:b=b.iloc[:a.limit]
D=c6p_llm.run(c6_llm.OpenAI(url),a.model,a.year,'anon',b,tag='_panel12800_'+a.arm,workers=a.workers,official=False)
print(a.year,a.arm,'firms attempted',len(b),'rows',len(D),flush=True)
