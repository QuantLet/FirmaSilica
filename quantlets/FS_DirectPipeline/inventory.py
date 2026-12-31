from pathlib import Path
import numpy as np,pandas as pd,json,sys
home=Path.home()/'c6mac';P=Path.home()/'Documents/2026 Digital Clone';C=P/'date_firmsim_v2/clones'
mods=['claude-haiku-5-5','qwen3.8-27b-fp8','Qwen3.8-Flash-Next-mixed-3_8bit']
keys=pd.concat([pd.read_csv(C/(s+'_keys.csv'))[['fid','cui']] for s in ('c6','optout','vat','design','episodes','clusters')]).drop_duplicates().set_index('fid');assert keys.index.is_unique
def vals(f):
 if not f.exists():return set()
 ids=set()
 for line in f.open():
  if not line.strip():continue
  x=json.loads(line);v=(x.get('probabilities') or {}).get('p_micro')
  if isinstance(v,(float,int)) and 0<=v<=1:ids.add(x['fid'])
 return ids
from glob import glob
out=[]
for t in range(2018,2027):
 meta=pd.read_csv(home/f'ft/p128c_1209/meta/{t}.csv')
 ids=pd.read_parquet(home/f'ft/efn/keys/{t}.parquet').set_index('id').loc[meta.id].cui
 assert len(ids)==12800 and ids.is_unique
 target=set(keys.index[keys.cui.isin(ids)])
 cluster=[]; all_repo=[]
 for m in mods:
  pair=set()
  for repo in sorted(home.glob('repo*')):
   folder=repo/'date_firmsim/clones/c6_logs'/m
   if not folder.is_dir():continue
   new=folder/'anon_c6p_abl_regplus'/f'{t}.jsonl';old=folder/'anon_c6p_abl_regplus_cf'/f'{t}.jsonl'
   if not new.is_file() or not old.is_file():continue
   common=target & vals(new) & vals(old);pair.update(common)
   if repo.name=='repo_clu':cq=common
  cluster.append(cq if 'cq' in locals() else set());all_repo.append(pair)
  if 'cq' in locals():del cq
 x=pd.read_parquet(C/f'tasks/X_{t}.parquet',columns=['cui'])
 row=[t,len(ids),ids.isin(x.cui).sum(),*map(len,cluster),len(set.intersection(*cluster)),*map(len,all_repo),len(set.intersection(*all_repo))]
 print(','.join(map(str,row)),flush=True)
