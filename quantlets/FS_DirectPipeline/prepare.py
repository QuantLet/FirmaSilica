"""Generate frozen owner inputs on the register host for the existing 12,800-firm draw."""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np,pandas as pd
root=Path.home()/'c6mac/ft/owners12800'; P=Path.home()/'Documents/2026 Digital Clone'
os.environ['FIRMSIM_DATA']=str(P/'date_firmsim_v2');sys.path.insert(0,str(P));os.umask(0o077)
from firmsim.clones import optout_build,c6_bundle
C=P/'date_firmsim_v2/clones';F=Path.home()/'c6mac/ft'
base=pd.concat([pd.read_csv(C/(s+'_keys.csv'))[['fid','cui']] for s in ('c6','optout','vat','design','episodes','clusters')]).drop_duplicates()
assert base.fid.is_unique
base=base.drop_duplicates('cui')
frames={}
for y in range(2018,2027):
    meta=pd.read_csv(F/f'p128c_1209/meta/{y}.csv')
    ids=pd.read_parquet(F/f'efn/keys/{y}.parquet').set_index('id').loc[meta.id].cui.to_numpy()
    assert len(set(ids))==12800
    frames[y]=ids
new=np.setdiff1d(np.unique(np.concatenate(list(frames.values()))),base.cui)
keys=pd.concat([base,pd.DataFrame(dict(cui=new,fid=np.arange(base.fid.max()+1,base.fid.max()+1+len(new))))],ignore_index=True)
assert keys.fid.is_unique and keys.cui.is_unique
c6_bundle.keys=lambda:keys
folder=root/'bundles';folder.mkdir(exist_ok=True)
for tt in sys.argv[1:]:
    t=int(tt);ready=folder/f'{t}.ready'
    if ready.is_file():continue
    print('building',t,flush=True)
    b,ctx=optout_build.build_for(t,frames[t]);expected=keys.loc[keys.cui.isin(frames[t]),'fid']
    assert len(b)==12800 and set(b.fid)==set(expected) and set(ctx)=={str(int(x)) for x in expected}
    b.to_parquet(folder/f'regplus_{t}.parquet',index=False)
    (folder/f'regplus_ctx_{t}.json').write_text(json.dumps(ctx))
    # Stable private map for scoring by design weight; never sent to an inference server.
    meta=pd.read_csv(F/f'p128c_1209/meta/{t}.csv')
    pd.DataFrame(dict(id=meta.id,fid=keys.set_index('cui').loc[frames[t]].fid.values)).to_parquet(folder/f'match_{t}.parquet',index=False)
    ready.write_text(json.dumps({'n':len(b),'bundle_sha256':hashlib.sha256((folder/f'regplus_{t}.parquet').read_bytes()).hexdigest()}))
    print('ready',t,len(b),flush=True)
