"""Masked-year copies of the direct owner prompts (enacted law), 2024 and 2025. No model call."""
import json, re, hashlib, os
from pathlib import Path
os.umask(0o077)
HERE=Path(__file__).resolve().parent; O=HERE.parent
MONTHS='January|February|March|April|May|June|July|August|September|October|November|December'
PROTECTED=('Activity code:','Average employees:','Revenue:','Accounting profit before tax:')
def label(y): return f'Year {y-2008}'
def mask(text,t):
    out=[]
    for line in text.split('\n'):
        if not line.startswith(PROTECTED):
            line=re.sub(r'\b(20\d\d)\b',lambda m:label(int(m[1])) if t-2<=int(m[1])<=t else m[0],line)
            line=re.sub(rf'\b({MONTHS}) Year ',r'\1 of Year ',line)
            assert not re.search(r'\b(?:19|20)\d\d\b',line),line[:80]
        out.append(line)
    return '\n'.join(out)
def prepare(t):
    rows=[json.loads(l) for l in (O/f'revised-{t}-full-pair/inputs.jsonl').open()]; assert len(rows)==12800
    res=[]
    for r in rows:
        m=mask(r['on'],t)
        assert m!=r['on'] and m.count('YOUR FIRM')==1
        a,b=r['on'].split('\n'),m.split('\n'); assert len(a)==len(b)
        assert all(x==y for x,y in zip(a,b) if x.startswith(PROTECTED))
        res.append(dict(fid=r['fid'],on=m,values=r['values'],activity=r['activity'],year=r['year']))
    buf=''.join(json.dumps(r)+'\n' for r in res).encode(); p=HERE/f'inputs_{t}.jsonl'
    if p.exists(): assert p.read_bytes()==buf
    else: p.write_bytes(buf)
    print(t,len(res),hashlib.sha256(buf).hexdigest()[:16])
    return res
if __name__=='__main__':
    for t in (2024,2025):
        res=prepare(t)
        s=re.sub(r'(Activity code|Average employees|Revenue|Accounting profit before tax): [^\n]*',r'\1: <X>',next(r['on'] for r in res if 'Historical comparison' in r['on'] and 'as a microenterprise.' in r['on']))
        print('\n'.join(l for l in s.split('\n') if 'Year' in l or 'January' in l))
