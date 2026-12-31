"""Qwen 4 (local, ollama on this Mac) on the same enacted-law prompts, all nine panel years. No paid call."""
import concurrent.futures as cf
import fcntl, hashlib, json, os, random, sqlite3, sys, threading, time
from pathlib import Path
import requests
HERE=Path(__file__).resolve().parent; O=HERE.parent
sys.path.insert(0,str(O/'reviewed-forward-2025-26'))
from run_forward import ARM, reviewed, llm, parsed
os.umask(0o077)
PORTS=(18539,18546)   # this Mac; m5a through an ssh tunnel (same model digest, same server settings)
PORT=18539; LOCAL=threading.local(); FREE=[]; MODEL='qwen4:35b-a3b-q4_K_M'; DIGEST='2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd'
YEARS=(2018,2019,2020,2021,2022,2023,2024,2025,2026)
class API:   # request of Codex's FixedAPI, unchanged
    def chat(self,model,msgs,tools,temperature,seed):
        payload=dict(model=model,messages=msgs,think=False,stream=False,options=dict(temperature=0,seed=seed,num_ctx=8192,num_predict=256))
        if tools:payload['tools']=tools
        response=requests.post(f'http://127.0.0.1:{LOCAL.port}/api/chat',json=payload,timeout=300); response.raise_for_status()
        message=response.json()['message']
        calls=[(t['function']['name'],t['function']['arguments']) for t in message.get('tool_calls',[])]
        return dict(message={k:v for k,v in message.items() if k in ('role','content','tool_calls')},calls=calls,content=message.get('content',''))
    def tool_message(self,name,content): return dict(role='tool',tool_name=name,content=content)
api=API()
def inputs(t):
    p=O/f'revised-{t}-full-pair/inputs.jsonl' if t in (2024,2025) else HERE/f'inputs_{t}.jsonl'
    rows=[json.loads(l) for l in p.open()]; assert len(rows)==12800; return rows
def reuse():
    """Answers of Codex's Qwen run on identical enacted-law prompts (2025 complete, part of 2024)."""
    p=HERE/'qwen_reused.jsonl'
    if p.exists(): return
    db=sqlite3.connect(f'file:{O}/qwen4-direct-full-impact/response.db?mode=ro',uri=True); out=[]
    for t in (2024,2025):
        rows={r['fid']:r for r in inputs(t)}
        for fid,q,h in db.execute("select fid,q,hash from q where year=? and arm='on'",(t,)):
            if hashlib.sha256(rows[fid]['on'].encode()).hexdigest()==h and 0<=q<=1: out.append(dict(year=t,fid=fid,q=q,source='codex'))
    p.write_text(''.join(json.dumps(r)+'\n' for r in out)); print('reused',len(out),flush=True)
def run(limit):
    ports=[]
    for port in PORTS:
        try: tags=requests.get(f'http://127.0.0.1:{port}/api/tags',timeout=10).json()['models']
        except requests.RequestException: continue
        if any(m['name']==MODEL and m['digest']==DIGEST for m in tags): ports.append(port)
    assert PORT in ports; print('servers',ports,flush=True)
    FREE.extend(p for p in ports for _ in range(4))
    def bind(): LOCAL.port=FREE.pop()
    reuse()
    tool=json.loads(json.dumps(llm.TOOL_P))
    tool['function']['description']='Illustrative fiscal calculator in kora. Defaults use only the displayed accounts as an unchanged illustrative scenario. Supply any missing inputs yourself. Calculations do not establish eligibility.'
    def ask(r):
        msgs=[{'role':'system','content':reviewed.SYSTEM},{'role':'user','content':r['on']}]
        values=r['values']
        for turn in range(6):
            if turn==5: msgs.append({"role":"user","content":"No more calculations are available. "+reviewed.OUTPUT})
            out=api.chat(MODEL,msgs,[tool] if turn<5 else None,None,0)
            if out['message'] is None:raise RuntimeError(str(out.get('error','API error'))[:250])
            msgs.append(out['message'])
            if out['calls'] and turn<5:
                for call_id,args in out['calls']:
                    try:
                        if not r['activity'] and args.get('regime')=='micro':raise ValueError('Activity unknown. Apply the alternative statutory rates.')
                        if args.get('year','this_year')!='this_year':raise ValueError('This calculator covers only the supplied year.')
                        if not all(args.get(k) is not None or k in values for k in ('revenue','profit','employees')):raise ValueError('Supply the missing scenario assumptions.')
                        rev=values.get('revenue',args.get('revenue',0)); pr=values.get('profit',args.get('profit',0))
                        defaults={'revenue':rev,'margin':pr/rev if rev else 0,'employees':values.get('employees',args.get('employees',0))}
                        kwargs=dict(args);kwargs.setdefault('profit',pr)
                        result=llm.tax_tool_p(r["year"],ARM,r['activity'],defaults,**kwargs)
                    except (ValueError,TypeError,KeyError) as e:result={'unavailable':str(e)}
                    msgs.append(api.tool_message(call_id,json.dumps(result)))
                continue
            q=parsed(out['content'])
            if q is not None:return q
            msgs.append({'role':'user','content':reviewed.OUTPUT})
        return None
    path=HERE/'qwen_answers.jsonl'; done={(z['year'],z['fid']) for z in map(json.loads,(HERE/'qwen_reused.jsonl').open())}
    if path.exists():
        for z in map(json.loads,path.open()): assert (z['year'],z['fid']) not in done; done.add((z['year'],z['fid']))
    per=[]
    for t in YEARS:
        rows=inputs(t); random.Random(20261212+t).shuffle(rows)      # same order as the Haiku runs, so the pilot firms coincide
        per.append([r for r in (rows[:limit] if limit else rows) if (t,r['fid']) not in done])
    jobs=[r for k in range(max(map(len,per))) for rows in per if k<len(rows) for r in [rows[k]]]   # years interleaved
    print('to ask',len(jobs),'saved',len(done),flush=True); t0=time.time(); n=0; bad=0
    def task(r):
        for attempt in range(3):
            try:
                q=ask(r)
                if q is not None: return dict(year=r['year'],fid=r['fid'],q=q)
            except requests.RequestException: time.sleep(20)
        return dict(year=r['year'],fid=r['fid'],q=None)
    with path.open('a') as f,(HERE/'qwen_invalid.jsonl').open('a') as g,cf.ThreadPoolExecutor(len(FREE),initializer=bind) as pool:
        for z in pool.map(task,jobs):
            if z['q'] is None: bad+=1; g.write(json.dumps(z)+'\n'); g.flush()
            else: f.write(json.dumps(z)+'\n'); f.flush(); n+=1
            if (n+bad)%500==0: print('done',n+bad,'invalid',bad,'per hour',round((n+bad)/(time.time()-t0)*3600),flush=True)
    print('end; valid',n,'invalid',bad,'seconds',round(time.time()-t0),flush=True)
if __name__=='__main__':
    with (HERE/'qwen.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB); run(int(sys.argv[1]) if len(sys.argv)>1 else 0)
