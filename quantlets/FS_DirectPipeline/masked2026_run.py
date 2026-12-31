"""Haiku on the masked-year prompts, enacted law, 2026 (approved 14 Dec 2026, cap 5 USD). One ledger, hard cap with pre-call reservations."""
import concurrent.futures as cf
import fcntl, json, os, random, sys, threading
from pathlib import Path
HERE=Path(__file__).resolve().parent; O=HERE.parent
sys.path.insert(0,str(O/'reviewed-forward-2025-26'))
from run_forward import ARM, MODEL, reviewed, llm, parsed, c6_llm, ClaudeAPI
os.umask(0o077)
CAP=4.95
class CappedAPI(ClaudeAPI):
    condition=threading.Condition(); reserved=0.0
    def chat(self,model,msgs,tools,temperature,seed):
        size=len(json.dumps([msgs,tools],ensure_ascii=True).encode())
        reserve=((size+6000)*.125+256*.50)/1e6
        with self.condition:
            while self.spent+self.reserved+reserve>CAP-0.04:
                if self.reserved<1e-10:raise RuntimeError('budget limit')
                self.condition.wait()
            self.reserved+=reserve
        try:return super().chat(model,msgs,tools,temperature,seed)
        finally:
            with self.condition:
                self.reserved-=reserve; self.condition.notify_all()
def run(limit):
    c6_llm.LOGS=HERE/'ledger'
    for name in ['CLAUDE_THINKING','ANTHROPIC_AUTH_TOKEN','ANTHROPIC_BASE_URL']: os.environ.pop(name,None)
    assert 'ANTHROPIC_API_KEY' in os.environ   # the key is read from the environment
    api=CappedAPI(MODEL,CAP,.10,.01,.50,max_out=256)
    assert api.ledger.resolve()==(HERE/'ledger'/MODEL/'api_calls.jsonl').resolve()
    print('ledger start',round(api.spent,4),flush=True)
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
        raise RuntimeError('No valid probability after bounded attempts.')
    path=HERE/'answers.jsonl'; done=set()
    if path.exists():
        for line in path.open():
            z=json.loads(line); assert (z['year'],z['fid']) not in done and 0<=z['q']<=1; done.add((z['year'],z['fid']))
    jobs=[]
    import numpy as np
    for t in (2026,):
        rows=[json.loads(l) for l in (HERE/f'inputs_{t}.jsonl').open()]; assert len(rows)==12800
        random.Random(20261212+t).shuffle(rows)
        v=np.load(O/f'valuation/{t}.npz'); valued={int(a) for a,b in zip(v['anon'],v['available']) if b}
        rows=rows[:limit] if limit else [r for r in rows if r['fid'] in valued]   # 14 Dec: pilot cost 0.0004 USD an answer puts 12,800 above the cap; only the firms whose tax can be valued are asked
        jobs+=[r for r in rows if (t,r['fid']) not in done]
    print('to ask',len(jobs),'saved',len(done),flush=True)
    stop=threading.Event()
    def task(r):
        if stop.is_set(): return None
        for attempt in range(3):
            try:return dict(year=r['year'],fid=r['fid'],q=ask(r))
            except RuntimeError as err:
                if 'No valid probability after bounded attempts' not in str(err) or attempt==2:raise
    failures=[];n=0
    with path.open('a') as f,cf.ThreadPoolExecutor(48) as pool:
        for future in cf.as_completed([pool.submit(task,j) for j in jobs]):
            try:z=future.result()
            except BaseException as exc:
                if not failures:print('stopped:',type(exc).__name__,str(exc)[:180],flush=True)
                failures.append(type(exc).__name__);stop.set();continue
            if z:
                f.write(json.dumps(z)+'\n');f.flush();n+=1
                if n%1000==0:print('saved',n,'ledger',round(api.spent,4),flush=True)
    print('end; new answers',n,'failures',len(failures),'ledger',round(api.spent,4),flush=True)
if __name__=='__main__':
    with (HERE/'run.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(int(sys.argv[1]) if len(sys.argv)>1 else 0)
