"""Rebuild Table I.5 from the earlier signed errors and saved simulation summaries.
Only the standard library is needed. See rerun.py for the full simulation.
"""
from pathlib import Path
import csv
from itertools import combinations
from statistics import mean
from math import isclose

HERE=Path(__file__).resolve().parent
MODELS=('gptoss','haiku','nemotron','qwen','sol')
BASE='tm2m_pooled'
OPTIONS=MODELS+tuple('+'.join(x) for x in combinations(MODELS,2))
SCHED=('fixed','updated')
RULE=('single','top_two','best_pair','best_of_15')
LABEL=['Best single model','Two best models','Best of ten pairs','Best of all fifteen']
CODES={'gptoss':'G','haiku':'H','nemotron':'N','qwen':'Q','sol':'S'}
TEST=range(2023,2027)
def rows(name):
    with (HERE/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def index(name,keys):
    rr=rows(name)
    labels=keys.split()
    data={tuple(r[k] for k in labels):r for r in rr}
    if len(data)!=len(rr):
        raise ValueError('duplicate key in '+name)
    return data

def ck(x,y,label):
    if not isclose(float(x),float(y),rel_tol=0,abs_tol=1.e-7):
        raise ValueError(label)

def fmt(x):
    return f"{float(x):.1f}".replace('-','$-$')

def interval(r,k):
    lo,hi=(float(r[k+'_'+s]) for s in ('lo','hi'))
    if lo>hi:
        raise ValueError('reversed interval')
    return '['+fmt(lo)+', '+fmt(hi)+']'

def verify():
    e={(int(r['year']),r['forecast']):float(r['signed']) for r in rows('../FS_Inference/annual_errors_intervals.csv')}
    def loss(t,m):
        return abs(mean(e[t,c] for c in m.split('+')))
    ranks=index('ranking.csv','through option')
    annual=index('annual.csv','schedule rule year')
    sums=index('summary.csv','schedule rule')
    counts=index('stability.csv','schedule rule year option')
    critical=index('critical_values.csv','schedule candidates metric')
    ref=index('../FS_Sensitivity/selection.csv','year')
    for n,expected in [(len(ranks),60),(len(annual),32),(len(sums),8),(len(critical),12)]:
        ck(n,expected,'rows')
    details={}
    for end in range(2022,2026):
        score={m:mean(loss(t,m) for t in range(2018,end+1)) for m in OPTIONS}
        for m,v in score.items():
            r=ranks[str(end),m]
            ck(v,r['earlier_mae'],'earlier error')
            ck(1+sum(x<v for x in score.values()),r['rank_15'],'rank')
        first=sorted(MODELS,key=score.get)
        details[end]=(first[0],'+'.join(sorted(first[:2])),min(OPTIONS[5:],key=score.get),min(OPTIONS,key=score.get))
    hist=mean(loss(t,BASE) for t in TEST)
    for s in SCHED:
        for i,k in enumerate(RULE):
            r=sums[s,k]
            options=[]
            for t in TEST:
                end=2022 if s=='fixed' else t-1
                m=details[end][i]
                y=str(t)
                an=annual[s,k,y]
                if an['selected']!=m or int(an['through'])!=end:
                    raise ValueError('timing or model choice')
                ck(loss(t,m),an['absolute'],'error')
                ck(mean(e[t,c] for c in m.split('+')),an['signed'],'signed')
                ck(loss(t,BASE),an['historical'],'reference')
                ck(loss(t,BASE)-loss(t,m),an['gain'],'gain')
                if i==1:ck(loss(t,m),ref[y,][s+'_pair'],'I.4')
                total=sum(int(v['draws']) for key,v in counts.items() if key[:3]==(s,k,y))
                ck(total,1000000,'simulation count')
                ck(int(counts[s,k,y,m]['draws'])/total,an['selection_frequency'],'selection frequency')
                options.append(m)
            mae=mean(loss(t,m) for t,m in zip(TEST,options))
            gain=hist-mae
            for key,v in [('historical',hist),('mae',mae),('gain',gain),('pct_gain',100*gain/hist)]:
                ck(v,r[key],key)
            ck(sum(loss(t,m)<loss(t,BASE) for t,m in zip(TEST,options)),r['wins'],'wins')
            if r['estimates']!=' / '.join(options):
                raise ValueError('model sequence')
            n=(5,10,10,15)[i]
            ck(n**(1 if s=='fixed' else 4),r['eligible_paths'],'family size')
            for metric,v in [('mae',mae),('gain',gain)]:
                for pr,sch,num in [('ci',s,n),('joint','updated',15)]:
                    a=critical[sch,str(num),metric]
                    for side,what in [('lo','lower'),('hi','upper')]:
                        value=v-float(a[what+'_correction'])
                        if metric=='mae': value=max(0.,value)
                        ck(value,r[pr+'_'+metric+'_'+side],'interval')
            if not 0<=float(r['same_path'])<=1:raise ValueError('frequency')
    return sums,annual

def build():
    sums,annual=verify()
    direct,=rows("contrast.csv")
    a,b=sums['fixed','single'],sums['fixed','best_pair']
    for k,val in dict(through=2022,first=2023,last=2026,contrasts=50,draws=1000000,seed=20261231).items():
        ck(direct[k],val,k)
    for k,r in [('single',a),('pair',b)]:
        if r['estimates']!=' / '.join([direct[k]]*4):
            raise ValueError('fixed '+k)
    delta=float(b['mae'])-float(a['mae'])
    ck(delta,direct['pair_minus_single'],'unrounded contrast')
    ck(delta-float(direct['q98']),direct['ci_lo'],'contrast lower')
    ck(delta-float(direct['q02']),direct['ci_hi'],'contrast upper')
    if not (float(direct['kappa'])>0 and float(direct['q02'])<0<float(direct['q98'])):
        raise ValueError('critical values')
    lines=[r"""\begin{table}[!htbp]\centering\footnotesize
\caption{Choosing a forecast on earlier errors and evaluating it in 2023--2026}\label{tab:selectionrules}
\setlength{\tabcolsep}{1.2pt}
\textit{A. Selected forecasts and mean annual absolute error}\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccrrr@{}}\toprule
&\multicolumn{4}{c}{Forecast used in}& &\multicolumn{2}{c}{\shortstack{95\% confidence interval\\for the error}}\\
\cmidrule(lr){2-5}\cmidrule(l){7-8}
Rule & 2023 & 2024 & 2025 & 2026 & Error & Within rule & All rules\\\midrule"""]
    for panel in [0,1]:
        if panel:
            lines.append(r"""\medskip\textit{B. Gain over the matched historical forecast and stability of the choice}\par\smallskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}\toprule
& &\multicolumn{2}{c}{95\% confidence interval for the gain}&\multicolumn{2}{c}{Repeating the selection}\\
\cmidrule(lr){3-4}\cmidrule(l){5-6}
Rule & Gain & Within rule & All rules & \shortstack[r]{Same four\\choices (\%)} & \shortstack[r]{Gain, 2.5th and\\97.5th percentiles}\\\midrule""")
        for s in SCHED:
            title='Fixed choice on 2018--2022' if s=='fixed' else 'Choice updated each year'
            if s=='updated':lines.append(r'\midrule')
            lines.append(r'\multicolumn{'+str(8 if panel==0 else 6)+r'}{@{}l}{\emph{'+title+r'}}\\')
            for i,k in enumerate(RULE):
                r=sums[s,k]
                if not panel:
                    seq=['+'.join(CODES[x] for x in annual[s,k,str(t)]['selected'].split('+')) for t in TEST]
                    cells=seq+[fmt(r['mae']),interval(r,'ci_mae'),interval(r,'joint_mae')]
                else:
                    cells=[fmt(r['gain']),interval(r,'ci_gain'),interval(r,'joint_gain'),fmt(100*float(r['same_path'])),interval(r,'reselect_gain')]
                lines.append(' & '.join([LABEL[i]]+cells)+r' \\')
        lines.append(r'\bottomrule\end{tabular*}\par\smallskip')
    lines.append(r"\begin{minipage}{\linewidth}\footnotesize")
    lines.append(r"\textit{Fixed choices.} The estimated mean annual error of the best pair exceeds that of the best single model by "
                 +fmt(delta)+r" million lei, with a simultaneous 95\% confidence interval of "+interval(direct,'ci')
                 +r" million over the 50 fixed comparisons. We calculate the difference before rounding.\par\smallskip")
    lines.append(r"""
Million lei a year. S denotes GPT-6 Sol, N Nemotron 3.5, Q Qwen 4 and H Claude Haiku 5.5. A plus sign denotes equal weights. We rank forecasts by mean absolute error from 2018 through 2022 or through the year preceding the forecast. The two best models are ranked separately. The best pair minimises the error of the average. The matched historical forecast has an error of 274.0 million lei. A positive gain favours the selected forecast.
\par\smallskip
The confidence intervals allow for all choices within a rule or across rules, separately for error and gain. In the last two columns we repeat the selection in each of 1{,}000{,}000 draws. We report how often all four choices recur and the percentiles of the resulting gains.
\end{minipage}\end{table}""")
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    text=build()
    if text.strip()!=(HERE/'../FS_Results/Table_I.5.tex').read_text(encoding='utf-8').strip():
        raise ValueError('Table I.5')
    (HERE/'selection_rules.tex').write_text(text,encoding='utf-8')
    print("I.5 agrees with the rankings, 32 annual comparisons and stored simulation results.")
