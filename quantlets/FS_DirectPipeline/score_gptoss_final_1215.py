"""gpt-oss 120b, final run (job 331, all 12,800 firms a year, 115,200 answers), next to the matched historical forecast and Haiku on the same firms; Qwen 4 without
reasoning scored the same way for the side-by-side table. Stable firm key, 3,000 replicates. Aggregates only."""
import score_think_final_1215 as T
T.MODELS['gptoss']=T.read(T.D/'gptoss.jsonl')
if __name__=='__main__':
    for k in ('gptoss','qwen'): assert all(len(T.MODELS[k][t])==12800 for t in T.ALL),k
    T.run('gptoss').to_csv(T.HERE/'final_1215_gptoss.csv',index=False)
    T.run('qwen').to_csv(T.HERE/'final_1215_qwen.csv',index=False)
