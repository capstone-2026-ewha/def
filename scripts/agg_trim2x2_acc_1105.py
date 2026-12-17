"""agg_trim2x2_acc_1105.py — TRIM 2×2 정답률(전체 문항 FINAL, 같은 실행 off 짝 부호검정). acc_allq.py 와 같은 방식. CPU.
칸: 켬+TRIM0 = l sort(본표), 끔+TRIM0 = l(절제), 켬+TRIM32 = lsorttr32, 끔+TRIM32 = ltr32.
사용: envs/vllm/bin/python scripts/agg_trim2x2_acc_1105.py  → results/trim2x2_1104/acc_2x2_1105.json
"""
import json, glob, re, os
from math import comb
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R=RECOSPAN_ROOT
FIN=re.compile(r'FINAL:\s*`?([^\s`*]+)`?'); fp=lambda t:(FIN.findall(t or '') or [None])[-1]
def p2(lo,ga):
    n=lo+ga; return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(min(lo,ga)+1))/2**n)
CELLS=[('켬','TRIM0','lsort','lsortfin'),('켬','TRIM32','lsorttr32','lsortfin'),('끔','TRIM0','l','lfin'),('끔','TRIM32','ltr32','lfin')]
out={}
print('| 모델 | 순서 고정 | 재계산 | 시점 | n | off→재사용 | 변화 %p | 맞→틀/틀→맞 | p | 잘림 off/재사용 |')
print('|---|---|---|---|---|---|---|---|---|---|')
for M in ('llama','qwen'):
    for od,tr,tag,keyv in CELLS:
        t=[0]*7; ns=0
        for f in sorted(glob.glob(f'{R}/results/rag_text_{M}_ys_*_{tag}off.json')):
            snap=re.search(r'_ys_([a-z]+\d+)_',f).group(1)
            g=f[:-len('off.json')]+'x0.json'; key=f'{R}/results/judge/bugloc_ys_{snap}_{keyv}_key.json'
            if not (os.path.exists(g) and os.path.exists(key)): print('  누락', M, snap, tag); continue
            A=json.load(open(f)); B=json.load(open(g)); K=json.load(open(key))
            ids=[i for i in K if i in A and i in B]; ok=lambda T,i: fp(T.get(i))==K[i]['answer']
            t[0]+=len(ids); t[1]+=sum(ok(A,i) for i in ids); t[2]+=sum(ok(B,i) for i in ids)
            t[3]+=sum(ok(A,i) and not ok(B,i) for i in ids); t[4]+=sum(ok(B,i) and not ok(A,i) for i in ids)
            t[5]+=sum(not fp(A.get(i)) for i in ids); t[6]+=sum(not fp(B.get(i)) for i in ids); ns+=1
        n,o,x,lo,ga,to,tx=t
        if not n: continue
        print(f'| {M} | {od} | {tr} | {ns} | {n} | {o}→{x} | {(x-o)/n*100:+.1f} | {lo}/{ga} | {p2(lo,ga):.3f} | {to}/{tx} |')
        out[f'{M}_{tag}']=dict(order=od,trim=tr,snaps=ns,n=n,off=o,x0=x,d_pp=(x-o)/n*100,lost=lo,gain=ga,p=p2(lo,ga),trunc_off=to,trunc_x0=tx)
json.dump(out,open(f'{R}/results/trim2x2_1104/acc_2x2_1105.json','w'),indent=1,ensure_ascii=False)
