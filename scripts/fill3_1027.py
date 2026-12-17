"""10-27: (1) LlamaIndex 칸 전체 문항 정답률+잘림, (2) 모든 본표 칸 잘림 수, (3) 모든 본표 칸 절대 TTFT(후반 절반, 28시점 평균). CPU."""
import json, glob, re, os, statistics as st
from math import comb
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R=RECOSPAN_ROOT
FIN=re.compile(r'FINAL:\s*`?([^\s`*]+)`?'); fp=lambda t:(FIN.findall(t or '') or [None])[-1]
def p2(lo,ga):
    n=lo+ga; return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(min(lo,ga)+1))/2**n)

# ---------- (1) LlamaIndex 정답률 (전체 문항) ----------
CELLS=[('qwen',s,'sort') for s in ('lis','lim','lil')]+[('llama',s,'sort') for s in ('lis','lim','lil')]+[('llama','lil','')]+[('mistral','lis','sort')]
out={}
print('## (1) LlamaIndex 전체 문항 FINAL 정답률 (same method as acc_allq.py; key = judge/bugloc_li_ys_*)')
print('| 모델 | 칸 | 시점 | 전체 n | off→재사용 | %p | 맞→틀/틀→맞 | p | 잘림 off/재사용 | 주 집합 n | %p | p |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for M,sz,so in CELLS:
    tot=[0]*7; main=[0,0,0,0,0]; ns=0; missing=[]
    for f in sorted(glob.glob(f'{R}/results/rag_text_{M}_ys_*_{sz}{so}off.json')):
        snap=re.search(r'_ys_([a-z]+\d+)_',f).group(1)
        g=f.replace(f'{sz}{so}off.json',f'{sz}{so}x0.json')
        key=f'{R}/results/judge/bugloc_li_ys_{snap}_{sz}{so}fin_key.json'
        if not (os.path.exists(g) and os.path.exists(key)): missing.append(snap); continue
        A=json.load(open(f));B=json.load(open(g));K=json.load(open(key))
        ids=[i for i in K if i in A and i in B]
        ok=lambda T,i: fp(T.get(i))==K[i]['answer']
        tot[0]+=len(ids); tot[1]+=sum(ok(A,i) for i in ids); tot[2]+=sum(ok(B,i) for i in ids)
        tot[3]+=sum(ok(A,i) and not ok(B,i) for i in ids); tot[4]+=sum(ok(B,i) and not ok(A,i) for i in ids)
        tot[5]+=sum(not fp(A.get(i)) for i in ids); tot[6]+=sum(not fp(B.get(i)) for i in ids); ns+=1
        sc=f'{R}/results/score_git/{M}_ys_{snap}_{sz}{so}x0.json'
        if os.path.exists(sc):
            m=json.load(open(sc))['주_FINAL']; main[0]+=m['n']; main[1]+=m['off']; main[2]+=m['x0']; main[3]+=m['lost']; main[4]+=m['gain']
    if not ns: print(f'| {M} | {sz}{so} | 0 | (no files) |'); continue
    n,o,x,lo,ga,to,tx=tot
    mp=f"{(main[2]-main[1])/main[0]*100:+.1f}" if main[0] else '-'
    mpv=f"{p2(main[3],main[4]):.3f}" if main[0] else '-'
    print(f'| {M} | {sz}{"" if so else " 정렬끔"} | {ns} | {n} | {o}→{x} | {(x-o)/n*100:+.1f} | {lo}/{ga} | {p2(lo,ga):.3f} | {to}/{tx} | {main[0] or "-"} | {mp} | {mpv} |' + (f' missing={missing}' if missing else ''))
    out[f'{M}_{sz}{so}']=dict(snaps=ns,n=n,off=o,x0=x,lost=lo,gain=ga,p=p2(lo,ga),trunc_off=to,trunc_x0=tx,main_n=main[0],main_off=main[1],main_x0=main[2],main_lost=main[3],main_gain=main[4])
json.dump(out,open(f'{R}/results/yearsnap/acc_allq_li_1027.json','w'),indent=1,ensure_ascii=False)

# ---------- (2) 잘림 수: 기존 acc_allq_1024.json + 새 LlamaIndex ----------
prev=json.load(open(f'{R}/results/yearsnap/acc_allq_1024.json'))
allq={**prev,**out}
print('\n## (2) 본표 모든 칸 잘림(FINAL 없음) 수, off / 재사용 (전체 문항 n)')
print('| 칸 | n | 잘림 off | 잘림 재사용 |'); print('|---|---|---|---|')
for k,v in allq.items(): print(f"| {k} | {v['n']} | {v['trunc_off']} | {v['trunc_x0']} |")

# ---------- (3) 절대 TTFT ----------
def half(p):
    v=json.load(open(p)); return st.mean(v[len(v)//2:])
print('\n## (3) 절대 TTFT (초): 시점마다 3회 후반 절반 평균의 평균 → 28시점 평균. 변화율 = 시점별 변화율의 28시점 평균 (본표 방식)')
print('| 모델 | 칸 | 시점 | off (s) | 재사용 (s) | 후반 절반 변화 (시점 평균) | 전체 평균 비(재사용/off) |'); print('|---|---|---|---|---|---|---|')
abs_out={}
for M in ('qwen','llama','mistral'):
  for sz in ('s','m','l','bms','bmm','bml','lis','lim','lil'):
    offs=[];xs=[];chg=[]
    for d in sorted(glob.glob(f'{R}/results/ttft_{M}_ys_*_{sz}sort_c4')):
        tag=os.path.basename(d)[len('ttft_'):]
        ho=[];hx=[]
        for r in range(3):
            po=f'{R}/results/rag_ttft_tt{tag}_r{r}off.json'; px=f'{R}/results/rag_ttft_tt{tag}_r{r}x0.json'
            if os.path.exists(po) and os.path.exists(px): ho.append(half(po)); hx.append(half(px))
        if not ho: continue
        offs.append(st.mean(ho)); xs.append(st.mean(hx)); chg.append((st.mean(hx)-st.mean(ho))/st.mean(ho)*100)
    if offs:
        print(f'| {M} | {sz} | {len(offs)} | {st.mean(offs):.2f} | {st.mean(xs):.2f} | {st.mean(chg):+.1f}% | {st.mean(xs)/st.mean(offs):.3f} |')
        abs_out[f'{M}_{sz}']=dict(snaps=len(offs),off_s=st.mean(offs),x0_s=st.mean(xs),half_change_pct=st.mean(chg),per_snap_off=offs,per_snap_x0=xs)
json.dump(abs_out,open(f'{R}/results/yearsnap/ttft_abs_1027.json','w'),indent=1)
