"""10-15: 속도 지표 두 가지 비교 — 후반 절반 평균(본표 주지표, 08-30 결정) vs 팔 전체 합.
원자료 results/rag_ttft_tt<모델>_ys_<시점>_<s|m|l>sort_c<동시>_r<k>{off,x0}.json (요청별 TTFT, 보낸 순서).
사용: python3 scripts/agg_metric_half_vs_total_1015.py"""
import json,glob,re,statistics as st,os
print(f'{"모델":8}{"문맥":4}{"동시":4}{"시점":5}{"요청/시점":>9}{"후반절반":>9}{"전체합":>8}{"차":>7}')
for m in ['qwen','llama','mistral']:
  for cx in 'sml':
    for c in [1,4]:
      half=[];tot=[];ns=[]
      for p in sorted(glob.glob(f'results/ttft_{m}_ys_*_{cx}sort_c{c}/summary.json')):
        nm=re.search(r'ys_(\w+?)_[sml]sort',p).group(1); tag=f'{m}_ys_{nm}_{cx}sort_c{c}'
        hs=[];ts=[]
        for r in range(3):
          fo=f'results/rag_ttft_tt{tag}_r{r}off.json'; fx=f'results/rag_ttft_tt{tag}_r{r}x0.json'
          if not (os.path.exists(fo) and os.path.exists(fx)): continue
          off=json.load(open(fo)); x0=json.load(open(fx)); h=len(off)//2
          hs.append((sum(x0[h:])-sum(off[h:]))/sum(off[h:])*100); ts.append((sum(x0)-sum(off))/sum(off)*100)
        if hs: half.append(st.mean(hs)); tot.append(st.mean(ts)); ns.append(len(off))
      if half: print(f'{m:8}{cx:4}{c:<4}{len(half):<5}{st.mean(ns):>9.0f}{st.mean(half):>+8.1f}%{st.mean(tot):>+7.1f}%{st.mean(tot)-st.mean(half):>+6.1f}')
