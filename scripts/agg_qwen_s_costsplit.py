"""C안 집계 (10-14): Qwen3 s 손해 = 기록 비용 + 주입 쪽 순효과.

off·재사용은 10-13 결과(results/ttft_{M}_ys_<시점>_ssort_c<동시>/summary.json),
기록만은 chain_qwen_s_costsplit_1014.sh 가 잰 results/rag_ttft_cs_{M}_<시점>_s_c<동시>_r<k>rec.json.
값은 모두 후반 절반 평균 TTFT. 변화율은 시점마다 off 대비로 계산한 뒤 28시점 평균.
  기록 비용      = (기록만 − off) / off
  주입 쪽 순효과 = (재사용 − 기록만) / off     (주입·컷 비용 − 아낀 계산)
  합             = (재사용 − off) / off        (10-13 표의 값과 같아야 함)
사용: envs/vllm/bin/python scripts/agg_qwen_s_costsplit.py [동시=1] [모델=qwen]
"""
import json, os, sys, statistics as st

import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
ROOT = RECOSPAN_ROOT
CONC = int(sys.argv[1]) if len(sys.argv) > 1 else 1
M = sys.argv[2] if len(sys.argv) > 2 else 'qwen'
LOG = f'{ROOT}/results/costsplit_1014'
SNAPS = ("django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 "
         "sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 "
         "sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 "
         "pytest19 pytest22 pytest20 pytest21").split()


def half(label):
    p = f'{ROOT}/results/rag_ttft_{label}.json'
    if not os.path.exists(p):
        return None
    v = json.load(open(p))
    return st.mean(v[len(v) // 2:])


def corr(x, y):
    mx, my = st.mean(x), st.mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = sum((a - mx) ** 2 for a in x) ** .5
    sy = sum((b - my) ** 2 for b in y) ** .5
    return sxy / (sx * sy) if sx and sy else float('nan')


# 날짜 차 점검 (10-13 값과 오늘 1회)
print(f'## {M} s 날짜 차 점검 (동시-{CONC})')
for nm in ('django20', 'sympy18'):
    s = json.load(open(f'{ROOT}/results/ttft_{M}_ys_{nm}_ssort_c{CONC}/summary.json'))
    a, b = half(f'cs_{M}_{nm}_s_c{CONC}_chkoff'), half(f'cs_{M}_{nm}_s_c{CONC}_chkx0')
    if a is None or b is None:
        print(f'  {nm}: (점검 팔 없음)')
        continue
    print(f'  {nm}: 10-13 off {s["off"]:.3f}s 재사용 {s["x0"]:.3f}s ({s["delta_pct"]:+.1f}%)  |  '
          f'오늘 off {a:.3f}s 재사용 {b:.3f}s ({(b - a) / a * 100:+.1f}%)  '
          f'off 차 {(a - s["off"]) / s["off"] * 100:+.1f}%')

rows, miss = [], []
for nm in SNAPS:
    sp = f'{ROOT}/results/ttft_{M}_ys_{nm}_ssort_c{CONC}/summary.json'
    if not os.path.exists(sp):
        miss.append(nm)
        continue
    s = json.load(open(sp))
    recs, injbad = [], 0
    for r in range(3):
        lab = f'cs_{M}_{nm}_s_c{CONC}_r{r}rec'
        v = half(lab)
        if v is not None:
            recs.append(v)
        ip = f'{LOG}/inj_{lab}.txt'
        if os.path.exists(ip) and int(open(ip).read().split()[0]) != 0:
            injbad += 1
    if not recs:
        miss.append(nm)
        continue
    off, x0, rec = s['off'], s['x0'], st.mean(recs)
    rows.append(dict(nm=nm, off=off, rec=rec, x0=x0, n_rec=len(recs), injbad=injbad,
                     reuse=s['reuse_pct'], rec_pct=(rec - off) / off * 100,
                     inj_pct=(x0 - rec) / off * 100, tot_pct=(x0 - off) / off * 100,
                     rec_sd=st.pstdev([(v - off) / off * 100 for v in recs]) if len(recs) > 1 else 0.0))

print(f'\n## 시점별 (동시-{CONC}, 후반 절반 평균 TTFT)')
print(f'{"시점":<14}{"off":>8}{"기록만":>9}{"재사용":>9}{"기록비용":>9}{"주입순효과":>11}{"합":>8}{"재사용률":>9}{"반복":>5}')
for x in rows:
    flag = '  ❌주입≠0' if x['injbad'] else ''
    print(f'{x["nm"]:<14}{x["off"]:>7.3f}s{x["rec"]:>8.3f}s{x["x0"]:>8.3f}s'
          f'{x["rec_pct"]:>+8.1f}%{x["inj_pct"]:>+10.1f}%{x["tot_pct"]:>+7.1f}%'
          f'{x["reuse"]:>8.1f}%{x["n_rec"]:>5}{flag}')

if rows:
    m = lambda k: st.mean(x[k] for x in rows)
    print(f'\n## {len(rows)}시점 평균 (빠진 시점: {", ".join(miss) or "없음"})')
    print(f'  기록 비용       {m("rec_pct"):+.1f}%   (기록만 − off)')
    print(f'  주입 쪽 순효과  {m("inj_pct"):+.1f}%   (재사용 − 기록만: 주입·컷 비용 − 아낀 계산)')
    print(f'  합              {m("tot_pct"):+.1f}%   (10-13 표 값과 같아야 함)')
    print(f'  재사용률 평균   {m("reuse"):.1f}%')
    print(f'  기록만 반복 SD 평균 {m("rec_sd"):.1f}%p')
    print(f'\n  재사용률과의 상관(시점 {len(rows)}개): 기록 비용 r={corr([x["reuse"] for x in rows], [x["rec_pct"] for x in rows]):+.2f}, '
          f'주입 순효과 r={corr([x["reuse"] for x in rows], [x["inj_pct"] for x in rows]):+.2f}')
    json.dump({'conc': CONC, 'rows': rows, 'missing': miss}, open(f'{LOG}/summary_{M}_c{CONC}.json', 'w'), indent=1)
    print(f'  저장: results/costsplit_1014/summary_{M}_c{CONC}.json')
