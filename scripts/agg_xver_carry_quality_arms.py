"""agg_xver_carry_quality_arms.py — 시점 이어 재기 정답률, 선행 팔 포함(②-b) 집계 (10-17).

팔마다 같은 실행의 off 와 짝지어(같은 컴파일 캐시 → 잡음 없음, handoff §16-1) 전체 문항 FINAL 정답 수를 센다.
  잘림(FINAL 줄 없음) 수를 먼저 낸다(64토큰 잘림 함정).
  "앞 시점 캐시를 들고 온 칸"(체인 둘째 시점부터) 합계와 맞→틀 / 틀→맞, 양측 부호검정.
  ★ 정답률은 순차(동시-1)로 잼 — 원고에 명시.
사용: envs/vllm/bin/python scripts/agg_xver_carry_quality_arms.py <결과 폴더> <구분자> [모델]
"""
import json, os, re, sys, glob
from math import comb
from collections import defaultdict
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R = RECOSPAN_ROOT
OUT, SUF = sys.argv[1], sys.argv[2]
M = sys.argv[3] if len(sys.argv) > 3 else 'llama'
FIN = re.compile(r'FINAL:\s*`?([^\s`*]+)`?')
fp = lambda t: (FIN.findall(t or '') or [None])[-1]
TAG = re.compile(rf'rag_text_{M}_xq' + re.escape(SUF) + r'_([a-z]+)_(\d+)([a-z]+\d+)off\.json$')

def p2(lo, ga):
    n = lo + ga
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(lo, ga) + 1)) / 2 ** n)

rows = defaultdict(dict)    # arm -> (repo, k, snap) -> dict
for p in sorted(glob.glob(f'{R}/results/rag_text_{M}_xq{SUF}_*off.json')):
    g = TAG.search(p)
    if not g:
        continue
    repo, k, snap = g.groups(); k = int(k)
    t = f'{M}_xq{SUF}_{repo}_{k}{snap}'
    A = json.load(open(p))
    key = f'{R}/results/judge/bugloc_ys_{snap}_msortfin_key.json'
    K = json.load(open(key))
    for q in glob.glob(f'{R}/results/rag_text_{t}*.json'):
        arm = q[len(f'{R}/results/rag_text_{t}'):-5]
        if arm == 'off':
            continue
        B = json.load(open(q))
        ids = [i for i in K if i in A and i in B]
        ok = lambda T, i: fp(T.get(i)) == K[i]['answer']
        rows[arm][(repo, k, snap)] = dict(
            n=len(ids), off=sum(ok(A, i) for i in ids), x=sum(ok(B, i) for i in ids),
            lo=sum(1 for i in ids if ok(A, i) and not ok(B, i)), ga=sum(1 for i in ids if not ok(A, i) and ok(B, i)),
            tr_off=sum(1 for i in ids if not fp(A.get(i))), tr_x=sum(1 for i in ids if not fp(B.get(i))))

if not rows:
    print(f'결과 없음 ({OUT}, 구분자 {SUF!r})'); sys.exit(0)
print(f'결과 폴더 {OUT}  구분자 {SUF!r}  모델 {M}   ★ 정답률은 순차(동시-1)')
summary = {}
for arm in sorted(rows, key=lambda a: (a != 'x0', a)):
    print(f'\n== {arm}  (같은 실행 off 와 짝, 전체 문항 FINAL)')
    tot = [0, 0, 0, 0, 0]; trs = [0, 0]
    for (repo, k, snap), r in sorted(rows[arm].items()):
        print(f'  {snap:10s} {k} | n={r["n"]:3d} off {r["off"]:3d} → {r["x"]:3d} ({r["x"] - r["off"]:+d}) 맞→틀 {r["lo"]} 틀→맞 {r["ga"]} '
              f'| 잘림 off {r["tr_off"]} / 팔 {r["tr_x"]}' + ('  ← 첫 시점' if k == 0 else ''))
        if k > 0:
            for j, f in enumerate(('n', 'off', 'x', 'lo', 'ga')):
                tot[j] += r[f]
            trs[0] += r['tr_off']; trs[1] += r['tr_x']
    n, o, x, lo, ga = tot
    if n:
        print(f'  앞 시점 캐시를 들고 온 칸 합: 문항 {n}  off {o} → {x} ({(x - o) / n * 100:+.1f}%p, 맞→틀 {lo} 틀→맞 {ga}, p={p2(lo, ga):.3f})  잘림 off {trs[0]} / 팔 {trs[1]}')
        summary[arm] = dict(n=n, off=o, x=x, lost=lo, gain=ga, p=p2(lo, ga))
# 10-19: 모델별 파일 — 같은 폴더에 Llama·Qwen 이 함께 있어 덮어썼다. llama 는 예전 이름 유지
SA = f'{OUT}/summary_arms.json' if M == 'llama' else f'{OUT}/summary_arms_{M}.json'
json.dump(summary, open(SA, 'w'), indent=1, ensure_ascii=False)
print(f'\n저장: {SA}')
