"""agg_xver_carry_quality.py — 코드 변경 실험 정답률(chain_xver_carry_quality_1016.sh) 집계 (10-16).

시점마다 두 줄:
  - 본표 정의(score_git '주_FINAL': 같은 시점 안의 앞 요청에 정답 파일이 나온 문항) — 본표 score_git/<모델>_ys_<시점>_msortx0.json 과 나란히.
  - 전체 문항(FINAL 규칙): 이어 재기에서는 앞 시점 파일도 재사용되므로 '기출'을 같은 시점으로 제한하지 않은 값.
읽기 전에 잘림(FINAL 줄 없음) 수부터 낸다(64토큰 잘림 함정).
검정: 맞→틀 / 틀→맞 양측 부호검정 (score_git 과 같음).
★ 원고: 정답률은 순차(동시-1)로 잼 — 속도(동시-4)와 다름. 본표와 같은 관례.
사용: envs/vllm/bin/python scripts/agg_xver_carry_quality.py [결과 폴더]
"""
import json, os, re, sys, glob
from math import comb
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R = RECOSPAN_ROOT
OUT = sys.argv[1] if len(sys.argv) > 1 else f'{R}/results/xver_carry_q_1016'
SUF = sys.argv[2] if len(sys.argv) > 2 else ''   # 조건 구분자 (예: _dedup0)
FIN = re.compile(r'FINAL:\s*`?([^\s`*]+)`?')
TAG = re.compile(r'rag_text_([a-z0-9]+)_xq' + re.escape(SUF) + r'_([a-z]+)_(\d+)([a-z]+\d+)off\.json$')

def fp(t):
    m = FIN.findall(t or '')
    return m[-1] if m else None

def p2(lo, ga):
    n = lo + ga
    if n == 0:
        return 1.0
    k = min(lo, ga)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

rows = []
for p in sorted(glob.glob(f'{R}/results/rag_text_*_xq{SUF}_*off.json')):
    g = TAG.search(p)
    if not g:
        continue
    m, repo, k, snap = g.groups()
    t = f'{m}_xq{SUF}_{repo}_{k}{snap}'
    px = f'{R}/results/rag_text_{t}x0.json'
    if not os.path.exists(px):
        continue
    A, B = json.load(open(p)), json.load(open(px))
    wl = f'rag_bugloc_ys_{snap}_msortfin_open.jsonl'
    key = f'{R}/results/judge/bugloc_ys_{snap}_msortfin_key.json'
    if not os.path.exists(key):
        key = f'{R}/results/judge/bugloc_ys_{snap}_m_key.json'
    K = json.load(open(key)) if os.path.exists(key) else None
    ids = sorted(set(A) & set(B), key=int)
    row = dict(model=m, repo=repo, k=int(k), snap=snap, n=len(ids),
               trunc_off=sum(1 for i in ids if not fp(A[i])), trunc_x0=sum(1 for i in ids if not fp(B[i])))
    if K:
        ok = lambda T, i: fp(T.get(i)) == K[i]['answer']
        lo = sum(1 for i in ids if i in K and ok(A, i) and not ok(B, i))
        ga = sum(1 for i in ids if i in K and not ok(A, i) and ok(B, i))
        row.update(all_off=sum(ok(A, i) for i in ids if i in K), all_x0=sum(ok(B, i) for i in ids if i in K),
                   all_lost=lo, all_gain=ga, all_p=p2(lo, ga))
    sc = f'{R}/results/score_git/{t}x0.json'
    if os.path.exists(sc):
        s = json.load(open(sc))['주_FINAL']; row.update(main_n=s['n'], main_d=s['d'], main_p=s['p'])
    bs = f'{R}/results/score_git/{m}_ys_{snap}_msortx0.json'
    if os.path.exists(bs):
        s = json.load(open(bs))['주_FINAL']; row.update(base_n=s['n'], base_d=s['d'], base_p=s['p'])
    inj = f'{OUT}/inj_{t}x0.txt'
    if os.path.exists(inj):
        row['inj_tok'] = int(open(inj).read().split()[1])
    rows.append(row)

if not rows:
    print(f'결과 없음 ({OUT})'); sys.exit(0)
rows.sort(key=lambda r: (r['model'], r['repo'], r['k']))
print(f'결과 폴더 {OUT}   ★ 정답률은 순차(동시-1)로 잼')
print('== 잘림(FINAL 줄 없음) — 먼저 볼 것')
for r in rows:
    print(f"  {r['model']:6s} {r['snap']:10s} 응답 {r['n']:4d}  잘림 off {r['trunc_off']:3d} / 재사용 {r['trunc_x0']:3d}")
print('\n== 정답률 (FINAL 규칙). 본표 정의 = 같은 시점 안 기출, 전체 = 모든 문항')
print(f"{'모델':6s} {'시점':10s} {'순번':>3s} | {'이어재기 본표정의':>16s} | {'본표(새로 시작)':>14s} | {'이어재기 전체 문항':>22s}")
for r in rows:
    mn = f"n={r['main_n']:3d} {r['main_d']:+3d} p={r['main_p']:.2f}" if 'main_d' in r else '—'
    bs = f"n={r['base_n']:3d} {r['base_d']:+3d} p={r['base_p']:.2f}" if 'base_d' in r else '—'
    al = (f"off {r['all_off']:3d} → {r['all_x0']:3d} ({r['all_x0']-r['all_off']:+d}, p={r['all_p']:.2f})"
          if 'all_off' in r else '— (키 없음)')
    mark = '  ← 첫 시점(본표와 같은 조건)' if r['k'] == 0 else ''
    print(f"{r['model']:6s} {r['snap']:10s} {r['k']:3d} | {mn:>16s} | {bs:>14s} | {al}{mark}")
print('\n== 모델별 합 (둘째 시점부터 = 앞 시점 캐시를 들고 온 칸)')
for m in sorted({r['model'] for r in rows}):
    rs = [r for r in rows if r['model'] == m and r['k'] > 0 and 'all_off' in r]
    if not rs:
        continue
    lo = sum(r['all_lost'] for r in rs); ga = sum(r['all_gain'] for r in rs)
    n = sum(r['n'] for r in rs); a = sum(r['all_off'] for r in rs); b = sum(r['all_x0'] for r in rs)
    print(f"{m:6s} 칸 {len(rs)}  문항 {n}  전체 문항 off {a} → 재사용 {b} ({(b-a)/n*100:+.1f}%p, 맞→틀 {lo} 틀→맞 {ga}, p={p2(lo, ga):.3f})")
json.dump(rows, open(f'{OUT}/summary.json', 'w'), indent=1, ensure_ascii=False)
print(f'\n저장: {OUT}/summary.json')
