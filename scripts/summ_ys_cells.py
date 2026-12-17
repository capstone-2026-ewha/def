"""summ_ys_cells.py — 새 워크로드 칸별 속도·품질 요약 (md 기록용). 사용: python scripts/summ_ys_cells.py <모델> <문맥자리 예: l, bmm, lim>"""
import json, os, sys
from math import comb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m, c = sys.argv[1], sys.argv[2]
SN = "django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21".split()
def sign_p(l, g):
    n = l + g; k = min(l, g)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
print('| 시점 | 요청 | 속도 | 재사용률 | 주 집합 n | off→재사용 | 잃음/얻음 | 문맥필요 n | off→재사용 | 잘림 off/재사용 |')
print('|---|---|---|---|---|---|---|---|---|---|')
T = dict(n=0, off=0, x0=0, lost=0, gain=0, cn=0, coff=0, cx0=0, cl=0, cg=0, toff=0, tx0=0); done = 0
for s in SN:
    tag = f'{m}_ys_{s}_{c}sort'
    sp = f'{ROOT}/results/ttft_{tag}_c4/summary.json'; sc = f'{ROOT}/results/score_git/{tag}x0.json'
    if not (os.path.exists(sp) and os.path.exists(sc)): continue
    S = json.load(open(sp)); Q = json.load(open(sc)); a = Q['주_FINAL']; b = Q.get('문맥필요_FINAL', {}); t = Q['잘림']
    d = S['delta_pct']; r = S['reuse_pct']; nreq = sum(1 for _ in open(f"{ROOT}/data/traces/{Q['workload']}"))
    print(f"| {s} | {nreq} | {d:+.1f}% | {r:.1f}% | {a['n']} | {a['off']}→{a['x0']} | {a['lost']}/{a['gain']} | {b.get('n','-')} | {b.get('off','-')}→{b.get('x0','-')} | {t['off']}/{t['x0']} |")
    done += 1
    for k, v in (('n','n'),('off','off'),('x0','x0'),('lost','lost'),('gain','gain')): T[k] += a[v]
    if b: T['cn'] += b['n']; T['coff'] += b['off']; T['cx0'] += b['x0']; T['cl'] += b['lost']; T['cg'] += b['gain']
    T['toff'] += t['off']; T['tx0'] += t['x0']
print(f"| **합계 {done}시점** | | | | {T['n']} | {T['off']}→{T['x0']} ({T['x0']-T['off']:+d}) | {T['lost']}/{T['gain']} (p {sign_p(T['lost'],T['gain']):.3f}) | {T['cn']} | {T['coff']}→{T['cx0']} ({T['cx0']-T['coff']:+d}, p {sign_p(T['cl'],T['cg']):.3f}) | {T['toff']}/{T['tx0']} |")
