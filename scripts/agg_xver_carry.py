"""agg_xver_carry.py — 코드 변경 실험(chain_xver_carry_1016.sh) 집계 (10-16).

시점마다: 이어 재기 (x0 − off)/off  vs  본표(시점마다 새로 시작) 같은 시점 delta_pct.
  - 주지표 = 본표와 같은 후반 절반 평균. 이어 재기 효과는 시점 시작부에 크므로 전체 평균도 같이.
  - 주입 토큰: 이어 재기 시점별(서버 누적 카운터 차) vs 본표 r0x0.
  - 체인 첫 시점은 본표와 같은 조건 → 차이가 반복 편차 수준이어야 한다(점검).
사용: envs/vllm/bin/python scripts/agg_xver_carry.py [결과 폴더]
"""
import json, os, re, sys, glob, statistics as st
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R = RECOSPAN_ROOT
OUT = sys.argv[1] if len(sys.argv) > 1 else f'{R}/results/xver_carry_1016'
SUF = sys.argv[2] if len(sys.argv) > 2 else ''   # 조건 구분자 (예: _dedup0). 본 조건은 빈 문자열
LAB = re.compile(r'rag_ttft_xc' + re.escape(SUF) + r'_([a-z0-9]+)_([a-z]+)_r(\d+)(off|x0)_(\d+)([a-z]+\d+)\.json$')

def halves(v):
    h = len(v) // 2
    return st.mean(v), st.mean(v[h:])

cells = {}   # (m, repo, k, snap) -> {'off': [(all, back)], 'x0': [...], 'inj': [tok]}
for p in glob.glob(f'{R}/results/rag_ttft_xc{SUF}_*.json'):
    g = LAB.search(p)
    if not g:
        continue
    m, repo, r, arm, k, snap = g.groups()
    c = cells.setdefault((m, repo, int(k), snap), {'off': [], 'x0': [], 'inj': []})
    c[arm].append(halves(json.load(open(p))))
    if arm == 'x0':
        ip = f'{OUT}/inj_{os.path.basename(p)[9:-5]}.txt'
        if os.path.exists(ip):
            c['inj'].append(int(open(ip).read().split()[1]))

def base(m, snap):
    p = f'{R}/results/ttft_{m}_ys_{snap}_msort_c4/summary.json'
    if not os.path.exists(p):
        return None, None
    s = json.load(open(p))
    ip = f'{R}/results/ttft_{m}_ys_{snap}_msort_c4/inj_tt{m}_ys_{snap}_msort_c4_r0x0.txt'
    inj = int(open(ip).read().split()[1]) if os.path.exists(ip) else None
    return s['delta_pct'], inj

rows = []
for (m, repo, k, snap), c in sorted(cells.items()):
    if not c['off'] or not c['x0']:
        continue
    off_a = st.mean(a for a, _ in c['off']); off_b = st.mean(b for _, b in c['off'])
    x_a = st.mean(a for a, _ in c['x0']);    x_b = st.mean(b for _, b in c['x0'])
    d_all = (x_a - off_a) / off_a * 100; d_back = (x_b - off_b) / off_b * 100
    b_delta, b_inj = base(m, snap)
    inj = st.mean(c['inj']) if c['inj'] else None
    rows.append(dict(model=m, repo=repo, k=k, snap=snap, n_rep=min(len(c['off']), len(c['x0'])),
                     carry_back=d_back, carry_all=d_all, fresh_back=b_delta,
                     inj_carry=inj, inj_fresh=b_inj))

print(f'결과 폴더 {OUT}')
print(f'{"모델":6s} {"시점":10s} {"순번":>3s} {"반복":>3s} | {"이어재기 후반":>11s} {"이어재기 전체":>11s} | {"본표 후반":>9s} | {"주입 이어":>10s} {"주입 본표":>10s}')
for r in rows:
    fb = f'{r["fresh_back"]:+8.1f}%' if r['fresh_back'] is not None else '      — '
    ic = f'{r["inj_carry"]/1e3:8.0f}k' if r['inj_carry'] is not None else '      — '
    ifr = f'{r["inj_fresh"]/1e3:8.0f}k' if r['inj_fresh'] is not None else '      — '
    mark = '  ← 체인 첫 시점(본표와 같은 조건, 점검)' if r['k'] == 0 else ''
    print(f'{r["model"]:6s} {r["snap"]:10s} {r["k"]:3d} {r["n_rep"]:3d} | {r["carry_back"]:+10.1f}% {r["carry_all"]:+10.1f}% | {fb} | {ic} {ifr}{mark}')

print('\n== 모델별 평균 (체인 둘째 시점부터 = 앞 시점 캐시를 들고 온 칸만)')
for m in sorted({r['model'] for r in rows}):
    rs = [r for r in rows if r['model'] == m and r['k'] > 0 and r['fresh_back'] is not None]
    if not rs:
        continue
    print(f'{m:6s} 칸 {len(rs):2d}  이어재기 후반 {st.mean(r["carry_back"] for r in rs):+6.1f}%  전체 {st.mean(r["carry_all"] for r in rs):+6.1f}%  '
          f'| 본표 후반 {st.mean(r["fresh_back"] for r in rs):+6.1f}%  '
          f'| 주입 이어/본표 {sum(r["inj_carry"] or 0 for r in rs)/max(1, sum(r["inj_fresh"] or 0 for r in rs)):.2f}배')
    r0 = [r for r in rows if r['model'] == m and r['k'] == 0 and r['fresh_back'] is not None]
    if r0:
        print(f'       점검(체인 첫 시점 {len(r0)}칸): 이어재기 후반 {st.mean(r["carry_back"] for r in r0):+6.1f}%  본표 {st.mean(r["fresh_back"] for r in r0):+6.1f}%  (비슷해야 정상)')
json.dump(rows, open(f'{OUT}/summary.json', 'w'), indent=1, ensure_ascii=False)
print(f'\n저장: {OUT}/summary.json')
