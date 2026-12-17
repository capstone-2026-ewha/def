"""agg_prior_ys.py — 선행 방법 비교(본표 조건, chain_prior_ys_1017.sh) 집계 (10-17).

속도: 팔마다 시점별 TTFT 후반 평균(3회 평균)을 본표 off 와 비교 → (팔 − off)/off. 같은 줄에 본표 우리 방법 delta.
  compile 시간은 TTFT 에 이미 포함(지연 방식). 따로 합계도 낸다(준비 비용).
  실제 주입 토큰(서버 카운터)도 같이 — 명목 설정이 아니라 실제 양을 옆에 둔다.
정답률: score_git 결과의 주_FINAL (off 는 본표 off 와 같은 응답 파일) — 본표 우리 방법 값과 나란히. 잘림 수 먼저.
사용: envs/vllm/bin/python scripts/agg_prior_ys.py [모델]
"""
import json, os, sys, glob, re, statistics as st
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R = RECOSPAN_ROOT
M = sys.argv[1] if len(sys.argv) > 1 else 'llama'
OUT = f'{R}/results/prior_ys_1017'

def back(p):
    v = json.load(open(p)); return st.mean(v[len(v) // 2:])

sp = {}   # (arm, snap) -> [후반]
cp = {}   # (arm, snap) -> [compile 합]
for p in glob.glob(f'{R}/results/rag_ttft_pr_{M}_*_c4_r[0-9].json'):
    g = re.search(rf'rag_ttft_pr_{M}_([a-z]+\d+)_([a-z0-9]+)_c4_r\d\.json$', p)
    if not g:
        continue
    snap, arm = g.groups()
    sp.setdefault((arm, snap), []).append(back(p))
    c = p.replace('rag_ttft_', 'rag_compile_')
    if os.path.exists(c):
        cp.setdefault((arm, snap), []).append(sum(json.load(open(c)).values()))

arms = sorted({a for a, _ in sp})
if arms:
    print(f'== 속도 ({M}, 동시-4, 후반 평균 TTFT 변화 vs 본표 off. compile 포함)')
    print(f'{"시점":12s} {"본표 우리":>9s} ' + ' '.join(f'{a:>16s}' for a in arms))
    tot = {a: [] for a in arms}; ours = []
    for snap in sorted({s for _, s in sp}):
        sm = f'{R}/results/ttft_{M}_ys_{snap}_msort_c4/summary.json'
        if not os.path.exists(sm):
            continue
        s = json.load(open(sm)); off = s['off']
        line = f'{snap:12s} {s["delta_pct"]:+8.1f}% '
        ours.append(s['delta_pct'])
        for a in arms:
            v = sp.get((a, snap))
            if v:
                d = (st.mean(v) - off) / off * 100; tot[a].append(d)
                cs = st.mean(cp[(a, snap)]) if (a, snap) in cp else 0
                line += f'{d:+8.1f}% (c{cs:5.0f}s)'
            else:
                line += f'{"—":>16s}'
        print(line)
    print(f'{"평균":12s} {st.mean(ours):+8.1f}% ' + ' '.join(
        f'{st.mean(tot[a]):+8.1f}% n={len(tot[a]):2d}  ' if tot[a] else f'{"—":>16s}' for a in arms))
    print('  (c = 그 팔의 compile 시간 합, 3회 평균. TTFT 에 이미 들어 있음)')
    for a in arms:
        inj = [int(open(f).read().split()[1]) for f in glob.glob(f'{OUT}/inj_pr_{M}_*_{a}_c4_r*.txt')]
        if inj:
            print(f'  {a}: 주입 토큰 평균 {st.mean(inj)/1e3:.0f}k / 실행 {len(inj)}회')
    for f in sorted(glob.glob(f'{R}/results/rag_ttft_pr_{M}_*_off_c4_rchk.json')):
        snap = re.search(rf'pr_{M}_([a-z]+\d+)_off', f).group(1)
        b = json.load(open(f'{R}/results/ttft_{M}_ys_{snap}_msort_c4/summary.json'))['off']
        print(f'  [날짜 차 점검] {snap} off 본표 {b:.3f}s / 다시 잼 {back(f):.3f}s  ({(back(f)-b)/b*100:+.1f}%)')

qs = sorted(glob.glob(f'{R}/results/score_git/{M}_pr_*q.json'))
if qs:
    print(f'\n== 정답률 ({M}, 순차, 주 집합 FINAL. 잘림 먼저)')
    rows = {}
    for f in qs:
        g = re.search(rf'{M}_pr_([a-z]+\d+)_([a-z0-9]+)q\.json$', f)
        snap, arm = g.groups()
        rows.setdefault(snap, {})[arm] = json.load(open(f))
    arms_q = sorted({a for v in rows.values() for a in v})
    agg = {a: [0, 0, 0, 0] for a in arms_q + ['ours']}   # off 맞음, 팔 맞음, 맞→틀, 틀→맞
    for snap in sorted(rows):
        base = f'{R}/results/score_git/{M}_ys_{snap}_msortx0.json'
        line = f'{snap:12s}'
        if os.path.exists(base):
            b = json.load(open(base))['주_FINAL']; o = agg['ours']
            o[0] += b['off']; o[1] += b['x0']; o[2] += b['lost']; o[3] += b['gain']
            line += f' 우리 {b["d"]:+3d}'
        for a in arms_q:
            r = rows[snap].get(a)
            if r:
                x = r['주_FINAL']; t = r['잘림']; g_ = agg[a]
                g_[0] += x['off']; g_[1] += x['x0']; g_[2] += x['lost']; g_[3] += x['gain']
                line += f' | {a} {x["d"]:+3d} (잘림 {t["x0"]})'
        print(line)
    from math import comb
    def p2(lo, ga):
        n = lo + ga
        return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(lo, ga) + 1)) / 2 ** n)
    for a, (o, x, lo, ga) in agg.items():
        if o or x:
            print(f'  {a:8s} off {o} → {x} ({x - o:+d}, 맞→틀 {lo} 틀→맞 {ga}, p={p2(lo, ga):.3f})')
