"""agg_xver_carry_arms.py — 시점 이어 재기에 선행 팔을 더한 측정(②-b) 집계 (10-17).

chain_xver_carry_1016.sh 를 XC_ARMS="off x0 lego16 ..." XC_TAG=<구분자> 로 돌린 결과를 팔마다 off 와 비교한다.
  이어 재기 값: 같은 체인·같은 반복의 off 대비 (팔 − off)/off, 후반 평균(본표 주지표)과 전체 평균.
  새로 시작 값: 우리 방법(x0)은 본표 summary, 선행 팔은 본표 조건 선행 비교(results/rag_ttft_pr_<모델>_<시점>_<팔>_c4_r*.json)
                를 본표 off 와 비교 — "같은 팔이 코드 변경 상황에서 어떻게 바뀌나".
  주입 토큰은 서버 누적 카운터 차(선행 팔은 ASTKV_FILL_LOG_EVERY=1 이라 정확, x0 는 예전 판이면 50건 단위로 잘렸을 수 있음).
  compile 시간(선행 팔)은 TTFT 에 이미 포함, 따로도 낸다.
사용: envs/vllm/bin/python scripts/agg_xver_carry_arms.py <결과 폴더> <구분자> [모델]
"""
import json, os, re, sys, glob, statistics as st
from collections import defaultdict
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R = RECOSPAN_ROOT
OUT, SUF = sys.argv[1], sys.argv[2]
M = sys.argv[3] if len(sys.argv) > 3 else 'llama'
LAB = re.compile(r'rag_ttft_xc' + re.escape(SUF) + rf'_{M}_([a-z]+)_r(\d+)([a-z0-9]+?)_(\d+)([a-z]+\d+)\.json$')

def halves(v):
    return st.mean(v), st.mean(v[len(v) // 2:])

runs = defaultdict(dict)    # (repo, r, k, snap) -> arm -> (all, back)
inj = defaultdict(list)     # (arm, snap) -> [tok]
comp = defaultdict(list)    # (arm, snap) -> [compile 합]
for p in glob.glob(f'{R}/results/rag_ttft_xc{SUF}_{M}_*.json'):
    g = LAB.search(p)
    if not g:
        continue
    repo, r, arm, k, snap = g.groups()
    runs[(repo, int(r), int(k), snap)][arm] = halves(json.load(open(p)))
    lab = os.path.basename(p)[9:-5]
    ip = f'{OUT}/inj_{lab}.txt'
    if os.path.exists(ip):
        inj[(arm, snap)].append(int(open(ip).read().split()[1]))
    cp = p.replace('rag_ttft_', 'rag_compile_')
    if os.path.exists(cp):
        comp[(arm, snap)].append(sum(json.load(open(cp)).values()))

carry = defaultdict(lambda: defaultdict(list))   # arm -> (snap, k) -> [(d_all, d_back)]
for (repo, r, k, snap), arms in runs.items():
    if 'off' not in arms:
        continue
    oa, ob = arms['off']
    for a, (xa, xb) in arms.items():
        if a != 'off':
            carry[a][(snap, k)].append(((xa - oa) / oa * 100, (xb - ob) / ob * 100))

def fresh(arm, snap):
    sm = f'{R}/results/ttft_{M}_ys_{snap}_msort_c4/summary.json'
    if not os.path.exists(sm):
        return None
    s = json.load(open(sm))
    if arm == 'x0':
        return s['delta_pct']
    v = [st.mean(json.load(open(f))[len(json.load(open(f))) // 2:])
         for f in glob.glob(f'{R}/results/rag_ttft_pr_{M}_{snap}_{arm}_c4_r[0-9].json')]
    return (st.mean(v) - s['off']) / s['off'] * 100 if v else None

arms = sorted(carry, key=lambda a: (a != 'x0', a))
print(f'결과 폴더 {OUT}  구분자 {SUF!r}  모델 {M}  (후반 평균 TTFT 변화 vs 같은 실행 off. 음수 = 빨라짐)')
for a in arms:
    print(f'\n== {a}')
    print(f'{"시점":10s} {"순번":>3s} {"반복":>3s} | {"이어 후반":>9s} {"이어 전체":>9s} | {"새로 시작":>9s} | {"주입":>8s} {"compile":>8s}')
    ch, fr, ck = [], [], []
    for (snap, k), v in sorted(carry[a].items(), key=lambda kv: (kv[0][0].rstrip('0123456789'), kv[0][1])):
        da = st.mean(x for x, _ in v); db = st.mean(y for _, y in v); f = fresh(a, snap)
        ij = st.mean(inj[(a, snap)]) if inj[(a, snap)] else None
        cs = st.mean(comp[(a, snap)]) if comp[(a, snap)] else None
        print(f'{snap:10s} {k:3d} {len(v):3d} | {db:+8.1f}% {da:+8.1f}% | '
              + (f'{f:+8.1f}%' if f is not None else f'{"—":>9s}') + ' | '
              + (f'{ij/1e3:7.0f}k' if ij else f'{"—":>8s}') + ' ' + (f'{cs:7.0f}s' if cs else f'{"—":>8s}')
              + ('  ← 체인 첫 시점(점검)' if k == 0 else ''))
        if k > 0 and f is not None:
            ch.append(db); fr.append(f)
        if k == 0 and f is not None:
            ck.append((db, f))
    if ch:
        print(f'  앞 시점 캐시를 들고 온 {len(ch)}칸: 이어 재기 {st.mean(ch):+.1f}%  /  같은 칸 새로 시작 {st.mean(fr):+.1f}%')
    if ck:
        print(f'  점검(첫 시점 {len(ck)}칸): 이어 재기 {st.mean(x for x, _ in ck):+.1f}%  /  새로 시작 {st.mean(y for _, y in ck):+.1f}%  (비슷해야 정상)')
