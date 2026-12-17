"""cb_halfhead_overlap.py — CacheBlend 구간: 헤드 절반(10-17 판) vs 전체 헤드(10-18 재수집) 겹침 (10-18).

10-17 판 Llama 편차는 텐서 병렬 두 워커가 같은 파일명으로 저장해 KV 헤드 절반으로만 계산됐다(handoff §19-1).
같은 시점의 두 구간 파일에서 재계산 토큰 집합의 겹침을 센다.
  겹침 = |A∩B| / |B| (B = 전체 헤드). 높으면(예: ≥ 80%) 기존 측정을 "헤드 절반 기준" 주석으로 쓰고, 낮으면 다시 잰다.
사용: python scripts/cb_halfhead_overlap.py <예전 폴더> <새 폴더> [모델]
"""
import json, os, sys, glob, statistics as st
old_dir, new_dir = sys.argv[1], sys.argv[2]
M = sys.argv[3] if len(sys.argv) > 3 else 'llama'

def toks(iv):
    return {p for a, b in iv for p in range(a, b)}

for var in ('cb1k', 'cbdev'):
    rows = []
    for f in sorted(glob.glob(f'{new_dir}/cbrecomp_{M}_*_{var}.json')):
        snap = os.path.basename(f)[len(f'cbrecomp_{M}_'):-len(f'_{var}.json')]
        o = f'{old_dir}/cbrecomp_{M}_{snap}_{var}.json'
        if not os.path.exists(o):
            continue
        A, B = json.load(open(o)), json.load(open(f))
        inter = tot = 0
        for i in B:
            a, b = toks(A.get(i, [])), toks(B[i])
            inter += len(a & b); tot += len(b)
        rows.append((snap, inter / max(1, tot)))
    if rows:
        print(f'{var}: 시점 {len(rows)}  겹침 평균 {st.mean(r for _, r in rows) * 100:.1f}%  [최소 {min(r for _, r in rows) * 100:.1f}% {min(rows, key=lambda x: x[1])[0]}]')
        for s, r in rows:
            print(f'   {s:14s} {r * 100:5.1f}%')
