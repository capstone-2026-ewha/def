"""build_cb_recomp.py — CacheBlend 오프라인 재계산 구간 만들기 (10-17).

입력: 커넥터 편차 수집(ASTKV_CHUNK_DEV_DIR)이 남긴 조각 파일 <세션>__<cid>__<dst>__<ptr>_<n>.npy, 각 (L, n) fp32
      = 토큰별 제곱 L2(헤드·차원 합) of [이번 요청 문맥으로 계산된 K] − [청크 따로 계산 K, 위치 회전].
출력: <out>/cbrecomp_<라벨>_<변형>.json  {요청번호: [[a, b], ...]}  (rag_serve_probe.py PROBE_RECOMP_FILE)
변형:
  cb1k   1층(0부터 센 1번) K 차이 — CacheBlend 공식 구현(LMCache check_layers=[1], K, 상위 15%)과 같은 기준
  cbdev  모든 층 평균 K 차이 — 참고 행(원 논문보다 좋은 정보로 고름. "상한" 아님)
선택: 요청마다 청크 토큰을 16토큰 칸으로 묶어 칸 평균 점수 상위부터, 고른 칸의 토큰 수가 청크 토큰의 X(기본 15%)
  에 닿을 때까지. 분모 = 청크(주입 대상) 토큰 — LMCache 의 "접두사 캐시에 안 맞은 토큰"과 같은 정의.
  칸 단위인 이유: 토큰 하나씩 재계산 구간으로 넘기면 주입이 수천 조각으로 끊겨 스케줄 라운드가 폭발한다(§6p).
  원 논문은 토큰 단위 — 원고에 명시. 이웃 칸은 자연히 이어지고, --min-gap 을 주면 그보다 가까운 구간을 합친다(기본 0).
보고: 명목 X 옆에 **실제 재계산 비율**(청크 토큰 대비)과 요청당 구간 수를 낸다(재계산 손잡이 눈금 함정).
사용: python scripts/build_cb_recomp.py <dev 폴더> <라벨> [--x 0.15] [--min-gap 0] [--out results/prior_ys_1017]
"""
import argparse, glob, json, os, re, statistics as st
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('dev_dir'); ap.add_argument('label')
ap.add_argument('--x', type=float, default=0.15)
ap.add_argument('--min-gap', type=int, default=0)
ap.add_argument('--layer', type=int, default=1)
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
ap.add_argument('--out', default=RECOSPAN_ROOT + '/results/prior_ys_1017')
a = ap.parse_args()
BS = 16
NAME = re.compile(r'rag(\d+)_.*?__([0-9a-f]+)__(\d+)__(\d+)_(\d+)(?:\.tp(\d+))?\.npy$')

pieces = defaultdict(list)          # (i, cid, dst) -> [(ptr, arr)]
# 10-18: 워커(텐서 병렬 번호)별 파일 .tp<k>.npy 를 더해 전체 KV 헤드의 제곱 L2 합으로. 번호 없는 옛 파일은 한 워커분(헤드 일부)뿐.
acc = defaultdict(dict)             # (i, cid, dst, ptr, n) -> {tp: arr}
for f in glob.glob(os.path.join(a.dev_dir, '*.npy')):
    g = NAME.search(os.path.basename(f))
    if not g:
        continue
    i, cid, dst, ptr, n = int(g[1]), g[2], int(g[3]), int(g[4]), int(g[5])
    tp = g[6] if g[6] is not None else 'old'
    arr = np.load(f)
    assert arr.shape[1] == n, f
    acc[(i, cid, dst, ptr, n)][tp] = arr
ntp = defaultdict(int)
for (i, cid, dst, ptr, n), d in acc.items():
    pieces[(i, cid, dst)].append((ptr, sum(d.values())))
    ntp[tuple(sorted(d))] += 1
print('워커 구성(조각 수):', dict(ntp), '— (\'0\',\'1\') 이면 전체 헤드, (\'old\',) 면 예전 판(헤드 일부)')
if not pieces:
    raise SystemExit(f'조각 파일 없음: {a.dev_dir}')

score = {'cb1k': defaultdict(dict), 'cbdev': defaultdict(dict)}   # 변형 -> i -> {pos: 점수}
for (i, cid, dst), ps in pieces.items():
    ps.sort()
    pos = dst
    for ptr, arr in ps:
        assert ptr == pos, f'조각이 이어지지 않음 rag{i} {cid} dst={dst} ptr={ptr} 기대={pos}'
        L, n = arr.shape
        assert a.layer < L
        s1, sm = arr[a.layer], arr.mean(0)
        for t in range(n):
            score['cb1k'][i][ptr + t] = float(s1[t])
            score['cbdev'][i][ptr + t] = float(sm[t])
        pos += n

def select(sc):
    """칸 평균 상위부터 청크 토큰의 X 에 닿을 때까지 → 정렬·병합 구간, 실제 재계산 토큰 수."""
    cells = defaultdict(list)
    for p, v in sc.items():
        cells[p // BS].append((p, v))
    ranked = sorted(cells.items(), key=lambda kv: -sum(v for _, v in kv[1]) / len(kv[1]))
    total = len(sc); want = a.x * total; got = 0; pick = []
    for c, toks in ranked:
        if got >= want:
            break
        pick.append(c); got += len(toks)
    pick.sort()
    iv = []
    for c in pick:
        lo = min(p for p, _ in cells[c]); hi = max(p for p, _ in cells[c]) + 1
        if iv and lo - iv[-1][1] <= a.min_gap:
            iv[-1][1] = max(iv[-1][1], hi)
        else:
            iv.append([lo, hi])
    chunk_pos = set(sc)
    cov = sum(1 for lo, hi in iv for p in range(lo, hi) if p in chunk_pos)
    return iv, cov, total

os.makedirs(a.out, exist_ok=True)
for var, per in score.items():
    out, fr, nint = {}, [], []
    for i, sc in sorted(per.items()):
        iv, cov, total = select(sc)
        out[str(i)] = iv; fr.append(cov / total); nint.append(len(iv))
    p = os.path.join(a.out, f'cbrecomp_{a.label}_{var}.json')
    json.dump(out, open(p, 'w'))
    print(f'{var:6s} 요청 {len(out):4d}  명목 {a.x*100:.1f}% → 실제 재계산(청크 토큰 대비) 평균 {st.mean(fr)*100:5.2f}% '
          f'[{min(fr)*100:.1f}~{max(fr)*100:.1f}]  구간/요청 평균 {st.mean(nint):.0f} (최대 {max(nint)})  → {p}')
lay = [np.load(f).shape[0] for f in glob.glob(os.path.join(a.dev_dir, '*.npy'))[:1]][0]
print(f'(층 수 {lay}, 1층 = 0부터 센 {a.layer}번. 조각 {sum(len(v) for v in pieces.values())}개, 청크 구간 {len(pieces)}개)')
