"""noise_offoff_1017.py — 같은 조건 off 팔끼리의 정답 뒤집힘(잡음 기준선) 집계 (10-17).

왜: temperature=0 greedy 인데도 off 두 런의 응답이 다르다(django19 텍스트 동일 52/114, 정답 뒤집힘 3).
  재사용 팔의 뒤집힘(off↔x0)을 이 기준선과 나란히 놓기 위해 잰다.
본 측정과 분리: 입력은 results/noise_offoff_1017/texts/<런>/ 의 복사본만 읽고, 출력도 그 폴더에만 쓴다.
  results/score_git/ 에는 쓰지 않는다(score_git.py 의 채점 함수만 가져다 쓴다).

런 (모두 Llama, 순차, 생성상한 1536, off 팔 = 접두캐시 on·커넥터 없음 — DEDUP 은 off 팔에 영향 없음):
  n0025_dedup1  10-17 00:25  sphinx         (컴파일 캐시 비우기 전)
  n0037_dedup0  10-17 00:37  django         (컴파일 캐시 비우기 전)
  a1453_dedup1  10-17 14:53~ django sympy pytest sphinx  (14:53 컴파일 캐시 새로 만듦)
  rest_dedup0   a1453 뒤      sympy pytest sphinx       (a1453 과 같은 컴파일 상태 — 해시 대상 소스를 안 건드린 경우)
쌍: 같은 컴파일 상태 = a1453↔rest / 컴파일 상태 다름 = n0037↔a1453(django), n0025↔a1453·rest(sphinx)

사용: envs/vllm/bin/python scripts/noise_offoff_1017.py   → results/noise_offoff_1017/summary.{json,txt}
"""
import json, os, sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, 'scripts'))
from score_git import load, vercls_path, final_path, count, p2  # noqa: E402

D = f'{R}/results/noise_offoff_1017'
CHAIN = {
    'django': 'django19 django20 django21 django22 django23',
    'sympy': 'sympy17 sympy18 sympy19 sympy20 sympy21 sympy22',
    'pytest': 'pytest19 pytest20 pytest21 pytest22',
    'sphinx': 'sphinx20 sphinx21 sphinx22',
}
SUF = {'n0025_dedup1': '', 'n0037_dedup0': '_dedup0', 'a1453_dedup1': '', 'rest_dedup0': '_dedup0'}
PAIRS = [('a1453_dedup1', 'rest_dedup0', '같은 컴파일'),
         ('n0037_dedup0', 'a1453_dedup1', '컴파일 다름'),
         ('n0025_dedup1', 'a1453_dedup1', '컴파일 다름'),
         ('n0025_dedup1', 'rest_dedup0', '컴파일 다름')]


def text_path(run, repo, k, s):
    return f'{D}/texts/{run}/rag_text_llama_xq{SUF[run]}_{repo}_{k}{s}off.json'


def main():
    rows, lines = [], []
    for ra, rb, kind in PAIRS:
        for repo, ch in CHAIN.items():
            for k, s in enumerate(ch.split()):
                pa, pb = text_path(ra, repo, k, s), text_path(rb, repo, k, s)
                if not (os.path.exists(pa) and os.path.exists(pb)):
                    continue
                ta, tb = json.load(open(pa)), json.load(open(pb))
                wl = f'rag_bugloc_ys_{s}_msortfin_open.jsonl'
                K, g = load(wl)
                V = json.load(open(vercls_path(wl)))
                S = [i for i in g if V.get(K[i]['inst']) != '이미 고쳐짐']   # score_git 주 집합과 같음
                ca, cb, lo, ga = count(K, S, ta, tb, lambda t, x: final_path(t) == x)
                r = {'pair': f'{ra}↔{rb}', 'kind': kind, 'repo': repo, 'step': s, 'n': len(S),
                     'a': ca, 'b': cb, 'lost': lo, 'gain': ga, 'flips': lo + ga, 'p': p2(lo, ga),
                     'text_same': sum(ta.get(i) == tb.get(i) for i in ta), 'text_n': len(ta),
                     'final_same': sum(final_path(ta.get(i)) == final_path(tb.get(i)) for i in ta)}
                rows.append(r)
                lines.append(f"{kind:6s} {r['pair']:28s} {s:9s} n={r['n']:3d}  {ca:3d}→{cb:3d}  "
                             f"뒤집힘 {lo + ga:2d} (맞→틀 {lo} 틀→맞 {ga})  "
                             f"텍스트 동일 {r['text_same']}/{r['text_n']}  FINAL 동일 {r['final_same']}/{r['text_n']}")
    for kind in ('같은 컴파일', '컴파일 다름'):
        R_ = [r for r in rows if r['kind'] == kind]
        if R_:
            n = sum(r['n'] for r in R_); f = sum(r['flips'] for r in R_)
            lines.append(f"[합계 {kind}] 시점쌍 {len(R_)}  주 집합 {n}  뒤집힘 {f} ({100 * f / n:.1f}%)  "
                         f"맞→틀 {sum(r['lost'] for r in R_)} 틀→맞 {sum(r['gain'] for r in R_)}")
    json.dump(rows, open(f'{D}/summary.json', 'w'), ensure_ascii=False, indent=1)
    open(f'{D}/summary.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
