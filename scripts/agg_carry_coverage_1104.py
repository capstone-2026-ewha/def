"""agg_carry_coverage.py (11-04, CPU 전용) — 이어 재기(DEDUP=0, 7팔 같은 실행 _prior) vs 새로 시작(DEDUP=0, §11-10)의
주입 토큰·재사용률·후반 절반 TTFT 변화를 모델·시점별로 나란히 놓는다.
왜: 이어 재기 이득이 Llama +6.2%p, Qwen3 +0.4%p 로 갈리는 원인 — 주입량이 안 늘었는지, 늘었는데 TTFT 만 안 줄었는지.
주의: 주입 토큰은 서버 누적 카운터(50건 단위 flush)라 ≤49건 분 과소 가능(§11-7). 큰 시점에서만 믿을 것.
사용: envs/vllm/bin/python scripts/agg_carry_coverage_1104.py [llama|qwen|all]
"""
import json, glob, os, re, sys, statistics as st
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R = RECOSPAN_ROOT
MODELS = ['llama', 'qwen'] if len(sys.argv) < 2 or sys.argv[1] == 'all' else [sys.argv[1]]
CHAINS = {'django': ['django19', 'django20', 'django21', 'django22', 'django23'],
          'sympy': ['sympy17', 'sympy18', 'sympy19', 'sympy20', 'sympy21', 'sympy22'],
          'pytest': ['pytest19', 'pytest20', 'pytest21', 'pytest22'],
          'sphinx': ['sphinx20', 'sphinx21', 'sphinx22']}
CD = f'{R}/results/xver_carry_1016_dedup0_prior'

def half(v): return st.mean(v[len(v) // 2:])

for m in MODELS:
    print(f'\n===== {m}  (이어 재기 = xc_dedup0_prior 7팔 실행, 새로 시작 = msortdd0 §11-10; 후반 절반 TTFT, 음수=빨라짐)')
    print(f'{"시점":10s} {"k":>2s} {"프롬프트tok":>11s} | {"새로 주입":>9s} {"재사용%":>7s} {"TTFT":>7s} | {"이어 주입":>9s} {"재사용%":>7s} {"TTFT":>7s} | {"주입 변화":>8s} {"TTFT 변화":>9s}')
    rows = []
    for repo, snaps in CHAINS.items():
        for k, snap in enumerate(snaps):
            fs = f'{R}/results/ttft_{m}_ys_{snap}_msortdd0_c4/summary.json'
            if not os.path.exists(fs):
                continue
            S = json.load(open(fs)); P = S['total_prompt_tokens']
            f_inj = st.mean(r['inj_tok'] for r in S['reps']); f_d = S['delta_pct']
            c_inj, c_d = [], []
            for r in range(3):
                ip = f'{CD}/inj_xc_dedup0_prior_{m}_{repo}_r{r}x0_{k}{snap}.txt'
                if os.path.exists(ip):
                    c_inj.append(int(open(ip).read().split()[1]))
                tx = f'{R}/results/rag_ttft_xc_dedup0_prior_{m}_{repo}_r{r}x0_{k}{snap}.json'
                to = f'{R}/results/rag_ttft_xc_dedup0_prior_{m}_{repo}_r{r}off_{k}{snap}.json'
                if os.path.exists(tx) and os.path.exists(to):
                    x, o = half(json.load(open(tx))), half(json.load(open(to)))
                    c_d.append((x - o) / o * 100)
            if not c_inj or not c_d:
                print(f'{snap:10s} {k:2d} {P:11,d} | {f_inj/1e3:8.0f}k {f_inj/P*100:6.1f}% {f_d:+6.1f}% | {"—":>9s} (이어 재기 파일 없음)')
                continue
            ci, cd = st.mean(c_inj), st.mean(c_d)
            tag = '  ← 체인 첫 시점(캐시 없음, 점검)' if k == 0 else ''
            print(f'{snap:10s} {k:2d} {P:11,d} | {f_inj/1e3:8.0f}k {f_inj/P*100:6.1f}% {f_d:+6.1f}% | {ci/1e3:8.0f}k {ci/P*100:6.1f}% {cd:+6.1f}% | {(ci-f_inj)/f_inj*100:+7.1f}% {cd-f_d:+8.1f}%p{tag}')
            if k > 0:
                rows.append((snap, P, f_inj, f_d, ci, cd))
    if rows:
        TP = sum(r[1] for r in rows)
        fi = sum(r[2] for r in rows) / TP * 100; ci = sum(r[4] for r in rows) / TP * 100
        print(f'  앞 시점 캐시를 들고 온 {len(rows)}칸: 토큰 가중 재사용률 새로 {fi:.1f}% → 이어 {ci:.1f}% ({ci-fi:+.1f}%p);  '
              f'TTFT 단순 평균 새로 {st.mean(r[3] for r in rows):+.1f}% → 이어 {st.mean(r[5] for r in rows):+.1f}%')
        big = [r for r in rows if r[1] >= 1_500_000]
        if big:
            TPb = sum(r[1] for r in big)
            print(f'  큰 시점(프롬프트 ≥150만 tok, 잘림 영향 작음) {len(big)}칸: 재사용률 새로 {sum(r[2] for r in big)/TPb*100:.1f}% → 이어 {sum(r[4] for r in big)/TPb*100:.1f}%;  '
                  f'TTFT 새로 {st.mean(r[3] for r in big):+.1f}% → 이어 {st.mean(r[5] for r in big):+.1f}%')
