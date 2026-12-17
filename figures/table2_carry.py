"""Table II. 코드 변경 실험 (통파일 m, 14칸·585문항, DEDUP=0 양쪽): 새로 시작(fresh) vs 이어 재기(retained), 6방법 × 2모델.
열: Reused(%) = 캐시에서 주입된 토큰 / 프롬프트 토큰 (14칸 토큰 가중, 3회 평균), ΔTTFT(%) = 후반 절반 평균 변화(14칸 단순 평균), ΔAcc(pp) 전체 문항.
ReCoSpan fresh : results/ttft_<M>_ys_<시점>_msortdd0_c4/summary.json (10-24~25), 정답률 rag_text_<M>_ys_<시점>_msortdd0{off,x0}.json
ReCoSpan·선행 retained : results/rag_ttft_xc_dedup0_prior_<M>_<저장소>_r<r><팔>_<k><시점>.json (같은 체인·같은 반복 off 대비),
                          주입 results/xver_carry_1016_dedup0_prior/inj_*.txt, 정답률 rag_text_<M>_xq_dedup0_prior_<저장소>_<k><시점>{off,팔}.json (10-19)
선행 fresh : 28시점 선행 비교 실행(IV-C)에서 같은 14시점만 — rag_ttft_pr_<M>_<시점>_<팔>_c4_r*.json vs 본표 off, 주입 results/prior_ys_1017/inj_pr_*.txt,
             정답률 rag_text_<M>_pr_<시점>_{off,팔}q.json (10-17~19)
reused_excl_same_request_compile_pct (fresh 선행 팔만): 주입 토큰에서 이 실행에서 compile 해 저장한 청크 토큰(서버 로그 [ASTKV CHUNK] 최종 줄, 축출 0)을 뺀 값 — 앞 요청에서 온 KV 몫의 추정.
주의: 주입 카운터는 선행 팔(ASTKV_FILL_LOG_EVERY=1)은 정확, ReCoSpan(x0) 은 50건 단위 로그라 칸마다 0~49건 과소(§11-7).
"""
import glob, os, re
from common import *

CD = f'{RES}/xver_carry_1016_dedup0_prior'; PR = f'{RES}/prior_ys_1017'
rows = []; cellrows = []; table = {}; comp_missing = []
extra = {}   # (M, 'fresh_dedup1') 등 각주·대조용


def ptok(M, snap):
    return json.load(open(f'{RES}/ttft_{M}_ys_{snap}_msort_c4/summary.json'))['total_prompt_tokens']


for M in ('llama', 'qwen'):
    # ReCoSpan DEDUP=1 fresh (본표, 같은 14칸) — 각주·대조용
    extra[(M, 'fresh_dedup1_ttft')] = st.mean(json.load(open(f'{RES}/ttft_{M}_ys_{s}_msort_c4/summary.json'))['delta_pct'] for _, _, s in CARRY_CELLS)
    # 첫 시점 점검 (k=0): 이어 재기 vs 새로 시작 (x0 는 DEDUP=1 본표, 선행은 28시점 실행)
    for arm in ARM_ORDER:
        for repo, ss in CHAINS.items():
            s = ss[0]
            fs = [f'{RES}/rag_ttft_xc_dedup0_prior_{M}_{repo}_r{r}{arm}_0{s}.json' for r in range(3)]
            fo = [f'{RES}/rag_ttft_xc_dedup0_prior_{M}_{repo}_r{r}off_0{s}.json' for r in range(3)]
            carry0 = st.mean((half_mean(json.load(open(a))) - half_mean(json.load(open(b)))) / half_mean(json.load(open(b))) * 100 for a, b in zip(fs, fo))
            S = json.load(open(f'{RES}/ttft_{M}_ys_{s}_msort_c4/summary.json'))
            if arm == 'x0':
                fresh0 = S['delta_pct']
            else:
                fresh0 = (st.mean(half_mean(json.load(open(f))) for f in sorted(glob.glob(f'{RES}/rag_ttft_pr_{M}_{s}_{arm}_c4_r[0-9].json'))) - S['off']) / S['off'] * 100
            cellrows.append([f'{M}_{arm}_check_{s}', MODEL_NAME[M], ARM_NAME[arm], 'first-snapshot check', s, 0, fresh0, carry0, '', '', '', '', '', ''])
    for arm in ARM_ORDER:
        for cond in ('fresh', 'retained'):
            inj_sum = tok_sum = comp_sum = comp_tok_sum = 0; deltas = []; tot = {}
            for repo, k, s in CARRY_CELLS:
                P = ptok(M, s); tok_sum += P
                if cond == 'fresh' and arm == 'x0':
                    S = json.load(open(f'{RES}/ttft_{M}_ys_{s}_msortdd0_c4/summary.json'))
                    assert S['total_prompt_tokens'] == P
                    inj = st.mean(r['inj_tok'] for r in S['reps']); d = S['delta_pct']
                    sc = pair_score(f'{RES}/rag_text_{M}_ys_{s}_msortdd0off.json', f'{RES}/rag_text_{M}_ys_{s}_msortdd0x0.json', key_file(s, 'msort'))
                elif cond == 'fresh':
                    S = json.load(open(f'{RES}/ttft_{M}_ys_{s}_msort_c4/summary.json'))
                    fs = sorted(glob.glob(f'{RES}/rag_ttft_pr_{M}_{s}_{arm}_c4_r[0-9].json')); assert len(fs) == 3, (M, s, arm)
                    d = (st.mean(half_mean(json.load(open(f))) for f in fs) - S['off']) / S['off'] * 100
                    ij = [int(open(f'{PR}/inj_pr_{M}_{s}_{arm}_c4_r{r}.txt').read().split()[1]) for r in range(3)]
                    inj = st.mean(ij)
                    comp_tok = []
                    for r in range(3):
                        lines = re.findall(r'\[ASTKV CHUNK\] 청크 ([\d,]+)개 ([\d,]+)tok .*?축출 (\d+)', open(f'{PR}/server_pr_{M}_{s}_{arm}_c4_r{r}.log').read())
                        if lines and lines[-1][2] == '0':      # 요약 줄이 없는 로그(예: llama django21 lego0 r2)는 건너뜀
                            comp_tok.append(int(lines[-1][1].replace(',', '')))
                    if not comp_tok:
                        print(f'  [경고] {M} {s} {arm}: 청크 요약 줄 없음 → 보조 열에서 이 칸 제외'); comp_missing.append((M, s, arm))
                    comp_sum += st.mean(comp_tok) if comp_tok else 0; comp_tok_sum += P if comp_tok else 0
                    sc = pair_score(f'{RES}/rag_text_{M}_pr_{s}_offq.json', f'{RES}/rag_text_{M}_pr_{s}_{arm}q.json', key_file(s, 'msort'))
                else:
                    ds, ij = [], []
                    for r in range(3):
                        a = f'{RES}/rag_ttft_xc_dedup0_prior_{M}_{repo}_r{r}{arm}_{k}{s}.json'; b = f'{RES}/rag_ttft_xc_dedup0_prior_{M}_{repo}_r{r}off_{k}{s}.json'
                        xa, oa = half_mean(json.load(open(a))), half_mean(json.load(open(b))); ds.append((xa - oa) / oa * 100)
                        ij.append(int(open(f'{CD}/inj_xc_dedup0_prior_{M}_{repo}_r{r}{arm}_{k}{s}.txt').read().split()[1]))
                    d = st.mean(ds); inj = st.mean(ij)
                    t = f'{RES}/rag_text_{M}_xq_dedup0_prior_{repo}_{k}{s}'
                    sc = pair_score(f'{t}off.json', f'{t}{arm}.json', key_file(s, 'msort'))
                inj_sum += inj; deltas.append(d); add_scores(tot, sc)
                cellrows.append([f'{M}_{arm}_{cond}_{s}', MODEL_NAME[M], ARM_NAME[arm], cond, s, k, '', d, P, inj, 100 * inj / P, sc['n'], sc['off'], sc['x']])
            reused = 100 * inj_sum / tok_sum; d_ttft = st.mean(deltas); d_acc = (tot['x'] - tot['off']) / tot['n'] * 100; p = sign_test_p(tot['lost'], tot['gain'])
            xreq = 100 * (inj_sum * comp_tok_sum / tok_sum - comp_sum) / comp_tok_sum if (cond == 'fresh' and arm != 'x0' and comp_tok_sum) else ''
            table[(M, arm, cond)] = dict(reused=reused, ttft=d_ttft, acc=d_acc, p=p, **tot)
            rows.append([f'{M}_{arm}_{cond}', MODEL_NAME[M], ARM_NAME[arm], cond, len(CARRY_CELLS), tok_sum, inj_sum, reused, xreq, d_ttft, tot['n'], tot['off'], tot['x'], d_acc, tot['lost'], tot['gain'], p, tot['trunc_off'], tot['trunc_x']])
            print(f'{M:6s} {arm:7s} {cond:8s} reused {reused:5.1f}%  TTFT {d_ttft:+6.1f}%  acc {d_acc:+5.1f}pp ({tot["lost"]}/{tot["gain"]}, p={p:.3f})')
    rows.append([f'{M}_x0_fresh_dedup1', MODEL_NAME[M], 'ReCoSpan (DEDUP=1, Table I run)', 'fresh', 14, '', '', '', '', extra[(M, 'fresh_dedup1_ttft')], '', '', '', '', '', '', '', '', ''])
    print(f'{M:6s} x0 fresh DEDUP=1 TTFT {extra[(M, "fresh_dedup1_ttft")]:+.1f}%')

write_csv('table2_carry', ['key', 'model', 'method', 'condition', 'n_cells', 'prompt_tokens', 'injected_tokens', 'reused_pct', 'reused_excl_same_request_compile_pct', 'ttft_change_pct', 'n_questions', 'off_correct', 'arm_correct', 'acc_change_pp', 'lost', 'gain', 'p', 'trunc_off', 'trunc_arm'], rows)
write_csv('table2_carry_cells', ['key', 'model', 'method', 'condition', 'snapshot', 'k', 'fresh_ttft_change_pct_check', 'ttft_change_pct', 'prompt_tokens', 'injected_tokens', 'reused_pct', 'n', 'off_correct', 'arm_correct'], cellrows)

ARM_TEX = dict(ARM_NAME, cb1k='CacheBlend (L1)', cbdev='CacheBlend (all)')   # 단 폭 맞춤용 짧은 이름 (CSV·그림 4 는 긴 이름)
SIZE = r'\footnotesize\setlength{\tabcolsep}{2pt}'   # 폭 맞춤: 3pt 는 0.97pt 넘침, 2pt 는 0 (README 참고)
L = ['% Table II — generated by figures/table2_carry.py; numbers in out/table2_carry.csv. Needs booktabs. L1 = layer-1 key deviation, all = all-layer mean deviation (Section IV-C).',
     '{' + SIZE,
     '\\begin{tabular}{@{}lrrrrrr@{}}', '\\toprule',
     ' & \\multicolumn{2}{c}{Reused (\\%)} & \\multicolumn{2}{c}{$\\Delta$TTFT (\\%)} & \\multicolumn{2}{c}{$\\Delta$Acc. (pp)} \\\\',
     '\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}',
     'Method & fresh & retained & fresh & retained & fresh & retained \\\\']
for M in ('llama', 'qwen'):
    L.append('\\midrule'); L.append(f'\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{MODEL_NAME[M]}}}}} \\\\')
    for arm in ARM_ORDER:
        f, c = table[(M, arm, 'fresh')], table[(M, arm, 'retained')]
        L.append(' & '.join([ARM_TEX[arm], f'{f["reused"]:.1f}', f'{c["reused"]:.1f}', fmt_pct(f['ttft']), fmt_pct(c['ttft']),
                             fmt_pp(f['acc'], f['p'] < 0.05), fmt_pp(c['acc'], c['p'] < 0.05)]) + ' \\\\')
NOTE = ("Fresh: empty cache per snapshot; retained: cache kept across snapshots in date order. "
        "Reused: share of prompt tokens injected from the cache. $\\Delta$ is relative to off. "
        "Prior-method fresh values are from the Section IV-C run. Bold: $p < 0.05$ (two-sided sign test).")
L += ['\\bottomrule', '\\end{tabular}', '\\vspace{2pt}', '\\begin{minipage}{\\columnwidth}\\footnotesize', NOTE, '\\end{minipage}}']
open(f'{OUT}/table2_carry.tex', 'w').write('\n'.join(L) + '\n')
print(f'saved {OUT}/table2_carry.tex')
