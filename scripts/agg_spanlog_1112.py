"""agg_spanlog_1112.py — results/spanlog_1112/ 의 SPANLOG·RSS 집계 (CPU). 사용: envs/vllm/bin/python scripts/agg_spanlog_1112.py [json 출력 경로]
1번: 요청당 구간 수·구간 길이·스케줄 스텝(rec = 재사용 없음, x0 = 재사용), 소스 오프셋 정렬, 조회 시간
3번: 주입 토큰 가운데 소스 요청이 아직 끝나지 않은(프리필 중인) 몫
4번: 재사용 팔 동안 vLLM 프로세스 RSS (합계·단일 프로세스 최대)"""
import json, glob, os, re, sys, statistics as st, collections
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
D = RECOSPAN_ROOT + '/results/spanlog_1112'
def load(p): return [json.loads(l) for l in open(p) if l.strip().startswith('{')]
cells = {}
for p in sorted(glob.glob(f'{D}/spanlog_sl_*_x0.jsonl')):
    g = re.search(r'spanlog_sl_([a-z]+)_([a-z]+\d+)_([sml])_x0\.jsonl$', p)
    if not g: continue
    m, snap, sz = g.groups(); pr = p.replace('_x0.jsonl', '_rec.jsonl')
    if not os.path.exists(pr) or os.path.getsize(p) == 0: continue
    X, Rr = load(p), load(pr)
    def steps(E):
        c = collections.Counter()
        for e in E:
            if e['ev'] == 'step':
                for r in e['sched']: c[r] += 1
        return c
    sx, sr = steps(X), steps(Rr)
    arr = {e['rid']: e for e in X if e['ev'] == 'arrive'}; fin = {e['rid']: e for e in X if e['ev'] == 'fin'}
    sk2rid = {e['skey']: e['rid'] for e in arr.values()}
    cl = [e for e in X if e['ev'] == 'claim']
    spans = collections.Counter(e['rid'] for e in cl)
    tok = sum(e['n'] for e in cl); conc_tok = 0; conc_n = 0; unal = 0
    for e in cl:
        sk, sp, n = e['src'][0]; srid = sk2rid.get(sk)
        if srid is not None and (srid not in fin or fin[srid]['t'] > e['t']): conc_tok += e['n']; conc_n += 1
        unal += (sp % 16 != 0)
    rss = [l.split() for l in open(f'{D}/rss_sl_{m}_{snap}_{sz}_x0.log')] if os.path.exists(f'{D}/rss_sl_{m}_{snap}_{sz}_x0.log') else []
    # 표본기는 서버 기동 전에 시작하므로 앞 팔 서버가 내려가는 동안의 값이 섞인다 → 첫 요청 도착 이후 표본만 쓴다. 시작 직후 값은 미러가 빈 상태의 기준선.
    t0 = min(a['t'] for a in arr.values()); rss = [x for x in rss if int(x[0]) >= t0]
    rss_base = int(rss[0][1]) / 2**20 if rss else 0
    ptok = sum(a['n_prompt'] for a in arr.values()); pfx = sum(a['pfx'] for a in arr.values())
    cells[(m, sz, snap)] = dict(n_req=len(arr), prompt_tok=ptok, pfx_tok=pfx, inj_tok=tok, n_span=len(cl),
        spans_per_req=[spans.get(r, 0) for r in arr], span_lens=[e['n'] for e in cl], steps_x0=[sx.get(r, 0) for r in arr],
        steps_rec=list(sr.values()), conc_tok=conc_tok, conc_n=conc_n, unaligned=unal,
        look_ms=[1000 * (fin[r]['look_s'] + fin[r]['cut_s']) for r in fin], engine_steps_x0=sum(1 for e in X if e['ev'] == 'step'), engine_steps_rec=sum(1 for e in Rr if e['ev'] == 'step'),
        rss_tot_gib=max((int(x[1]) for x in rss), default=0) / 2**20, rss_one_gib=max((int(x[2]) for x in rss), default=0) / 2**20,
        rss_base_gib=rss_base, stored_est=min(800000, ptok - pfx - tok))
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float('nan')
out = {}
print('모델 길이 시점 | 재사용% | 구간/요청 중앙 평균 | 구간 길이 중앙 평균 | 스텝/요청 rec→x0 (평균) | 소스 비정렬% | 조회 ms/요청 중앙 | 동시 소스 몫%(토큰) | RSS 합 최대 GiB (단일 최대)')
for m in ('qwen', 'llama'):
    for sz in 'sml':
        C = [v for k, v in cells.items() if k[0] == m and k[1] == sz]
        if not C: continue
        cat = lambda key: [x for c in C for x in c[key]]
        inj = sum(c['inj_tok'] for c in C); pt = sum(c['prompt_tok'] for c in C)
        r = dict(snaps=len(C), requests=sum(c['n_req'] for c in C), reused_pct=100 * inj / pt, prefix_pct=100 * sum(c['pfx_tok'] for c in C) / pt,
                 spans_per_req_median=st.median(cat('spans_per_req')), spans_per_req_mean=st.mean(cat('spans_per_req')),
                 span_len_median=st.median(cat('span_lens')), span_len_mean=st.mean(cat('span_lens')), span_len_p10=q(cat('span_lens'), .1), span_len_p90=q(cat('span_lens'), .9),
                 steps_rec_mean=st.mean(cat('steps_rec')), steps_x0_mean=st.mean(cat('steps_x0')), steps_rec_median=st.median(cat('steps_rec')), steps_x0_median=st.median(cat('steps_x0')),
                 src_unaligned_pct=100 * sum(c['unaligned'] for c in C) / sum(c['n_span'] for c in C),
                 lookup_ms_median=st.median(cat('look_ms')), lookup_ms_p90=q(cat('look_ms'), .9),
                 concurrent_src_tok_pct=100 * sum(c['conc_tok'] for c in C) / inj, concurrent_src_span_pct=100 * sum(c['conc_n'] for c in C) / sum(c['n_span'] for c in C),
                 rss_total_max_gib=max(c['rss_tot_gib'] for c in C), rss_single_max_gib=max(c['rss_one_gib'] for c in C),
                 rss_total_median_gib=st.median(c['rss_tot_gib'] for c in C), rss_base_median_gib=st.median(c['rss_base_gib'] for c in C))
        out[f'{m}_{sz}'] = r
        print(f"{m:5s} {sz} {r['snaps']:2d} | {r['reused_pct']:5.1f} | {r['spans_per_req_median']:4.0f} {r['spans_per_req_mean']:5.1f} | {r['span_len_median']:5.0f} {r['span_len_mean']:6.0f} | {r['steps_rec_mean']:4.1f}→{r['steps_x0_mean']:5.1f} | {r['src_unaligned_pct']:5.1f} | {r['lookup_ms_median']:6.2f} | {r['concurrent_src_tok_pct']:5.1f} | {r['rss_total_max_gib']:5.1f} ({r['rss_single_max_gib']:.1f})")
per = {f'{k[0]}_{k[1]}_{k[2]}': {a: b for a, b in v.items() if not isinstance(b, list)} for k, v in cells.items()}
if len(sys.argv) > 1: json.dump(dict(summary=out, cells=per), open(sys.argv[1], 'w'), indent=1)
# RSS 대 저장 토큰(추정) 회귀: 모델별
for m in ('qwen', 'llama'):
    pts = [(v['stored_est'], v['rss_tot_gib'], k) for k, v in cells.items() if k[0] == m and v['rss_tot_gib'] > 0]
    if len(pts) < 5: continue
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); a = my - b * mx
    print(f'[RSS 회귀 {m}] n={len(pts)}  RSS(GiB) = {a:.1f} + {b * 2**20:.1f} KiB/token × 저장 토큰(추정)  → 80만 토큰이면 {a + b * 800000:.1f} GiB;  저장 추정 최대 {max(xs):,}')
    big = sorted(pts)[-3:]; print('   큰 칸:', [(k[1] + '_' + k[2], f'{x:,}', round(y, 1)) for x, y, k in big])
