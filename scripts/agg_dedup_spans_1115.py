"""agg_dedup_spans_1115.py — 새로 시작, 통파일 m, 14시점: DEDUP=1(11-12 구간 로그) 대 DEDUP=0(11-15 6-a 구간 로그)의 구간 비교. CPU.
III-B Deduplication "recorded KV is then fragmented, and later matches against it are shorter" 확인용."""
import json, statistics as st, collections, sys
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
D = RECOSPAN_ROOT + '/results/spanlog_1112'
SN = 'django20 django21 django22 django23 sympy18 sympy19 sympy20 sympy21 sympy22 pytest20 pytest21 pytest22 sphinx21 sphinx22'.split()
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
def load(p): return [json.loads(l) for l in open(p) if l.startswith('{')]
def stats(m, tag):
    agg = collections.defaultdict(list); per = {}
    for s in SN:
        E = load(f'{D}/spanlog_sl{tag}_{m}_{s}_m_x0.jsonl')
        arr = [e for e in E if e['ev'] == 'arrive']; cl = [e for e in E if e['ev'] == 'claim']
        fin = {e['rid']: e for e in E if e['ev'] == 'fin'}
        sk2rid = {e['skey']: e['rid'] for e in arr}
        pt = sum(e['n_prompt'] for e in arr); inj = sum(e['n'] for e in cl)
        cnt = collections.Counter(e['rid'] for e in cl)
        # 한 요청 안에서 바로 이어 붙은 구간 쌍(앞 구간 끝 = 뒤 구간 시작): 조각난 소스 때문에 끊긴 일치의 흔적
        byr = collections.defaultdict(list)
        for e in cl: byr[e['rid']].append((e['pos'], e['n'], e['src'][0][0], e['src'][0][1]))
        adj = adj_srcdiff = 0
        for r, v in byr.items():
            v.sort()
            for a, b in zip(v, v[1:]):
                if a[0] + a[1] == b[0]:
                    adj += 1; adj_srcdiff += (a[2] != b[2])
        steps = collections.Counter()
        for e in E:
            if e['ev'] == 'step':
                for r in e['sched']: steps[r] += 1
        lens = [e['n'] for e in cl]
        per[s] = dict(reuse=100 * inj / pt, spans=len(cl), len_med=st.median(lens) if lens else 0, spans_req=st.mean(cnt.get(e['rid'], 0) for e in arr),
                      adj=adj, adj_srcdiff=adj_srcdiff, steps=st.mean(steps.values()))
        agg['lens'] += lens; agg['spr'] += [cnt.get(e['rid'], 0) for e in arr]; agg['steps'] += list(steps.values())
        agg['pt'].append(pt); agg['inj'].append(inj); agg['adj'].append(adj); agg['adjd'].append(adj_srcdiff); agg['nspan'].append(len(cl))
    L = agg['lens']
    return per, dict(reuse=100 * sum(agg['inj']) / sum(agg['pt']), n_span=len(L), len_med=st.median(L), len_mean=st.mean(L), len_p10=q(L, .1), len_p90=q(L, .9),
                     share_ge1024=100 * sum(x for x in L if x >= 1024) / sum(L), spans_req_mean=st.mean(agg['spr']), steps_mean=st.mean(agg['steps']),
                     adjacent_pairs=sum(agg['adj']), adjacent_pct=100 * sum(agg['adj']) / max(1, sum(agg['nspan'])), adjacent_srcdiff=sum(agg['adjd']))
out = {}
for m in ('qwen', 'llama'):
    p1, a1 = stats(m, ''); p0, a0 = stats(m, '_dd0'); out[m] = dict(dedup1=a1, dedup0=a0, per_snap={s: dict(dedup1=p1[s], dedup0=p0[s]) for s in SN})
    print(f'== {m} (14시점, 새로 시작, 통파일 m)            DEDUP=1      DEDUP=0')
    for k, lab in (('reuse', '재사용 몫 %'), ('n_span', '구간 수'), ('spans_req_mean', '요청당 구간 수'), ('len_med', '구간 길이 중앙'), ('len_mean', '구간 길이 평균'), ('len_p10', '구간 길이 10%'), ('len_p90', '구간 길이 90%'),
                   ('share_ge1024', '≥1024 구간이 덮는 주입 토큰 %'), ('steps_mean', '요청당 스텝'), ('adjacent_pct', '바로 이어 붙은 구간 쌍 %'), ('adjacent_srcdiff', '  그중 소스 요청이 다른 쌍')):
        print(f'  {lab:28s} {a1[k]:10.1f} {a0[k]:10.1f}')
    print('  시점별 (재사용 몫 / 구간 길이 중앙)  DEDUP=1 → DEDUP=0')
    for s in SN: print(f'    {s:9s} {p1[s]["reuse"]:5.1f}/{p1[s]["len_med"]:6.0f} → {p0[s]["reuse"]:5.1f}/{p0[s]["len_med"]:6.0f}')
if len(sys.argv) > 1: json.dump(out, open(sys.argv[1], 'w'), indent=1)
