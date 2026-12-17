"""gen_yearsnap_closed.py — 새 워크로드의 '문맥 없이' 판 (10-02).

무엇: 코드 파일을 붙이지 않고 이슈 글과 질문만 준다. 여기서 정답 파일을 맞히면 '외워서/이슈 글만으로
맞히는 문제' — 재사용 손상을 잴 수 없는 문제라 채점에서 따로 표시한다. **워크로드(끔·재사용 측정)는
바뀌지 않는다.** 판별용 응답만 만든다.

문장은 본 측정(gen_yearsnap_workload.py)과 같다: 같은 버그 리포트(6,000자 자름), 같은 질문, 같은 FINAL 줄 지시.
문맥을 안 붙이므로 s/m/l, 시점과 무관하게 문제당 한 줄. 28시점 1,019문제를 한 파일로.
예전(Lite) 판처럼 system 은 'You are a code assistant.' 로 둔다.
산출: data/traces/rag_bugloc_ys_closed.jsonl, results/judge/bugloc_ys_closed_key.json
"""
import json, os, re
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
summ = json.load(open(f'{R}/results/yearsnap/build_summary.json'))
names = sorted({s['name'] for s in summ})
rows, key, seen = [], {}, set()
for nm in names:
    for l in open(f'{R}/data/traces/rag_bugloc_ys_{nm}_msortfin_open.jsonl'):
        x = json.loads(l)
        if x['inst'] in seen: continue
        seen.add(x['inst'])
        u = x['msgs'][-1]['content']
        q = u[u.index('</retrieved_context>\n\n') + len('</retrieved_context>\n\n'):]   # 본 측정과 같은 질문 부분
        assert q.startswith('Below is a bug report') and 'FINAL: <repository-relative file path>' in q
        n = len(rows)
        rows.append({'i': n, 'inst': x['inst'], 'snap': nm, 'msgs': [
            {'role': 'system', 'content': 'You are a code assistant.'},
            {'role': 'user', 'content': q}]})
k = {}
for nm in names:
    k.update({v['inst']: v['answer'] for v in json.load(open(f'{R}/results/judge/bugloc_ys_{nm}_msortfin_key.json')).values()})
for r in rows:
    key[str(r['i'])] = {'inst': r['inst'], 'answer': k[r['inst']], 'snap': r['snap']}
with open(f'{R}/data/traces/rag_bugloc_ys_closed.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
json.dump(key, open(f'{R}/results/judge/bugloc_ys_closed_key.json', 'w'), ensure_ascii=False, indent=1)
print(f'문맥 없는 판 {len(rows)}문제 (시점 {len(names)}개)')
