"""check_yearsnap_workload.py — 연도별 시점 워크로드를 조립기와 독립적으로 검증 (10-01).
블록마다: (1) 경로가 시점 커밋에 추적되는가 (2) 내용이 git 객체와 같은가(12000자 자름 반영)
(3) 디스크(작업 트리)가 커밋과 다른 파일이면, 워크로드가 디스크 쪽이 아니라 커밋 쪽을 담았는가
(4) 09-22 오염 파일 이름(final_validation, simple_test, debug_ 등)이 있는가 (5) fix3 규칙상 테스트류 수.
그리고 반복률 = 앞선 요청에 나온 파일 블록의 글자 비중(sortfin 판), 토큰 길이 중앙값(Qwen 토크나이저)."""
import json, os, re, sys, subprocess, statistics, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repo_source as RS
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
summ = json.load(open(f'{R}/results/yearsnap/build_summary.json'))
CLONE = {}
for c in sorted(os.listdir(f'{R}/data/repos')):
    o, rest = c.split('__', 1); CLONE.setdefault(f'{o}/{rest.rsplit("-", 1)[0]}', f'{R}/data/repos/{c}')
BAD = re.compile(r'(final_validation|simple_test|debug_|test_fix|reproduce|verify_fix)', re.I)
BLK = re.compile(r'### FILE: (\S+)\n```python\n(.*?)\n```\n\n', re.S)
tok = None
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f'{R}/models/Qwen3-Coder-30B-A3B-FP8')
except Exception as e:
    print('토크나이저 없음:', e)
def reuse(path):
    seen, tot, hit = set(), 0, 0
    for l in open(path):
        c = json.loads(l)['msgs'][-1]['content']
        for m in re.finditer(r'### FILE: (\S+)\n.*?\n```\n\n', c, re.S):
            n = len(m.group(0)); tot += n
            if m.group(1) in seen: hit += n
        seen.update(re.findall(r'^### FILE: (\S+)$', c, re.M))
    return hit / tot
out = []
for s in summ:
    d, snap = CLONE[s['repo']], s['snap']
    blobs = RS._commit_blobs(d, snap)
    p = f"{R}/data/traces/rag_bugloc_ys_{s['name']}_{s['size']}sortfin_open.jsonl"
    c = collections.Counter(); toks = []
    rows = [json.loads(l) for l in open(p)]
    for r in rows:
        u = r['msgs'][-1]['content']
        for rel, body in BLK.findall(u):
            c['블록'] += 1
            if rel not in blobs: c['추적밖'] += 1; continue
            g = blobs[rel]; exp = g[:12000] + "\n# ... (truncated)" if len(g) > 12000 else g
            if body != exp: c['내용다름'] += 1
            if BAD.search(os.path.basename(rel)): c['오염이름'] += 1
            if RS.excluded(rel, 'fix3'): c['테스트류'] += 1
            try:
                disk = open(os.path.join(d, rel), errors='ignore').read()
                if disk != g:
                    c['디스크다름'] += 1
                    if body == (disk[:12000] + "\n# ... (truncated)" if len(disk) > 12000 else disk): c['디스크내용들어감'] += 1
            except FileNotFoundError:
                c['디스크다름'] += 1
        if tok and s['size'] == 'm': toks.append(len(tok(u).input_ids))
    rr = reuse(p)
    o = {**{k: s[k] for k in ('name', 'size', 'n')}, **c, 'reuse': round(rr * 100, 1),
         'tok_med': int(statistics.median(toks)) if toks else None}
    out.append(o)
    print(f"{s['name']:13s} {s['size']} 요청{s['n']:4d} 블록{c['블록']:5d} 추적밖{c['추적밖']} 내용다름{c['내용다름']} 오염이름{c['오염이름']} "
          f"테스트류{c['테스트류']} 디스크다름{c['디스크다름']}(그중 디스크내용 들어감 {c['디스크내용들어감']})  반복률 {rr*100:5.1f}%"
          + (f"  토큰중앙 {o['tok_med']:,}" if o['tok_med'] else ''), flush=True)
for c in 'sml':
    p = f'{R}/data/traces/rag_bugloc_g2{c}sortfin_open.jsonl'
    print(f'[기준] git 판 본표 {c} 반복률 {reuse(p)*100:.1f}%')
json.dump(out, open(f'{R}/results/yearsnap/check.json', 'w'), ensure_ascii=False, indent=1)
