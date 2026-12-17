"""gen_yearsnap_snippet.py — 연도별 시점 워크로드의 스니펫 조립 판 (10-06, 국외 트랙).

왜: 통파일 판은 정답 파일을 강제로 넣는다("유리한 설정" 반론). 국내 트랙(git 판)에서 그 반론을 받던 스니펫 판을
새 워크로드에도 만든다. 규칙은 git 판 스니펫 조립기(gen_bugloc_snippet_workload.py)와 같다.
  - 검색 단위: 파일의 최상위 def/class (ast) + 모듈 머리(첫 def 앞 5줄 이상)
  - 검색기: BM25 (k1=1.5, b=0.75), 질의 = 버그 리포트 단어(snake/camel 분리), 문서 = 그 시점 저장소 스니펫 전부
  - 예산: 문자 s/m/l = 6만/12만/24만, 스니펫당 12,000자 상한
  - 정답 스니펫: 정답 패치 헝크의 옛 줄 번호를 포함하는 스니펫. **강제로 넣지 않는다** — 예산 안에 들면 검색 성공(meta)
다른 점(새 워크로드 규칙): 파일은 그 시점 커밋에서 읽음(fix3), 정답·패치는 전체 SWE-bench, 답 형식은 FINAL 줄.
요청 집합과 순서는 같은 시점·같은 문맥의 **통파일 판과 1:1 로 맞춘다**(i 마다 같은 이슈) — 두 조립을 문항끼리 짝지어 비교하려고.
판 두 개: 점수순 = rag_bugloc_ys_<이름>_bm<c>fin, 정렬(경로 해시 순, 순서 고정) = ..._bm<c>sortfin
사용: python scripts/gen_yearsnap_snippet.py [시점 이름 ...]   (없으면 build_summary.json 의 전부)
"""
import ast, collections, hashlib, json, math, os, re, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repo_source as RS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = {'s': 60000, 'm': 120000, 'l': 240000}
SNIP_MAX = 12000
MODE = 'fix3'
NEW = ("You may explain briefly, but end your response with a final line in exactly this format: "
       "FINAL: <repository-relative file path>")
SYS = "You are a code assistant. Use the retrieved repository context to answer precisely."

summ = json.load(open(f'{ROOT}/results/yearsnap/build_summary.json'))
snaps = {}
for s in summ: snaps.setdefault(s['name'], s)
want = sys.argv[1:] or sorted(snaps)
df = pd.read_parquet(f'{ROOT}/data/swebench_full/test-00000-of-00001.parquet').set_index('instance_id')
CLONE = {}
for c in sorted(os.listdir(f'{ROOT}/data/repos')):
    o, rest = c.split('__', 1); CLONE.setdefault(f'{o}/{rest.rsplit("-", 1)[0]}', f'{ROOT}/data/repos/{c}')

WORD = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')
CAMEL = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+')
def toks(text):
    out = []
    for w in WORD.findall(text):
        for part in w.split('_'):
            for q in CAMEL.findall(part):
                if len(q) >= 3: out.append(q.lower())
    return out

def build_index(files):
    snippets = []
    for rel, src in files:
        try: tree = ast.parse(src)
        except Exception: continue
        lines = src.split('\n'); first = None
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                a = node.lineno; b = getattr(node, 'end_lineno', a) or a
                if node.decorator_list: a = min(dd.lineno for dd in node.decorator_list)
                text = '\n'.join(lines[a - 1:b])
                if len(text) > SNIP_MAX: text = text[:SNIP_MAX] + '\n# ... (truncated)'
                snippets.append(dict(rel=rel, kind='class' if isinstance(node, ast.ClassDef) else 'def',
                                     name=node.name, a=a, b=b, text=text))
                if first is None: first = a
        hb = (first - 1) if first else len(lines)
        if hb >= 5:
            text = '\n'.join(lines[:hb])
            if len(text) > SNIP_MAX: text = text[:SNIP_MAX] + '\n# ... (truncated)'
            snippets.append(dict(rel=rel, kind='module', name='<header>', a=1, b=hb, text=text))
    N = len(snippets); dfc = collections.Counter(); dl = []; inv = collections.defaultdict(list)
    for j, s in enumerate(snippets):
        c = collections.Counter(toks(s['rel'] + ' ' + s['name'] + ' ' + s['text']))
        dl.append(sum(c.values())); dfc.update(c.keys())
        for w, n in c.items(): inv[w].append((j, n))
    return dict(snippets=snippets, df=dfc, dl=dl, avgdl=(sum(dl) / N if N else 1.0), inv=inv, N=N)

def bm25(idx, q, k1=1.5, b=0.75):
    sc = collections.defaultdict(float); N = idx['N']; avgdl = idx['avgdl']
    for w in set(q):
        post = idx['inv'].get(w)
        if not post: continue
        n = idx['df'][w]; idf = math.log(1 + (N - n + 0.5) / (n + 0.5))
        for j, f in post:
            sc[j] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * idx['dl'][j] / avgdl))
    return sc

def gold_lines(patch, goldrel):
    out = []; cur = None
    for line in patch.split('\n'):
        if line.startswith('diff --git '):
            m = re.match(r'diff --git a/(\S+) b/', line); cur = m.group(1) if m else None
        elif cur == goldrel and line.startswith('@@'):
            m = re.match(r'@@ -(\d+)(?:,(\d+))? ', line)
            if m:
                a = int(m.group(1)); n = int(m.group(2) or 1); out.append((a, max(a, a + n - 1)))
    return out

hkey = lambda part: hashlib.sha1(re.match(r'### FILE: (\S+)', part).group(1).encode()).hexdigest()

for name in want:
    s0 = snaps[name]; d = CLONE[s0['repo']]; snap = s0['snap']
    files = list(RS.load_repo(d, snap, MODE).items())
    t, u, y, _ = RS.audit(d, snap, dict(files), MODE)
    idx = build_index(files)
    for c, budget in SIZES.items():
        ref = [json.loads(l) for l in open(f'{ROOT}/data/traces/rag_bugloc_ys_{name}_{c}sortfin_open.jsonl')]
        refkey = json.load(open(f'{ROOT}/results/judge/bugloc_ys_{name}_{c}sortfin_key.json'))
        rows, meta = [], {}
        for r in ref:
            i = str(r['i']); inst = r['inst']; goldrel = refkey[i]['answer']; row = df.loc[inst]
            sc = bm25(idx, toks(row.problem_statement)[:400])
            ranked = sorted(sc.items(), key=lambda kv: -kv[1])
            hunks = gold_lines(row.patch, goldrel)
            gidx = {j for j, sn in enumerate(idx['snippets']) if sn['rel'] == goldrel and
                    any(sn['a'] <= la <= sn['b'] or sn['a'] <= lb <= sn['b'] or (la <= sn['a'] and sn['b'] <= lb) for la, lb in hunks)}
            if not gidx:
                gidx = {j for j, sn in enumerate(idx['snippets']) if sn['rel'] == goldrel and sn['kind'] == 'module'} or \
                       {j for j, sn in enumerate(idx['snippets']) if sn['rel'] == goldrel}
            chosen, total, grank = [], 0, None
            for j, _ in ranked:
                bl = len(idx['snippets'][j]['text']) + 80
                if total + bl > budget:
                    if total > budget * 0.9: break
                    continue
                chosen.append(j); total += bl
                if j in gidx and grank is None: grank = len(chosen)
            parts = []
            for j in chosen:
                sn = idx['snippets'][j]
                parts.append(f"### FILE: {sn['rel']}\n# {sn['kind']} {sn['name']} (L{sn['a']}-L{sn['b']})\n```python\n{sn['text']}\n```\n\n")
            q = ("Below is a bug report and code snippets retrieved from the repository.\n\n"
                 f"<bug_report>\n{row.problem_statement[:6000]}\n</bug_report>\n\n"
                 "Which single file must be modified to fix this bug? " + NEW)
            rows.append((r['i'], inst, parts, q))
            meta[i] = dict(inst=inst, retrieved_gold=grank is not None, gold_rank=grank, n_snip=len(chosen), chars=total)
        for var in ('fin', 'sortfin'):
            tag = f'ys_{name}_bm{c}{var}'
            with open(f'{ROOT}/data/traces/rag_bugloc_{tag}_open.jsonl', 'w') as f:
                for i, inst, parts, q in rows:
                    ps = sorted(parts, key=hkey) if var == 'sortfin' else parts
                    f.write(json.dumps({'i': i, 'inst': inst, 'msgs': [
                        {'role': 'system', 'content': SYS},
                        {'role': 'user', 'content': f"<retrieved_context>\n{''.join(ps)}</retrieved_context>\n\n{q}"}]},
                        ensure_ascii=False) + '\n')
            json.dump(refkey, open(f'{ROOT}/results/judge/bugloc_{tag}_key.json', 'w'), ensure_ascii=False, indent=1)
            json.dump(meta, open(f'{ROOT}/results/judge/bugloc_{tag}_meta.json', 'w'), ensure_ascii=False, indent=1)
        ret = sum(m['retrieved_gold'] for m in meta.values())
        ch = sorted(m['chars'] for m in meta.values())
        print(f"{name:14s} {c}  요청 {len(rows):3d}  정답 스니펫 검색 성공 {ret:3d} ({100*ret/max(len(rows),1):.0f}%)  "
              f"문맥 중앙 {ch[len(ch)//2] if ch else 0:,}자  색인 스니펫 {idx['N']}  점검 테스트류 {t} 추적밖 {u} 내용다름 {y}", flush=True)
