"""gen_yearsnap_workload.py — 연도별 시점 워크로드 조립 (10-01, 국외 트랙).

워크로드 정의(09-29): 한 저장소의 같은 시점 코드에 이슈 여러 개, 요청이 여러 세션에서 섞여 도착.
- 시점: results/yearsnap/best.json (yearsnap_month.py 가 (저장소, 연도)마다 '버그 그대로' 최다인 달을 고름)
- 이슈: 전체 SWE-bench 중 그 해 이슈, 정답 패치가 파일 하나, 그 시점 코드에 패치가 그대로 맞는 것
- 조립: gen_bugloc_workload.py(git 판 통파일)와 같은 검색 점수·파일 상한 24·문자 상한 s/m/l=6만/12만/24만,
  정답 파일을 먼저 확보 후 나머지로 채움. 파일은 그 시점 커밋에서 읽음(fix3 규칙: migrations 는 번호 붙은 파일만 제외).
- 답 형식: FINAL 줄 (gen_bugloc_final_workload.py 와 같은 문장)
- 판 두 개: 섞기(파일 블록 무작위) = rag_bugloc_ys_<이름>_<c>fin, 정렬(경로 해시 순, 순서 고정) = ..._<c>sortfin
- 요청 순서: 고정 시드로 이슈를 섞음 (git 판은 문제 번호순이었음)
사용: python scripts/gen_yearsnap_workload.py [최소 문제 수=10]
"""
import json, os, re, sys, random, hashlib, collections
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repo_source as RS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
K = 24
SIZES = {'s': 60000, 'm': 120000, 'l': 240000}
MODE = 'fix3'
OLD = "Answer with the repository-relative file path only."
NEW = ("You may explain briefly, but end your response with a final line in exactly this format: "
       "FINAL: <repository-relative file path>")
SYS = "You are a code assistant. Use the retrieved repository context to answer precisely."

best = json.load(open(f'{ROOT}/results/yearsnap/best.json'))
df = pd.read_parquet(f'{ROOT}/data/swebench_full/test-00000-of-00001.parquet').set_index('instance_id')
CLONE = {}
for c in sorted(os.listdir(f'{ROOT}/data/repos')):
    o, rest = c.split('__', 1); CLONE.setdefault(f'{o}/{rest.rsplit("-", 1)[0]}', f'{ROOT}/data/repos/{c}')

WORD = re.compile(r'[A-Za-z_][A-Za-z_0-9]{3,}')
def score(pw, rel, text):
    low = rel.lower(); head = text[:20000]
    return sum(5 for w in pw if w.lower() in low) + sum(1 for w in pw if w in head)
def block(rel, body):
    if len(body) > 12000: body = body[:12000] + "\n# ... (truncated)"
    return f"### FILE: {rel}\n```python\n{body}\n```\n\n"
hkey = lambda b: hashlib.sha1(re.match(r'### FILE: (\S+)', b).group(1).encode()).hexdigest()
def gold_file(patch):
    return [l.split(' b/', 1)[1].strip() for l in patch.splitlines() if l.startswith('diff --git ')][0]

summary = []
for key, b in sorted(best.items()):
    if b['n'] < MIN_N: continue
    repo, year = key.rsplit(':', 1)
    name = f"{repo.split('/')[1].replace('-', '')}{year[2:]}"          # 예: django20, scikitlearn19
    d = CLONE[repo]; snap = b['snap']
    files = list(RS.load_repo(d, snap, MODE).items())
    fmap = dict(files)
    t, u, y, _ = RS.audit(d, snap, fmap, MODE)
    rnd = random.Random(f'{key}:{snap}')
    insts = sorted(b['insts']); rnd.shuffle(insts)                      # 요청 순서: 고정 시드로 섞음
    for c, maxc in SIZES.items():
        crnd = random.Random(f'{key}:{snap}:{c}')
        built, skipped = [], collections.Counter()
        for inst in insts:
            row = df.loc[inst]; goldrel = gold_file(row.patch)
            if goldrel not in fmap: skipped['정답 파일이 조립 대상 밖'] += 1; continue
            pw = list(dict.fromkeys(WORD.findall(row.problem_statement)))[:80]
            ranked = sorted(files, key=lambda rp: -score(pw, rp[0], rp[1]))
            others = [rp for rp in ranked[:K * 2] if rp[0] != goldrel][:K - 1]
            gblk = block(goldrel, fmap[goldrel])
            if len(gblk) > maxc: skipped['정답 파일이 상한보다 큼'] += 1; continue
            ctx, total = [gblk], len(gblk)
            for rel, pp in others:
                blk = block(rel, pp)
                if total + len(blk) > maxc: continue
                ctx.append(blk); total += len(blk)
            crnd.shuffle(ctx)
            q = ("Below is a bug report and the source files retrieved from the repository.\n\n"
                 f"<bug_report>\n{row.problem_statement[:6000]}\n</bug_report>\n\n"
                 "Which single file must be modified to fix this bug? " + NEW)
            built.append((inst, goldrel, ctx, q, total))
        for var in ('fin', 'sortfin'):
            tag = f'ys_{name}_{c}{var}'
            kj = {}
            with open(f'{ROOT}/data/traces/rag_bugloc_{tag}_open.jsonl', 'w') as f:
                for n, (inst, goldrel, ctx, q, total) in enumerate(built):
                    blocks = sorted(ctx, key=hkey) if var == 'sortfin' else ctx
                    f.write(json.dumps({'i': n, 'inst': inst, 'msgs': [
                        {'role': 'system', 'content': SYS},
                        {'role': 'user', 'content': f"<retrieved_context>\n{''.join(blocks)}</retrieved_context>\n\n{q}"}]},
                        ensure_ascii=False) + '\n')
                    kj[str(n)] = {'inst': inst, 'answer': goldrel, 'keys': [goldrel], 'basename': os.path.basename(goldrel)}
            json.dump(kj, open(f'{ROOT}/results/judge/bugloc_{tag}_key.json', 'w'), ensure_ascii=False, indent=1)
        ch = sorted(x[4] for x in built)
        summary.append({'name': name, 'repo': repo, 'year': int(year), 'date': b['date'], 'snap': snap, 'size': c,
                        'n_cand': b['n'], 'n': len(built), 'skipped': dict(skipped),
                        'chars_med': ch[len(ch) // 2] if ch else 0, 'nfiles_repo': len(files),
                        'audit': {'tests': t, 'untracked': u, 'changed': y}})
        print(f"{name:14s} {c}  {b['date']} {snap[:8]}  요청 {len(built):3d}/{b['n']:3d}  건너뜀 {dict(skipped)}  "
              f"문맥 중앙 {summary[-1]['chars_med']:,}자  점검 테스트류 {t} 추적밖 {u} 내용다름 {y}", flush=True)
json.dump(summary, open(f'{ROOT}/results/yearsnap/build_summary.json', 'w'), ensure_ascii=False, indent=1)
print('저장: results/yearsnap/build_summary.json')
