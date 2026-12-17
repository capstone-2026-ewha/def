"""yearsnap_month.py — 연도별 시점의 '달' 고르기 (10-01).

왜: 연초(1/1) 시점은 그 해 중간의 일괄 변경(예: django 2022-02-07 Black 재포매팅)을 넘지 못해
버그가 남아 있어도 정답 패치가 글자 그대로 안 맞는다. 그래서 (저장소, 연도)마다 그 해 1~12월 1일과
다음 해 1/1, 13개 후보 시점을 대 보고 '버그 그대로' 문제가 가장 많은 시점을 고른다.

대상: 전체 SWE-bench 중 정답 패치가 파일 하나만 고치는 문제(Lite와 같은 조건, 채점이 파일 하나 맞히기).
판정: 정답 파일을 그 시점에서 꺼내 임시 폴더에서 git apply --check (verleak2.py 와 같은 방식).
  그대로 = 패치가 맞음 / 고쳐짐 = 거꾸로 맞음 / 불일치 / 파일없음
출력: results/yearsnap/month_counts.json, month_detail.jsonl (모든 후보 × 문제), best.json (고른 시점과 문제 목록)
"""
import os, json, subprocess, tempfile, collections, sys
from multiprocessing import Pool
import pandas as pd
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
ROOT = RECOSPAN_ROOT
OUT = f'{ROOT}/results/yearsnap'
MIN_N = int(os.environ.get('YS_MIN', '10'))

df = pd.read_parquet(f'{ROOT}/data/swebench_full/test-00000-of-00001.parquet')
df['year'] = df.created_at.astype(str).str[:4].astype(int)
df['files'] = df.patch.apply(lambda p: [l.split(' b/', 1)[1].strip() for l in p.splitlines() if l.startswith('diff --git ')])
df = df[df.files.str.len() == 1]
lite = set(json.load(open(f'{ROOT}/data/swebench_lite/gold.json')))
CLONE = {}
for c in sorted(os.listdir(f'{ROOT}/data/repos')):
    o, rest = c.split('__', 1); CLONE.setdefault(f'{o}/{rest.rsplit("-", 1)[0]}', f'{ROOT}/data/repos/{c}')

def git(d, *a, **kw):
    return subprocess.run(('git', '-C', d) + a, capture_output=True, text=True, errors='ignore', **kw)

def branch(d):
    return 'origin/main' if git(d, 'rev-parse', '--verify', '-q', 'origin/main').returncode == 0 else 'origin/master'

def classify(d, snap, path, patch):
    s = git(d, 'show', f'{snap}:{path}')
    if s.returncode != 0: return '파일없음'
    with tempfile.TemporaryDirectory() as t:
        os.makedirs(os.path.dirname(f'{t}/{path}') or t, exist_ok=True)
        open(f'{t}/{path}', 'w').write(s.stdout)
        open(f'{t}/p.diff', 'w').write(patch if patch.endswith('\n') else patch + '\n')
        if subprocess.run(['git', 'apply', '--check', 'p.diff'], cwd=t, capture_output=True).returncode == 0: return '그대로'
        if subprocess.run(['git', 'apply', '--check', '-R', 'p.diff'], cwd=t, capture_output=True).returncode == 0: return '고쳐짐'
    return '불일치'

def job(a):
    repo, y, label, snap, rows = a
    d = CLONE[repo]
    return repo, y, label, snap, [(iid, classify(d, snap, f, p)) for iid, f, p in rows]

jobs = []
for (repo, y), sub in df.groupby(['repo', 'year']):
    if len(sub) < MIN_N or repo not in CLONE: continue
    d = CLONE[repo]; br = branch(d)
    rows = [(r.instance_id, r.files[0], r.patch) for r in sub.itertuples()]
    seen = set()
    for m in range(1, 14):
        date = f'{y}-{m:02d}-01' if m <= 12 else f'{y+1}-01-01'
        snap = git(d, 'rev-list', '-1', '--first-parent', f'--before={date}', br).stdout.strip()
        if not snap or snap in seen: continue
        seen.add(snap); jobs.append((repo, y, date, snap, rows))
print(f'후보 시점 {len(jobs)}개', flush=True)

res = collections.defaultdict(dict)
with Pool(24) as pool, open(f'{OUT}/month_detail.jsonl', 'w') as det:
    for repo, y, date, snap, out in pool.imap_unordered(job, jobs):
        c = collections.Counter(k for _, k in out)
        res[f'{repo}:{y}'][date] = {'snap': snap, **c}
        for iid, k in out:
            det.write(json.dumps({'repo': repo, 'year': y, 'date': date, 'snap': snap, 'inst': iid, 'cls': k, 'lite': iid in lite}, ensure_ascii=False) + '\n')
json.dump(res, open(f'{OUT}/month_counts.json', 'w'), ensure_ascii=False, indent=1)

# 시점 고르기: 그대로 최다, 같으면 이른 날짜
detail = collections.defaultdict(list)
for l in open(f'{OUT}/month_detail.jsonl'):
    r = json.loads(l); detail[(r['repo'], r['year'], r['date'])].append(r)
best = {}
print(f"\n{'저장소:연도':28s} {'연초':>5s} {'최다':>5s}  고른 날짜   (그 시점 고쳐짐/불일치/파일없음)")
for key in sorted(res):
    months = res[key]
    jan = months.get(f'{key.split(":")[1]}-01-01', {}).get('그대로', 0)
    date = sorted(months, key=lambda m: (-months[m].get('그대로', 0), m))[0]
    b = months[date]; repo, y = key.rsplit(':', 1)
    insts = [r['inst'] for r in detail[(repo, int(y), date)] if r['cls'] == '그대로']
    best[key] = {'date': date, 'snap': b['snap'], 'n': len(insts), 'jan': jan, 'insts': sorted(insts)}
    print(f"{key:28s} {jan:5d} {b.get('그대로',0):5d}  {date}  ({b.get('고쳐짐',0)}/{b.get('불일치',0)}/{b.get('파일없음',0)})")
json.dump(best, open(f'{OUT}/best.json', 'w'), ensure_ascii=False, indent=1)
ok = {k: v for k, v in best.items() if v['n'] >= MIN_N}
print(f"\n{MIN_N}문제 이상 시점 {len(ok)}개, 문제 합 {sum(v['n'] for v in ok.values())}")
