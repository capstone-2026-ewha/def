"""xver_reuse.py — 시점 간 부분 재사용률 (10-14). 실행: envs/vllm/bin/python scripts/xver_reuse.py m  → results/yearsnap/xver_reuse_m.json
시점 간 부분 재사용률 — 시점 t+1 요청에 든 파일 토큰 중, 시점 t 의 같은 파일에
그대로 남아 있는 연속 구간(16-gram 일치, 길이 >= L)의 비율.

두 기준:
  repo  : t 시점 저장소에 그 파일이 있기만 하면 소스로 인정 (상한)
  req   : t 시점 워크로드 요청에 그 파일이 실제로 나왔을 때만 소스로 인정 (미러가 시점을
          넘어 유지될 때 실제로 기록돼 있을 것)
청크 단위(EPIC/CacheBlend 식) 재사용 = 파일 내용이 완전히 같을 때만 전체 인정.
"""
import json, os, re, sys, collections, bisect
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R = RECOSPAN_ROOT
sys.path.insert(0, f'{R}/scripts')
import repo_source as RS
from transformers import AutoTokenizer

SIZE = sys.argv[1] if len(sys.argv) > 1 else 'm'
LS = (16, 256, 1024)
G = 16
tok = AutoTokenizer.from_pretrained(f'{R}/models/Qwen3-Coder-30B-A3B-FP8')
summ = [s for s in json.load(open(f'{R}/results/yearsnap/build_summary.json')) if s['size'] == SIZE]
CLONE = {}
for c in sorted(os.listdir(f'{R}/data/repos')):
    o, rest = c.split('__', 1); CLONE.setdefault(f'{o}/{rest.rsplit("-", 1)[0]}', f'{R}/data/repos/{c}')
BLK = re.compile(r'^### FILE: (\S+)$', re.M)

def wl_files(name):
    p = f"{R}/data/traces/rag_bugloc_ys_{name}_{SIZE}sortfin_open.jsonl"
    fs = set()
    for l in open(p):
        fs.update(BLK.findall(json.loads(l)['msgs'][-1]['content']))
    return fs

def trunc(g):
    return g[:12000] + "\n# ... (truncated)" if len(g) > 12000 else g

_tc = {}
def toks(text):
    h = hash(text)
    if h not in _tc:
        _tc[h] = tok(text, add_special_tokens=False).input_ids
    return _tc[h]

def runs(new, old):
    """new 토큰열에서 old 토큰열과 일치하는 연속 구간 길이 목록 (greedy, 16-gram 시작, 후보 4개)."""
    if len(old) < G or len(new) < G:
        return []
    idx = collections.defaultdict(list)
    for i in range(len(old) - G + 1):
        h = hash(tuple(old[i:i + G]))
        if len(idx[h]) < 4:
            idx[h].append(i)
    out, p = [], 0
    while p + G <= len(new):
        best = 0
        for i in idx.get(hash(tuple(new[p:p + G])), ()):
            n = G
            while p + n < len(new) and i + n < len(old) and new[p + n] == old[i + n]:
                n += 1
            best = max(best, n)
        if best:
            out.append(best); p += best
        else:
            p += 1
    return out

by_repo = collections.defaultdict(list)
for s in summ:
    by_repo[s['repo']].append(s)
rows = []
for repo, snaps in sorted(by_repo.items()):
    snaps.sort(key=lambda s: s['date'])
    if len(snaps) < 2:
        continue
    d = CLONE[repo]
    cache = {}
    def blobs(snap):
        if snap not in cache:
            cache[snap] = RS._commit_blobs(d, snap)
        return cache[snap]
    for a, b in zip(snaps, snaps[1:]):
        fa, fb = wl_files(a['name']), wl_files(b['name'])
        ba, bb = blobs(a['snap']), blobs(b['snap'])
        agg = collections.Counter()
        for rel in sorted(fb):
            if rel not in bb:
                continue
            nt = toks(trunc(bb[rel])); n = len(nt)
            agg['tok'] += n; agg['files'] += 1
            if rel not in ba:
                agg['files_new'] += 1
                continue
            ot = toks(trunc(ba[rel]))
            same = (ba[rel] == bb[rel])
            rs = runs(nt, ot)
            # 고정 512토큰 조각(EPIC 의 긴 문맥용 분할) 기준: 새 파일의 조각이 옛 파일의 조각 집합에 그대로 있으면 재사용
            C = 512
            oset = {tuple(ot[i:i+C]) for i in range(0, len(ot) - C + 1, C)}
            c512 = sum(C for i in range(0, len(nt) - C + 1, C) if tuple(nt[i:i+C]) in oset)
            for key, ok in (('repo', True), ('req', rel in fa)):
                if not ok:
                    continue
                if same:
                    agg[f'{key}_chunk'] += n
                agg[f'{key}_c512'] += c512
                for L in LS:
                    agg[f'{key}_run{L}'] += sum(r for r in rs if r >= L)
            if same: agg['files_same'] += 1
            else: agg['files_changed'] += 1
        T = max(1, agg['tok'])
        row = {'repo': repo, 'from': a['name'], 'to': b['name'], 'files': agg['files'],
               'files_same': agg['files_same'], 'files_changed': agg['files_changed'], 'files_new': agg['files_new'],
               'tok': agg['tok']}
        for key in ('repo', 'req'):
            row[f'{key}_chunk'] = agg[f'{key}_chunk'] / T
            row[f'{key}_c512'] = agg[f'{key}_c512'] / T
            for L in LS:
                row[f'{key}_run{L}'] = agg[f'{key}_run{L}'] / T
        rows.append(row)
        print(f"{a['name']:>12s}→{b['name']:<12s} 파일{row['files']:4d} (같음{row['files_same']:3d} 바뀜{row['files_changed']:3d} 새파일{row['files_new']:3d}) "
              f"토큰{row['tok']:8d} | repo: 청크 {row['repo_chunk']*100:5.1f}%  구간≥1024 {row['repo_run1024']*100:5.1f}%  ≥256 {row['repo_run256']*100:5.1f}%  ≥16 {row['repo_run16']*100:5.1f}% "
              f"| req: 청크 {row['req_chunk']*100:5.1f}%  ≥1024 {row['req_run1024']*100:5.1f}%  ≥256 {row['req_run256']*100:5.1f}%", flush=True)
tot = sum(r['tok'] for r in rows)
print("\n== 토큰 가중 합계 (모든 인접 시점 쌍)")
for key in ('repo', 'req'):
    print(f"{key:5s} 파일통째 {sum(r[f'{key}_chunk']*r['tok'] for r in rows)/tot*100:5.1f}%  512조각 {sum(r[f'{key}_c512']*r['tok'] for r in rows)/tot*100:5.1f}%  " +
          "  ".join(f"구간≥{L} {sum(r[f'{key}_run{L}']*r['tok'] for r in rows)/tot*100:5.1f}%" for L in LS))
json.dump(rows, open(f'{R}/results/yearsnap/xver_reuse_{SIZE}.json', 'w'), indent=1, ensure_ascii=False)
