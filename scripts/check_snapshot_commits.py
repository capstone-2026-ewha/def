"""Check that every snapshot commit pinned in results/yearsnap/best.json exists in data/repos.

usage: python3 scripts/check_snapshot_commits.py [ROOT]
"""
import json
import os
import subprocess
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
best = json.load(open(f'{root}/results/yearsnap/best.json'))   # "owner/repo:year" -> {"snap": sha, ...}
clones = {}
for c in sorted(os.listdir(f'{root}/data/repos')):
    o, rest = c.split('__', 1)
    clones.setdefault(f'{o}/{rest.rsplit("-", 1)[0]}', f'{root}/data/repos/{c}')
missing = []
for key, v in best.items():
    repo = key.split(':')[0]
    ok = repo in clones and subprocess.run(
        ['git', '-C', clones[repo], 'cat-file', '-e', v['snap'] + '^{commit}'],
        capture_output=True).returncode == 0
    if not ok:
        missing.append(f'{key}@{v["snap"][:10]}')
print(f'snapshot commits present: {len(best) - len(missing)}/{len(best)}', *missing)
sys.exit(1 if missing else 0)
