#!/bin/bash
# prepare_data.sh — fetch the public inputs of the workload generator.
#
#   data/swebench_full/test-00000-of-00001.parquet   SWE-bench test split (2,294 issues)
#   data/swebench_lite/gold.json                     SWE-bench Lite instance ids (only used for statistics)
#   data/repos/<owner>__<repo>-0/                    full-history clones of the 8 repositories
#
# The snapshot commits used in the paper are pinned in results/yearsnap/best.json,
# so the clones only need to contain them (a full clone of the default branch does).
set -eu
ROOT=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${PY:-$ROOT/envs/analysis/bin/python}
HF=https://huggingface.co/datasets/princeton-nlp
mkdir -p "$ROOT/data/swebench_full" "$ROOT/data/swebench_lite" "$ROOT/data/repos"

f=$ROOT/data/swebench_full/test-00000-of-00001.parquet
[ -s "$f" ] || curl -fL -o "$f" "$HF/SWE-bench/resolve/main/data/test-00000-of-00001.parquet"
echo "SWE-bench parquet sha256 (paper: db4f70ef735b3162c74801ddcdf8d7bae8d704193788c6d844f898c20b571cbb)"
sha256sum "$f"

g=$ROOT/data/swebench_lite/gold.json
if [ ! -s "$g" ]; then
  t=$(mktemp -d)
  curl -fL -o "$t/lite.parquet" "$HF/SWE-bench_Lite/resolve/main/data/test-00000-of-00001.parquet"
  "$PY" - "$t/lite.parquet" "$g" <<'PYEOF'
import json, sys, pandas as pd
df = pd.read_parquet(sys.argv[1])
json.dump({r.instance_id: {'repo': r.repo, 'base_commit': r.base_commit} for r in df.itertuples()},
          open(sys.argv[2], 'w'))
print('lite ids', len(df))
PYEOF
  rm -rf "$t"
fi

for r in astropy/astropy django/django matplotlib/matplotlib pydata/xarray \
         pytest-dev/pytest scikit-learn/scikit-learn sphinx-doc/sphinx sympy/sympy; do
  d=$ROOT/data/repos/${r/\//__}-0
  [ -d "$d/.git" ] || git clone "https://github.com/$r.git" "$d"
done

python3 "$ROOT/scripts/check_snapshot_commits.py" "$ROOT"
