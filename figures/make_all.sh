#!/bin/bash
# 그림·표 전부 생성 + 본문 대조. CPU 만 사용. (GPU 실험 결과 파일은 읽기만 함)
set -e
ROOT=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT/figures"; mkdir -p out
PY=${PY:-$ROOT/envs/analysis/bin/python}   # matplotlib 3.10 이 있는 환경
for s in fig1_motivation fig3_fresh_start fig4_prior table1_main table2_carry; do
  echo "===== $s"; $PY $s.py
done
