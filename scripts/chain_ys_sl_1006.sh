#!/bin/bash
# 10-06 새 워크로드 s·l 판 — 28시점 × Qwen·Llama × 속도·품질 (정렬 판 = 본표).
# 10-06 결정에 따라 28시점 전부. l 먼저(주 결과), 문제 많은 시점부터.
# 조건은 lib_ys_chain.sh 에 고정(m 판과 같음). 셀이 실패해도 멈추지 않고 기록 후 다음 칸(10-03 사용자 지시).
set -u -o pipefail
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
SNAPS="django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"
ys_preflight || exit 1
NF=0
echo "[ys-sl] 시작 $(date '+%m-%d %H:%M:%S')"
for c in l s; do
  for m in qwen llama; do
    for nm in $SNAPS; do
      ys_speed   $m $nm $c || { echo "[ys-sl] ❌ $m $nm $c 속도 실패 — 기록하고 계속"; NF=$((NF+1)); }
      ys_quality $m $nm $c || { echo "[ys-sl] ❌ $m $nm $c 품질 실패 — 기록하고 계속"; NF=$((NF+1)); }
      echo "[ys-sl] ✅ $m $nm $c 완료 $(date '+%m-%d %H:%M:%S')"
    done
  done
done
echo "########## [ys-sl] 전부 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
