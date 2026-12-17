#!/bin/bash
# 10-02 새 워크로드 m 판 전체 — 28시점 × Qwen·Llama × 속도·품질 (정렬 판 = 본표).
# 본표 시점 범위와 무관하게 필요한 칸만 잰다.
# 문제 많은 시점부터. Qwen django20 m 은 10-01 시험 측정(같은 조건)으로 완료 → 건너뜀.
# 조건은 lib_ys_chain.sh 에 고정(속도 동시 4·3회, 품질 순차·1536), 셀마다 결과에서 조건 재확인, 실패 시 중단.
set -u -o pipefail
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
SNAPS="django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"
ys_preflight || exit 1
echo "[ys-m] 시작 $(date '+%m-%d %H:%M:%S')"
for m in qwen llama; do
  for nm in $SNAPS; do
    [ "$m/$nm" = qwen/django20 ] && { echo "[ys-m] qwen django20 m — 10-01 시험 측정으로 완료, 건너뜀"; continue; }
    ys_speed   $m $nm m || { echo "[ys-m] ❌ 체인 중단 ($m $nm 속도)"; exit 1; }
    ys_quality $m $nm m || { echo "[ys-m] ❌ 체인 중단 ($m $nm 품질)"; exit 1; }
    echo "[ys-m] ✅ $m $nm 완료 $(date '+%m-%d %H:%M:%S')"
  done
done
echo "########## [ys-m] 전부 끝 $(date '+%m-%d %H:%M:%S') ##########"
