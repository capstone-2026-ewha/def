#!/bin/bash
# 10-06 새 워크로드 조립 판·절제 — chain_ys_sl_1006.sh 가 끝나면 자동 시작.
#  (10-06 사용자 지시: 시간이 없어 순서 고정 끈 섞기 판은 재지 않는다 — 순서 고정은 면담에서 항상 켜기로 결정)
#  스니펫 정렬(정답 강제 없는 조립) · LlamaIndex 정렬(실제 RAG 프레임워크) × s/m/l
# 28시점 × Qwen·Llama × 속도·품질. 조건은 lib_ys_chain.sh (m 판과 같음). 실패해도 기록하고 계속.
# 선행 방식 비교는 별도 체인(chain_prior_ys_1019.sh).
set -u -o pipefail
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
while pgrep -f "[c]hain_ys_sl_1006" >/dev/null; do sleep 60; done
echo "[ys-var] s·l 체인 종료 확인 $(date '+%m-%d %H:%M:%S')"
SNAPS="django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"
ys_preflight || exit 1
NF=0
run() { local c=$1 v=$2 lab=$3
  for m in qwen llama; do for nm in $SNAPS; do
    ys_speed   $m $nm $c $v || { echo "[ys-var] ❌ $lab $m $nm 속도 실패 — 기록하고 계속"; NF=$((NF+1)); }
    ys_quality $m $nm $c $v || { echo "[ys-var] ❌ $lab $m $nm 품질 실패 — 기록하고 계속"; NF=$((NF+1)); }
    echo "[ys-var] ✅ $lab $m $nm 완료 $(date '+%m-%d %H:%M:%S')"
  done; done; }
echo "[ys-var] 시작 $(date '+%m-%d %H:%M:%S')"
# 10-06: 그림이 국내 원고처럼 세 조립 × s/m/l 이 되도록 s·l 도 잰다. 그림의 핵심 칸부터 — m → l → s.
run bmm sortfin "스니펫정렬 m"
run lim sortfin "LlamaIndex정렬 m"
run bml sortfin "스니펫정렬 l"
run lil sortfin "LlamaIndex정렬 l"
run bms sortfin "스니펫정렬 s"
run lis sortfin "LlamaIndex정렬 s"
echo "########## [ys-var] 전부 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
