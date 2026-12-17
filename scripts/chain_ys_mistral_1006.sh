#!/bin/bash
# 10-06 새 워크로드 Mistral s — 국내 원고처럼 세 조립(통파일 s / 스니펫 bms / LlamaIndex lis) × 28시점 × 속도·품질, 정렬 판.
# Mistral 은 문맥 창 32k 라 s 만. chain_ys_var_1006.sh 가 끝나면 자동 시작. 실패해도 기록하고 계속.
set -u -o pipefail
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
while ps -eo args | awk '$1=="/bin/bash" && $2 ~ /chain_ys_(sl|var)_1006/' | grep -q .; do sleep 60; done
echo "[ys-mis] 앞 체인 종료 확인 $(date '+%m-%d %H:%M:%S')"
SNAPS="django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"
ys_preflight || exit 1
NF=0
for c in s bms lis; do for nm in $SNAPS; do
  ys_speed   mistral $nm $c || { echo "[ys-mis] ❌ $nm $c 속도 실패 — 기록하고 계속"; NF=$((NF+1)); }
  ys_quality mistral $nm $c || { echo "[ys-mis] ❌ $nm $c 품질 실패 — 기록하고 계속"; NF=$((NF+1)); }
  echo "[ys-mis] ✅ mistral $nm $c 완료 $(date '+%m-%d %H:%M:%S')"
done; done
echo "########## [ys-mis] 전부 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
