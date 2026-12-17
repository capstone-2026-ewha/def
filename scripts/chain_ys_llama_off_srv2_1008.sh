#!/bin/bash
# chain_ys_llama_off_srv2_1008.sh — 새 서버(accuracy-server) 전용: Llama 순서 고정 **끔** 정답률 (10-08 확정).
#   근거: 10-07 면담 "정답률 손해가 큰 칸만, Llama 에서만, 원인을 알아보는 용도, 본표는 켬 기준".
#   git 판 Llama(185문제)에서 끔 손해가 크고 켬이 막은 칸만 고름:
#     통파일 l 118→99(−19, p=0.003) / 켬 −4 · 통파일 m −13(p=0.041) / 켬 −2 · 스니펫 l −13(p=0.024) / 켬 0 · LlamaIndex l −8(p=0.057) / 켬 0
#   제외: 통파일 s(켬도 −16 → 순서 탓 아님), 스니펫 s·m, LlamaIndex s·m(유의하지 않음). Qwen 끔은 재지 않음(10-07 면담).
# 범위: 위 네 칸 × 28시점, 정답률만(속도 아님 → PCIe x8 무관). 비교 대상 켬 판 정답률은 이미 있음(통파일 m·l) / 본표 정답률 체인이 잼(스니펫 l·LlamaIndex l).
# 예상: 통파일 l 4.0 + 스니펫 l 4.0 + LlamaIndex l 4.0 + 통파일 m 2.5 = 약 14.5h
# 순서: 앞 정답률 체인(chain_ys_quality_srv2_1008)과 MoE 체인(chain_moe_*)이 끝나기를 기다렸다가 시작(GPU 겹침 방지).
#   면담 우선순위는 MoE > 순서 고정 끔. MoE 정답률 체인이 아직 없으면 이 체인이 먼저 돈다 — MoE 를 먼저 하려면 이걸 늦게 띄울 것.
# 사용(새 서버): nohup bash scripts/chain_ys_llama_off_srv2_1008.sh >> results/yearsnap/chain_ys_llama_off_srv2_1008.log 2>&1 &
set -u -o pipefail
[ -d /usr/local/cuda-13.0 ] && export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}   # FlashInfer JIT needs a recent nvcc for RTX 5090 (sm_120)
export YS_SKIP_DONE=1
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
while ps -eo args | awk '$1 ~ /bash$/ && $2 ~ /chain_(ys_quality_srv2_1008|moe_)/' | grep -q .; do sleep 60; done
echo "[ys-off] 앞 체인 종료 확인 $(date '+%m-%d %H:%M:%S')"
SNAPS="django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"
ys_preflight || exit 1
NF=0
for c in l bml lil m; do for nm in $SNAPS; do
  ys_quality llama $nm $c fin || { echo "[ys-off] ❌ llama $nm ${c} 끔 품질 실패 — 기록하고 계속"; NF=$((NF+1)); }
  echo "[ys-off] ✅ llama $nm ${c} 끔 완료 $(date '+%m-%d %H:%M:%S')"
done; done
echo "########## [ys-off] 전부 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
