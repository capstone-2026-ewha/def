#!/bin/bash
# chain_ys_qwen_off_srv2_1025.sh — 새 서버(accuracy-server) 전용: Qwen3 순서 고정 **끔** 정답률, 통파일 m·l (10-25).
#   왜: DAC 아웃라인 4.5 "순서 고정의 효과" 가 Llama 결과뿐(chain_ys_llama_off_srv2_1008.sh, 10-07 면담 "Llama 만").
#       기여 1 에 "순서 고정은 독립 기법" 이라 써서 두 번째 모델이 필요. Qwen3 는 본표 손실이 작아(−0.4~−0.5%p)
#       끔에서 손실이 커지면 기법이 두 모델에서 통하는 것, 안 변하면 "손상이 큰 모델에서 효과" 로 범위를 좁힌다.
#   조건: 본표 정답률과 같음(lib_ys_chain: 순차·생성 1536), 워크로드만 섞기 판(fin). 비교 대상 켬 판 정답률은 이미 있음.
#   결과: results/score_git/qwen_ys_<시점>_{m,l}x0.json (켬 판은 qwen_ys_<시점>_{m,l}sortx0.json).
#   예상: Llama 10-08 실측(통파일 l 4.0h, m 2.5h) 기준 약 5~7시간.
# 사용(새 서버): CUDA_HOME 은 스크립트가 설정.
#   nohup bash scripts/chain_ys_qwen_off_srv2_1025.sh >> results/yearsnap/chain_ys_qwen_off_srv2_1025.log 2>&1 &
set -u -o pipefail
[ -d /usr/local/cuda-13.0 ] && export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}   # FlashInfer JIT needs a recent nvcc for RTX 5090 (sm_120)
export YS_SKIP_DONE=1
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
. scripts/lib_gpu_settle.sh
SNAPS="django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"
ys_preflight || exit 1
echo "[ys-off-qwen] 시작 $(date '+%m-%d %H:%M:%S')"
NF=0
for c in m l; do for nm in $SNAPS; do
  gpu_settle || exit 1
  ys_quality qwen $nm $c fin || { echo "[ys-off-qwen] ❌ qwen $nm ${c} 끔 품질 실패 — 기록하고 계속"; NF=$((NF+1)); }
  echo "[ys-off-qwen] ✅ qwen $nm ${c} 끔 완료 $(date '+%m-%d %H:%M:%S')"
done; done
echo "########## [ys-off-qwen] 전부 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
