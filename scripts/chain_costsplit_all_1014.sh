#!/bin/bash
# chain_costsplit_all_1014.sh — C안 + 확장 1·2 를 이어서 (10-14, 사용자 허락).
#   ① Qwen3 s 동시-1  ② Llama s 동시-1 (확장 1)  ③ Qwen3 s 동시-4 (확장 2). 약 5시간 15분.
# 사용(speed-server): nohup bash scripts/chain_costsplit_all_1014.sh >> results/costsplit_1014/chain.log 2>&1 &
set -u
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
for spec in "qwen 1" "llama 1" "qwen 4"; do
  set -- $spec
  echo "########## [cs-all] ▶ $1 s 동시-$2 시작 $(date '+%m-%d %H:%M:%S') ##########"
  CS_MODEL=$1 CS_CONC=$2 bash scripts/chain_qwen_s_costsplit_1014.sh
  echo "########## [cs-all] ■ $1 s 동시-$2 끝 $(date '+%m-%d %H:%M:%S') ##########"
done
echo "########## [cs-all] 전부 끝 $(date '+%m-%d %H:%M:%S') ##########"
