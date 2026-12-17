#!/bin/bash
# 10-02 새 워크로드 '문맥 없이' 판별 — Qwen, Llama, Mistral 각 한 번 (1,019문제, 순차, 생성 상한 1536).
# 산출 results/rag_text_<모델>_ys_closedoff.json — 기존 Lite 판 파일은 건드리지 않는다(시작 전 md5 를
# results/closedbook_lite_md5_1002.txt 에 남김, 끝나고 대조).
set -u -o pipefail
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
ys_preflight || exit 1
for m in qwen llama mistral; do ys_closed $m || { echo "[ys-closed] ❌ $m 실패 — 체인 중단"; exit 1; }; done
md5sum -c results/closedbook_lite_md5_1002.txt
echo "########## [ys-closed] 전부 끝 $(date '+%m-%d %H:%M:%S') ##########"
