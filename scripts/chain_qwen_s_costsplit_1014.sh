#!/bin/bash
# chain_qwen_s_costsplit_1014.sh — C안: Qwen3 s 손해를 기록 비용 / 주입 쪽 순효과로 나눔 (10-14).
#   새 워크로드(28시점, 통파일 s, 순서 고정 켬). 동시 수는 CS_CONC (기본 1).
#   새로 재는 것은 **기록만 팔**(ASTKV_MIRROR_RECORD_ONLY=1: 기록·매칭은 하고 주입·컷은 안 함) 3회뿐.
#   off·재사용 값은 10-13 결과(results/ttft_${M}_ys_<시점>_ssort_c<동시>/summary.json)를 그대로 쓴다.
#     근거: claim_connector.py·serve.sh·lib_ys_chain.sh 는 10-06 21:2x 이후 바뀌지 않았다.
#   날짜 차 점검: 맨 앞에 CS_CHECK 시점에서 off·재사용을 1회씩 다시 재서 10-13 값과 나란히 적는다(10-07 과 같은 방식).
#   분해: 기록 비용 = 기록만 − off / 주입 쪽 순효과(주입+컷 − 아낀 계산) = 재사용 − 기록만.
#   팔 구성·게이트는 09-28 실험 1(chain43b_0928.sh)과 같다 — 기록만 팔은 주입 0건이어야 통과.
# 시간(추정): 팔당 약 70초 → 기록만 84팔 + 점검 4팔 ≈ 1.7h (동시-1).
# ★GPU 사용 — 허락 후 기동. speed-server 전용(속도).
# 사용: [CS_MODEL=qwen|llama] [CS_CONC=1|4] [CS_MIRROR_TOK=...] nohup bash scripts/chain_qwen_s_costsplit_1014.sh >> results/costsplit_1014/chain.log 2>&1 &
# 집계: envs/vllm/bin/python scripts/agg_qwen_s_costsplit.py [동시]
set -u -o pipefail
ROOT=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$ROOT"
. scripts/lib_serverkill.sh
PY=$ROOT/envs/vllm/bin/python
CONC=${CS_CONC:-1}
REPS=${CS_REPS:-3}
CHECK=${CS_CHECK:-"django20 sympy18"}
SNAPS=${CS_SNAPS:-"django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"}
LOGDIR=$ROOT/results/costsplit_1014; mkdir -p "$LOGDIR"
M=${CS_MODEL:-qwen}; export ASTKV_MODEL=$M
CK=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=256 ASTKV_MIRROR_DEDUP=1
    ASTKV_MIRROR_TOK=${CS_MIRROR_TOK:-800000} ASTKV_CLAIM=1)

# arm <라벨> <워크로드> <게이트: 0=없음 1=주입>0 2=주입==0> <env...>
arm() {
  local label=$1 wl=$2 need=$3; shift 3
  echo "===== [$label] 기동 $(date +%H:%M:%S) ====="
  if ! env "$@" bash "$ROOT/scripts/serve.sh" off > "$LOGDIR/serve_$label.log" 2>&1; then
    echo "   ❌ [$label] 기동 실패"; tail -12 "$LOGDIR/serve_$label.log"; return 1
  fi
  rm -f "$ROOT/results/rag_ttft_$label.json"
  PROBE_MAX_TOKENS=1 ASTKV_ROOT=$ROOT "$PY" "$ROOT/scripts/rag_serve_probe.py" \
    "$label" "$wl" "$CONC" 2>&1 | tee "$LOGDIR/probe_$label.log" | grep -E "후반"
  if [ ! -s "$ROOT/results/rag_ttft_$label.json" ]; then
    echo "   ❌ [$label] 프로브 산출 없음"; tail -6 "$LOGDIR/probe_$label.log"; return 1
  fi
  cp "$HOME/vllm_serve_check.log" "$LOGDIR/server_$label.log" 2>/dev/null
  local ntb; ntb=$(grep -c "Traceback" "$LOGDIR/server_$label.log" 2>/dev/null); ntb=${ntb:-0}
  [ "$ntb" -ne 0 ] && { echo "   ❌ [$label] Traceback ${ntb}건"; return 1; }
  if [ "$need" != 0 ]; then
    local raw cnt tok
    raw=$(grep -o 'ckey [0-9,]*건/[0-9,]*tok' "$LOGDIR/server_$label.log" 2>/dev/null | tail -1)
    cnt=$(echo "$raw" | sed 's/ckey //; s/건.*//; s/,//g'); cnt=${cnt:-0}
    tok=$(echo "$raw" | sed 's/.*\///; s/tok//; s/,//g');   tok=${tok:-0}
    echo "$cnt $tok" > "$LOGDIR/inj_$label.txt"
    echo "   [$label] 주입 ${cnt}건 / ${tok} tok"
    if [ "$need" = 1 ] && { [ "$cnt" -eq 0 ] || [ "$tok" -eq 0 ]; }; then
      echo "   ❌ [$label] 주입 0 — 재사용 팔이 성립하지 않는다"; return 1; fi
    if [ "$need" = 2 ] && [ "$cnt" -ne 0 ]; then
      echo "   ❌ [$label] 기록만 팔인데 주입 ${cnt}건 — 손잡이가 안 먹었다"; return 1; fi
    if [ "$need" = 2 ] && ! grep -q "MIR_RECORD_ONLY" "$LOGDIR/server_$label.log"; then
      echo "   ❌ [$label] 기동 배너에 MIR_RECORD_ONLY 없음"; return 1; fi
  fi
  echo "   [$label] ✅ Traceback 0  $(date +%H:%M:%S)"
}

wl_of() { echo "$ROOT/data/traces/rag_bugloc_ys_${1}_ssortfin_open.jsonl"; }
NF=0
echo "########## [cs] $M s 비용 분해  동시-$CONC  반복 $REPS  시작 $(date '+%m-%d %H:%M:%S') ##########"
for nm in $CHECK; do
  [ -s "$ROOT/results/ttft_${M}_ys_${nm}_ssort_c${CONC}/summary.json" ] || { echo "[cs] ❌ 10-13 결과 없음: $nm 동시-$CONC"; exit 1; }
  arm "cs_${M}_${nm}_s_c${CONC}_chkoff" "$(wl_of $nm)" 0 || NF=$((NF+1))
  arm "cs_${M}_${nm}_s_c${CONC}_chkx0"  "$(wl_of $nm)" 1 "${CK[@]}" || NF=$((NF+1))
done
for nm in $SNAPS; do
  [ -s "$ROOT/results/ttft_${M}_ys_${nm}_ssort_c${CONC}/summary.json" ] || { echo "[cs] ❌ 10-13 결과 없음: $nm — 건너뜀"; NF=$((NF+1)); continue; }
  for r in $(seq 0 $((REPS-1))); do
    lab="cs_${M}_${nm}_s_c${CONC}_r${r}rec"
    [ "${CS_SKIP_DONE:-1}" = 1 ] && [ -s "$ROOT/results/rag_ttft_$lab.json" ] && [ -s "$LOGDIR/inj_$lab.txt" ] && { echo "[cs] ⏭ $lab 있음"; continue; }
    arm "$lab" "$(wl_of $nm)" 2 "${CK[@]}" ASTKV_MIRROR_RECORD_ONLY=1 || { echo "[cs] ❌ $lab 실패 — 기록하고 계속"; NF=$((NF+1)); }
  done
  echo "[cs] ✅ $nm 완료 $(date '+%m-%d %H:%M:%S')"
done
astkv_kill_servers 2>&1 | tail -1
echo "########## [cs] 전부 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}팔 ##########"
"$PY" "$ROOT/scripts/agg_qwen_s_costsplit.py" "$CONC" "$M" 2>&1 | tee "$LOGDIR/summary_${M}_c${CONC}.txt"
