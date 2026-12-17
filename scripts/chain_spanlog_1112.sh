#!/bin/bash
# chain_spanlog_1112.sh — 11-12 계측 실행 (DAC III-B/III-C 근거). ★GPU, speed-server.
# 칸마다 서버를 새로 띄워 (1) off 팔: 엔진 스텝 수(/metrics), (2) 재사용 팔 + ASTKV_SPANLOG=1: 요청별 구간·스텝·조회 시간·소스 요청,
# 그리고 재사용 팔 동안 vLLM 프로세스 RSS(5초 간격, /proc/<pid>/exe 기준)를 남긴다.
# 조건은 본표와 같다(동시-4, max_tokens=1, CKEY_MIN=256, 미러 80만, DEDUP=1, CLAIM=1). 단 1회만 재고, SPANLOG 가 로그를 찍으므로 여기서 나온 TTFT 는 쓰지 않는다.
# 사용: SL_MODELS="qwen llama" SL_SIZES="s m l" SL_SNAPS="..." [SL_EXTRA="ASTKV_TIMING=1"] [SL_TAG=_t] nohup bash scripts/chain_spanlog_1112.sh >> results/spanlog_1112/chain.log 2>&1 &
set -u
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_serverkill.sh
. scripts/lib_gpu_settle.sh 2>/dev/null || true
PY=$R/envs/vllm/bin/python; OUT=$R/results/spanlog_1112; mkdir -p "$OUT"
MODELS=${SL_MODELS:-"qwen llama"}; SIZES=${SL_SIZES:-"m s l"}; TAGX=${SL_TAG:-}
SNAPS=${SL_SNAPS:-"django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"}
ARMS=${SL_ARMS:-"rec x0"}   # 11-12: vLLM /metrics 의 iteration 지표는 요청 수만 세어 off 스텝 수로 못 씀 → rec 팔로 대체
CK_ENV=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=${SL_CKEY_MIN:-256} ASTKV_MIRROR_DEDUP=${SL_DEDUP:-1} ASTKV_MIRROR_TOK=800000 ASTKV_CLAIM=1 ASTKV_SPANLOG=1 ASTKV_FILL_LOG_EVERY=1 ${SL_EXTRA:-})

rss_start() { local f=$1
  ( while true; do tot=0; mx=0
      for p in $(for q in /proc/[0-9]*; do readlink -f $q/exe 2>/dev/null | grep -q "^${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/envs/vllm/" && basename $q; done); do
        r=$(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null); r=${r:-0}; tot=$((tot + r)); [ "$r" -gt "$mx" ] && mx=$r
      done
      echo "$(date +%s) $tot $mx" >> "$f"; sleep 5
    done ) > /dev/null 2>&1 < /dev/null & echo $!; }

arm() { local label=$1 wl=$2; shift 2
  echo "===== [$label] 기동 $(date '+%m-%d %H:%M:%S') ====="
  if ! env "$@" bash "$R/scripts/serve.sh" off > "$OUT/serve_$label.log" 2>&1; then echo "   ❌ [$label] 기동 실패"; tail -8 "$OUT/serve_$label.log"; return 1; fi
  rm -f "$R/results/rag_ttft_$label.json"
  PROBE_MAX_TOKENS=1 ASTKV_ROOT=$R "$PY" "$R/scripts/rag_serve_probe.py" "$label" "$wl" 4 > "$OUT/probe_$label.log" 2>&1
  [ -s "$R/results/rag_ttft_$label.json" ] || { echo "   ❌ [$label] 프로브 산출 없음"; tail -6 "$OUT/probe_$label.log"; return 1; }
  curl -s "http://localhost:${ASTKV_PORT:-18000}/metrics" | grep -E "^vllm:(iteration_tokens_total|request_success_total|prompt_tokens_total|time_to_first_token_seconds_(sum|count))" > "$OUT/metrics_$label.txt"
  cp "$HOME/vllm_serve_check.log" "$OUT/server_$label.log" 2>/dev/null
  local ntb; ntb=$(grep -c "Traceback" "$OUT/server_$label.log" 2>/dev/null); ntb=${ntb:-0}
  [ "$ntb" -ne 0 ] && { echo "   ❌ [$label] Traceback ${ntb}건"; return 1; }
  grep -a "\[SPANLOG\]" "$OUT/server_$label.log" | sed 's/^.*\[SPANLOG\] //' > "$OUT/spanlog_$label.jsonl"
  grep -a -E "ASTKV (LOADTIME|TIMING|MIRROR FILL)|evict" "$OUT/server_$label.log" | tail -400 > "$OUT/timing_$label.txt"
  gzip -f "$OUT/server_$label.log"
  echo "   [$label] ✅ spanlog $(wc -l < "$OUT/spanlog_$label.jsonl")줄  metrics $(wc -l < "$OUT/metrics_$label.txt")줄"
}

NF=0
echo "########## [spanlog] 시작 $(date '+%m-%d %H:%M:%S')  모델 [$MODELS] 길이 [$SIZES] 시점 $(echo $SNAPS | wc -w) 팔 [$ARMS] extra [${SL_EXTRA:-}] ##########"
for m in $MODELS; do for sz in $SIZES; do for s in $SNAPS; do
  wl=$R/data/traces/rag_bugloc_ys_${s}_${sz}sortfin_open.jsonl; [ -f "$wl" ] || { echo "❌ 워크로드 없음 $wl"; NF=$((NF+1)); continue; }
  export ASTKV_MODEL=$m
  for a in $ARMS; do
    label=sl${TAGX}_${m}_${s}_${sz}_$a
    [ -s "$OUT/metrics_$label.txt" ] && { echo "⏭ $label 있음"; continue; }
    if [ "$a" = off ]; then arm "$label" "$wl" || NF=$((NF+1))
    elif [ "$a" = rec ]; then arm "$label" "$wl" "${CK_ENV[@]}" ASTKV_MIRROR_RECORD_ONLY=1 || NF=$((NF+1))   # 기록만·주입 없음: 청크를 끊지 않으므로 재사용 없는 경우의 요청별 스텝 수
    else rp=$(rss_start "$OUT/rss_$label.log"); arm "$label" "$wl" "${CK_ENV[@]}" || NF=$((NF+1)); kill $rp 2>/dev/null; fi
  done
done; done; done
astkv_kill_servers 2>&1 | tail -1
echo "########## [spanlog] 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
