#!/bin/bash
# serve.sh — launch the vLLM OpenAI server used in all ReCoSpan experiments.
#
#   bash scripts/serve.sh off                         # baseline: vLLM + prefix caching only
#   ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=256 \
#   ASTKV_MIRROR_DEDUP=1 ASTKV_MIRROR_TOK=800000 ASTKV_CLAIM=1 \
#     bash scripts/serve.sh off                       # ReCoSpan (paper default)
#   ASTKV_MODEL=llama bash scripts/serve.sh off       # model alias: qwen | llama | mistral | <path>
#   ASTKV_DRYRUN=1 bash scripts/serve.sh off          # print the launch command only
#
# The single positional argument is kept as "off" for compatibility with the
# experiment drivers (run_ttft_ab.sh, run_quality_512.sh, chain_*.sh); ReCoSpan
# itself is switched on by ASTKV_TIER=mirror, which registers the KV connector
# recospan/claim_connector.py. ASTKV_CLAIM=1 enables the mid-prefill span
# injection that needs patches/vllm_scheduler.patch.
#
# Server log: $HOME/vllm_serve_check.log (truncated on every launch; the drivers
# copy it into the result folder and read injection counts from it).
set -u

MODE=${1:-}
if [ "$MODE" != "off" ]; then
  echo "usage: [ASTKV_TIER=mirror ...] bash scripts/serve.sh off"; exit 1
fi

ROOT=${ASTKV_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=$ROOT/envs/vllm/bin/python
LOG=$HOME/vllm_serve_check.log
PORT=18000

# --- model ------------------------------------------------------------------------
MODEL_PATH=$(ASTKV_ROOT=$ROOT "$PY" "$ROOT/scripts/model_select.py") || exit 1
read -r MODEL_TYPE IS_MOE MPE <<< "$("$PY" - "$MODEL_PATH" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1] + '/config.json'))
mt = c.get('model_type', '')
moe = ('moe' in mt) or bool(c.get('num_experts') or c.get('num_local_experts'))
print(mt, int(moe), int(c.get('max_position_embeddings', 131072)))
EOF
)"
MAX_LEN=$(( MPE < 131072 ? MPE : 131072 ))
EP_ARG=""; [ "$IS_MOE" = 1 ] && EP_ARG="--enable-expert-parallel"
case "$MODEL_TYPE" in
  qwen3_moe) PARSER=qwen3_coder ;;
  mistral)   PARSER=mistral ;;
  llama)     PARSER=llama3_json ;;
  *) echo "model_type=$MODEL_TYPE is not one of the evaluated models (qwen3_moe|llama|mistral)"; exit 1 ;;
esac
MNBT=${ASTKV_MNBT:-8192}
PREFIX_ARG=""; [ "${ASTKV_PREFIX_CACHE:-on}" = "off" ] && PREFIX_ARG="--no-enable-prefix-caching"
GPU_UTIL_ARG=""; [ -n "${ASTKV_GPU_UTIL:-}" ] && GPU_UTIL_ARG="--gpu-memory-utilization ${ASTKV_GPU_UTIL}"

# --- ReCoSpan connector -----------------------------------------------------------
TIER=${ASTKV_TIER:-off}
CLAIM=${ASTKV_CLAIM:-0}
CONNECTOR_ARGS=(); CONN_ENV=()
if [ "$TIER" = "mirror" ]; then
  CONNECTOR_ARGS=(--kv-transfer-config
    '{"kv_connector":"AstkvClaimConnector","kv_connector_module_path":"recospan.claim_connector","kv_role":"kv_both"}')
  CONN_ENV=(ASTKV_TIER=mirror
            "ASTKV_MIRROR_TOK=${ASTKV_MIRROR_TOK:-440000}"
            "ASTKV_MIRROR_SEL=${ASTKV_MIRROR_SEL:-all}"
            "ASTKV_MIRROR_CKEY=${ASTKV_MIRROR_CKEY:-off}"
            "ASTKV_CKEY_MIN=${ASTKV_CKEY_MIN:-1024}"
            "ASTKV_MIRROR_DEDUP=${ASTKV_MIRROR_DEDUP:-0}"
            "ASTKV_MIRROR_RECORD_ONLY=${ASTKV_MIRROR_RECORD_ONLY:-0}"
            "ASTKV_CKEY_TRIM=${ASTKV_CKEY_TRIM:-0}" "ASTKV_CKEY_TAIL=${ASTKV_CKEY_TAIL:-0}"
            "ASTKV_CKEY_SPAN=${ASTKV_CKEY_SPAN:-0}" "ASTKV_CKEY_GAP=${ASTKV_CKEY_GAP:-0}"
            "ASTKV_TIMING=${ASTKV_TIMING:-0}" "ASTKV_MIRROR_DECODE=${ASTKV_MIRROR_DECODE:-1}"
            "ASTKV_GBUF_SLOTS=${ASTKV_GBUF_SLOTS:-4}" "ASTKV_RING_SLOTS=${ASTKV_RING_SLOTS:-16}"
            "ASTKV_FLUSH_THREADS=${ASTKV_FLUSH_THREADS:-4}" "ASTKV_RECOMP=${ASTKV_RECOMP:-0}")
  [ "$CLAIM" = "1" ] && CONN_ENV+=(ASTKV_CLAIM=1)
elif [ "$CLAIM" = "1" ]; then
  echo "ASTKV_CLAIM=1 requires ASTKV_TIER=mirror"; exit 1
fi

echo "== model: $MODEL_PATH (model_type=$MODEL_TYPE moe=$IS_MOE ctx=$MPE)"
echo "   parser=$PARSER ${EP_ARG:-(no EP)} max-model-len=$MAX_LEN mnbt=$MNBT connector=${TIER} claim=${CLAIM}"
if [ "${ASTKV_DRYRUN:-0}" = "1" ]; then
  echo "$PY -m vllm.entrypoints.openai.api_server --model $MODEL_PATH --tool-call-parser $PARSER $EP_ARG" \
       "--tensor-parallel-size 2 --max-model-len $MAX_LEN --max-num-batched-tokens $MNBT $PREFIX_ARG" \
       "${CONNECTOR_ARGS[*]:-}"
  exit 0
fi

# --- stop any previous server from this tree --------------------------------------
ASTKV_PY=$PY
. "$(dirname "${BASH_SOURCE[0]}")/lib_serverkill.sh"
astkv_kill_servers
for _ in $(seq 40); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1)
  [ "${used:-0}" -lt 2000 ] && break
  sleep 3
done
if [ "${used:-0}" -ge 2000 ]; then
  echo "   warning: GPU still holds ${used} MiB (a process outside this tree?)"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>/dev/null | head -5
fi

# --- launch -----------------------------------------------------------------------
: > "$LOG"
# envs/vllm/bin must be on PATH: torch inductor looks for 'ninja' there.
( cd "$HOME" && \
  env ${CONN_ENV[@]+"${CONN_ENV[@]}"} \
  PYTHONPATH=$ROOT:$ROOT/deps/vllm \
  PATH="$ROOT/envs/vllm/bin:$PATH" \
  nohup "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --tool-call-parser "$PARSER" \
    $EP_ARG \
    --tensor-parallel-size 2 \
    --max-model-len "$MAX_LEN" \
    --max-num-batched-tokens "$MNBT" \
    $PREFIX_ARG \
    $GPU_UTIL_ARG \
    ${CONNECTOR_ARGS[@]+"${CONNECTOR_ARGS[@]}"} \
    --port "$PORT" > "$LOG" 2>&1 & )

waited=0
until curl -sf "http://localhost:$PORT/v1/models" -o /dev/null 2>/dev/null; do
  if ! astkv_server_alive; then
    echo "server died — see $LOG"; tail -20 "$LOG"; exit 1
  fi
  sleep 5; waited=$((waited+5))
  [ $waited -ge 1200 ] && { echo "startup timeout"; exit 1; }
done
echo "   ready (${waited}s)"

served=$(curl -sf "http://localhost:$PORT/v1/models" | "$PY" -c \
  'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
if [ "$served" != "$MODEL_PATH" ]; then
  echo "   served model mismatch: requested $MODEL_PATH, serving ${served:-?}"; exit 1
fi

if [ "$TIER" = "mirror" ]; then
  # one connector in the scheduler process and one per worker rank
  n_conn=$(grep -c "ASTKV CLAIM] connector 생성" "$LOG" || true)
  if [ "${n_conn:-0}" -lt 2 ]; then
    echo "   connector registration failed (found $n_conn creation lines in $LOG)"; exit 1
  fi
  echo "   ReCoSpan connector active ($n_conn instances)"
fi
