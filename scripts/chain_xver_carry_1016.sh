#!/bin/bash
# chain_xver_carry_1016.sh — 코드 변경 실험: 같은 저장소의 시점을 시간 순으로 이어, 캐시를 비우지 않고 잰다 (10-16).
#
# 왜: 본표는 시점마다 서버·미러를 새로 시작한다(run_ttft_ab.sh). 그래서 "다음 시점의 같은 파일이 조금 바뀐"
#   상황이 측정에 없다. 워크로드 계산(scripts/xver_reuse.py, 10-14)으로는 이웃 시점 사이 재사용 가능 비율이
#   파일 단위 4% / 우리 내용 매칭(≥256) 42%. 이게 실제 TTFT 이득으로 나오는지 본다. 10-16 확정.
#
# 무엇을: 저장소 하나 = 체인 하나. 팔(off / x0)마다 서버를 **한 번만** 띄우고 그 저장소의 시점들을 날짜 순으로
#   이어 보낸다. off 도 같은 방식으로 잇는다(vLLM 접두사 캐시도 시점을 넘어 남으므로 같은 조건).
#   시점마다 프로브 1회 = 결과 파일 1개(rag_ttft_<라벨>.json), 주입량은 서버 누적 카운터의 차이로 시점별로 뗀다.
#
# 조건(본표와 같음 — 바꾸지 말 것): 통파일 m 정렬 판(msortfin), 동시-4, max_tokens=1, 3회 반복,
#   재사용 팔 env = run_ttft_ab.sh CK_ENV 와 같음(CKEY_MIN=256, MIRROR_TOK=800000, DEDUP=1, CLAIM=1, ckey rot).
#   다른 것은 "서버를 시점마다 다시 띄우지 않는다" 하나뿐.
#
# 비교: 각 시점의 (x0 이어서 − off 이어서) 를 본표(시점마다 새로 시작)의 같은 시점 값과 나란히 놓는다.
#   체인 첫 시점은 본표와 조건이 같으므로 값이 본표와 비슷해야 한다(점검용).
#   주지표는 본표와 같은 후반 절반 평균, 이어 재기의 효과는 앞 절반(시점 시작부)에 더 크므로 전체 평균도 같이 낸다.
#
# 미러 80만 토큰은 본표 값 그대로. django m 한 시점이 약 45만 토큰이라 체인이 길면 앞 시점 것이 밀려난다 —
#   그것도 실제 조건이므로 늘리지 않는다(XC_MIRROR_TOK 로만 바꿀 수 있음, 바꾸면 결과 이름에 붙는다).
#
# 체인(10-14 xver_reuse 의 시점 쌍과 같음, 날짜 순):
#   django  19 20 21 22 23   (5)    sympy 17 18 19 20 21 22 (6)
#   pytest  19 20 21 22      (4)    sphinx 20 21 22         (3)     → 18시점
#   (django·sympy·pytest·sphinx 범위. matplotlib·scikitlearn 은 넣지 않음)
#
# 시간(추정): 18시점 = 요청 약 770개(django 470·sympy 188·sphinx 67·pytest 48). 본표 m(28시점·1,019요청·2팔·3회)이
#   모델당 약 5.5시간이었으므로 비례로 모델당 약 4시간(기동은 168회 → 24회로 줄어듦).
#   Qwen3·Llama 두 모델이면 약 8시간.
#
# ★GPU 사용 — 허락 후 기동. speed-server 전용(속도는 한 서버에서만).
# 사용: [XC_MODELS="qwen llama"] [XC_REPOS="django sympy pytest sphinx"] [XC_REPS=3] \
#       nohup bash scripts/chain_xver_carry_1016.sh >> results/xver_carry_1016/chain.log 2>&1 &
# 시험(짧게): XC_MODELS=llama XC_REPOS=sphinx XC_REPS=1 bash scripts/chain_xver_carry_1016.sh
# 집계: envs/vllm/bin/python scripts/agg_xver_carry.py
set -u -o pipefail
ROOT=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$ROOT"
. scripts/lib_serverkill.sh
. scripts/lib_gpu_settle.sh      # 10-17: 팔 사이 GPU 비움 확인 (accuracy-server 워커 잔존 사고)
PY=$ROOT/envs/vllm/bin/python

MODELS=${XC_MODELS:-"qwen llama"}
REPOS=${XC_REPOS:-"django sympy pytest sphinx"}
REPS=${XC_REPS:-3}
CONC=4
MT=1
MTOK=${XC_MIRROR_TOK:-800000}
DEDUP=${XC_DEDUP:-1}     # 10-17 진단용: 0 = 이미 인덱스에 있는 내용도 기록 (본표는 1)
SUF=""; [ "$MTOK" != 800000 ] && SUF="_mt$MTOK"; [ "$DEDUP" != 1 ] && SUF="${SUF}_dedup$DEDUP"
# 10-17 ②-b: 선행 방법 팔. XC_ARMS="off lego16 lego32 lego0 cb1k cbdev" 처럼 준다(기본은 예전과 같은 off x0).
#   선행 팔은 미러가 아니라 청크 저장소(ASTKV_CHUNK=1) — 서버를 한 번 띄운 채 시점을 이어 가므로 청크 저장소도
#   시점을 넘어 유지된다(내용이 같은 파일 = 같은 청크 번호 → 재사용, 바뀐 파일 → 새로 compile).
#   프로브는 시점마다 새 프로세스라 PROBE_CHUNK_STATE 파일로 compile 기록을 이어 준다.
#   CacheBlend 는 본표 조건에서 만든 구간 파일(results/prior_ys_1017/cbrecomp_<모델>_<시점>_<팔>.json)을 그대로 쓴다 —
#   같은 내용의 청크는 언제 compile 해도 같은 KV 라 편차도 같다. 파일이 없으면 시작 전에 멈춘다.
#   XC_TAG 는 결과 폴더·라벨 구분자(예: _prior). off 를 같은 실행에서 다시 재기 위해 기존 결과와 섞지 않는다.
ARMS=${XC_ARMS:-"off x0"}
SUF="${SUF}${XC_TAG:-}"
OUT=$ROOT/results/xver_carry_1016$SUF; mkdir -p "$OUT"

declare -A CHAIN=(
  [django]="django19 django20 django21 django22 django23"
  [sympy]="sympy17 sympy18 sympy19 sympy20 sympy21 sympy22"
  [pytest]="pytest19 pytest20 pytest21 pytest22"
  [sphinx]="sphinx20 sphinx21 sphinx22"
)
CK_ENV=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=256
        ASTKV_MIRROR_DEDUP=$DEDUP ASTKV_MIRROR_TOK=$MTOK ASTKV_CLAIM=1)
CHK_BASE=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CHUNK=1 ASTKV_CHUNK_TOK=$MTOK ASTKV_CLAIM=1 ASTKV_FILL_LOG_EVERY=1)
# 팔별 서버 env(SENV)와 시점별 클라이언트 env(CENV) — chain_prior_ys_1017.sh 와 같은 정의
arm_senv() {
  case $1 in
    off) SENV=() ;;
    x0)  SENV=("${CK_ENV[@]}") ;;
    lego16|lego32|cb1k|cbdev) SENV=("${CHK_BASE[@]}" ASTKV_RECOMP=1) ;;
    lego0) SENV=("${CHK_BASE[@]}") ;;
    *) echo "❌ 모르는 팔 $1"; return 1 ;;
  esac
}
arm_cenv() {   # <팔> <모델> <시점> <청크 기록 파일>
  case $1 in
    off|x0) CENV=() ;;
    lego16) CENV=(PROBE_CHUNK=1 PROBE_FRONT_K=16 "PROBE_CHUNK_STATE=$4") ;;
    lego32) CENV=(PROBE_CHUNK=1 PROBE_FRONT_K=32 "PROBE_CHUNK_STATE=$4") ;;
    lego0)  CENV=(PROBE_CHUNK=1 PROBE_CHUNK_DUMMY=3 "PROBE_CHUNK_STATE=$4") ;;
    cb1k|cbdev) CENV=(PROBE_CHUNK=1 "PROBE_RECOMP_FILE=$ROOT/results/prior_ys_1017/cbrecomp_${2}_${3}_$1.json" "PROBE_CHUNK_STATE=$4") ;;
  esac
}

# 시작 전 점검: GPU 가 비어 있어야 한다(다른 체인과 겹치면 둘 다 무효 — 10-01 충돌).
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
[ "${used:-0}" -gt 1000 ] && { echo "❌ GPU 사용 중 (${used} MiB) — 다른 측정이 도는지 확인"; exit 1; }
for repo in $REPOS; do
  [ -n "${CHAIN[$repo]:-}" ] || { echo "❌ 모르는 저장소 $repo"; exit 1; }
  for s in ${CHAIN[$repo]}; do
    [ -f "$ROOT/data/traces/rag_bugloc_ys_${s}_msortfin_open.jsonl" ] || { echo "❌ 워크로드 없음 $s"; exit 1; }
    for a in $ARMS; do
      arm_senv "$a" > /dev/null || exit 1
      case $a in cb1k|cbdev) for m in $MODELS; do
        [ -s "$ROOT/results/prior_ys_1017/cbrecomp_${m}_${s}_$a.json" ] || { echo "❌ CacheBlend 구간 파일 없음 cbrecomp_${m}_${s}_$a.json — 본표 조건 선행 비교(cb 팔)가 먼저 만들어야 함"; exit 1; }
      done ;; esac
    done
  done
done

inj_now() {   # 서버 기동 이후 누적 주입 "건 tok" (없으면 0 0)
  local raw cnt tok
  raw=$(grep -o 'ckey [0-9,]*건/[0-9,]*tok' "$HOME/vllm_serve_check.log" 2>/dev/null | tail -1)
  cnt=$(echo "$raw" | sed 's/ckey //; s/건.*//; s/,//g'); tok=$(echo "$raw" | sed 's/.*\///; s/tok//; s/,//g')
  echo "${cnt:-0} ${tok:-0}"
}

# chain_arm <모델> <저장소> <반복> <off|x0>
chain_arm() {
  local m=$1 repo=$2 r=$3 arm=$4 base="xc${SUF}_${1}_${2}_r${3}${4}"
  gpu_settle || return 1
  echo "===== [$base] 기동 $(date '+%m-%d %H:%M:%S') ====="
  arm_senv "$arm" || return 1
  local envs=(ASTKV_ROOT=$ROOT ASTKV_MODEL=$m "${SENV[@]}")
  local state="$OUT/chunkstate_$base.txt"; rm -f "$state"       # 청크 기록은 서버(=체인)와 수명이 같다
  if ! env "${envs[@]}" bash "$ROOT/scripts/serve.sh" off > "$OUT/serve_$base.log" 2>&1; then
    echo "   ❌ [$base] 기동 실패"; tail -8 "$OUT/serve_$base.log"; return 1; fi
  case $arm in off|x0) ;; *) grep -q "CHUNK(tok=" "$HOME/vllm_serve_check.log" || { echo "   ❌ [$base] 서버가 청크 모드가 아니다"; return 1; } ;; esac
  local prev; prev=$(inj_now) k=0
  for s in ${CHAIN[$repo]}; do
    local label="${base}_${k}${s}" wl="$ROOT/data/traces/rag_bugloc_ys_${s}_msortfin_open.jsonl"
    rm -f "$ROOT/results/rag_ttft_$label.json"   # 앞 실행 산출물이 남으면 프로브가 죽어도 성공처럼 보인다(08-25)
    arm_cenv "$arm" "$m" "$s" "$state"
    rm -f "$ROOT/results/rag_compile_$label.json"
    env "${CENV[@]}" PROBE_MAX_TOKENS=$MT ASTKV_ROOT=$ROOT ASTKV_MODEL=$m "$PY" "$ROOT/scripts/rag_serve_probe.py" \
      "$label" "$wl" "$CONC" > "$OUT/probe_$label.log" 2>&1
    if [ ! -s "$ROOT/results/rag_ttft_$label.json" ]; then
      echo "   ❌ [$label] 프로브 산출 없음"; tail -6 "$OUT/probe_$label.log"; return 1; fi
    local now; now=$(inj_now)
    local dc=$(( ${now% *} - ${prev% *} )) dt=$(( ${now#* } - ${prev#* } ))
    echo "$dc $dt" > "$OUT/inj_$label.txt"; prev=$now
    echo "   [$label] $(grep -E '후반' "$OUT/probe_$label.log" | sed 's/.*후반/후반/')  주입 ${dc}건/${dt}tok"
    if [ "$arm" != off ] && [ "$dc" -eq 0 ]; then
      echo "   ❌ [$label] 주입 0 — 재사용 팔이 성립하지 않는다(기계 확인)"; return 1; fi
    if [ "$arm" = off ] && [ "$dc" -ne 0 ]; then
      echo "   ❌ [$label] off 팔에서 주입 ${dc}건 — 조건 오류"; return 1; fi
    k=$((k+1))
  done
  cp "$HOME/vllm_serve_check.log" "$OUT/server_$base.log" 2>/dev/null
  local ntb; ntb=$(grep -c "Traceback" "$OUT/server_$base.log" 2>/dev/null); ntb=${ntb:-0}
  [ "$ntb" -ne 0 ] && { echo "   ❌ [$base] Traceback ${ntb}건 — 체인 무효"; return 1; }
  echo "   [$base] ✅ 끝 $(date '+%H:%M:%S')"
}

echo "########## 코드 변경 실험(시점 이어 재기) 시작 $(date '+%m-%d %H:%M:%S') ##########"
echo "모델 [$MODELS]  저장소 [$REPOS]  팔 [$ARMS]  반복 $REPS  동시-$CONC  미러 $MTOK  DEDUP $DEDUP  결과 $OUT"
for m in $MODELS; do
  for repo in $REPOS; do
    for r in $(seq 0 $((REPS-1))); do
      for a in $ARMS; do
        chain_arm "$m" "$repo" "$r" "$a" || { astkv_kill_servers; exit 1; }
      done
    done
  done
done
astkv_kill_servers
echo "########## 전부 끝 $(date '+%m-%d %H:%M:%S') ##########"
"$PY" "$ROOT/scripts/agg_xver_carry.py" "$OUT" "$SUF"
