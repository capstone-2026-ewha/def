#!/bin/bash
# chain_xver_carry_quality_1016.sh — 코드 변경 실험(시점 이어 재기)의 **정답률** 판 (10-16).
#   속도 판(chain_xver_carry_1016.sh)과 같은 체인을, 본표 정답률과 같은 조건으로 잰다.
#
# 조건(본표 정답률 = lib_ys_chain.sh ys_quality / run_quality_512.sh 와 같음 — 바꾸지 말 것):
#   통파일 m 정렬 판(msortfin), **순차(동시-1)**, 생성 상한 1536, 1회, 재사용 팔 env 는 속도 판과 같음
#   (CKEY_MIN=256, MIRROR_TOK=800000, DEDUP=1, CLAIM=1, ckey rot).
#   다른 것은 "서버를 시점마다 다시 띄우지 않는다" 하나뿐.
#   ★ 원고에 쓸 것: 정답률은 요청을 하나씩 보내 잰다(속도는 동시-4). 본표와 같은 관례.
#     django20 m 에서 순차/동시-4 주입 토큰 차이는 0.2% (2,136,768 / 2,133,184, 10-16 확인).
#
# 채점: 시점마다 scripts/score_git.py <워크로드> <off 태그> <x0 태그> — 본표와 같은 정의·외움 거르기(ys_closed).
#   score_git 의 "기출"은 같은 시점 안의 앞 요청만 센다. 이어 재기에서는 앞 시점에 나온 파일도 재사용되므로
#   agg_xver_carry_quality.py 가 "전체 문항" 줄을 따로 낸다.
#
# 서버: 정답률은 PCIe 대역폭과 무관 → accuracy-server 에서 돌려도 된다(속도 판은 speed-server 전용).
# 시간(추정): 본표 Llama m 정답률(28시점·1,019요청·2팔)이 약 3시간 → 18시점·약 770요청이면 모델당 약 2~3시간.
# ★GPU 사용 — 허락 후 기동.
# 사용: [XQ_MODELS=llama] [XQ_REPOS="django sympy pytest sphinx"] \
#       nohup bash scripts/chain_xver_carry_quality_1016.sh >> results/xver_carry_q_1016/chain.log 2>&1 &
# 시험(짧게): XQ_MODELS=llama XQ_REPOS=sphinx bash scripts/chain_xver_carry_quality_1016.sh
# 집계: envs/vllm/bin/python scripts/agg_xver_carry_quality.py
set -u -o pipefail
ROOT=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$ROOT"
. scripts/lib_serverkill.sh
. scripts/lib_gpu_settle.sh      # 10-17: 팔 사이 GPU 비움 확인 (accuracy-server 워커 잔존 사고)
PY=$ROOT/envs/vllm/bin/python

MODELS=${XQ_MODELS:-llama}
REPOS=${XQ_REPOS:-"django sympy pytest sphinx"}
CONC=1
MT=1536
DEDUP=${XQ_DEDUP:-1}     # 10-17: 시점 이어 재기 주 결과는 0 (DEDUP=1 은 버전이 바뀔 때 소스를 조각냄). 본표는 1
SUF=""; [ "$DEDUP" != 1 ] && SUF="_dedup$DEDUP"
# 10-17 ②-b: 선행 팔 (속도 판 chain_xver_carry_1016.sh 와 같은 정의). XQ_ARMS="off lego16 lego32 lego0 cb1k cbdev", XQ_TAG=_prior.
#   off 를 반드시 같은 실행에 넣을 것 — 컴파일 캐시가 바뀌면 off 끼리도 7% 뒤집힌다(잡음 기준선, handoff §16-1).
ARMS=${XQ_ARMS:-"off x0"}
SUF="${SUF}${XQ_TAG:-}"
OUT=$ROOT/results/xver_carry_q_1016$SUF; mkdir -p "$OUT"

declare -A CHAIN=(
  [django]="django19 django20 django21 django22 django23"
  [sympy]="sympy17 sympy18 sympy19 sympy20 sympy21 sympy22"
  [pytest]="pytest19 pytest20 pytest21 pytest22"
  [sphinx]="sphinx20 sphinx21 sphinx22"
)
CK_ENV=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=256
        ASTKV_MIRROR_DEDUP=$DEDUP ASTKV_MIRROR_TOK=800000 ASTKV_CLAIM=1)
CHK_BASE=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CHUNK=1 ASTKV_CHUNK_TOK=800000 ASTKV_CLAIM=1 ASTKV_FILL_LOG_EVERY=1)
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

echo "서버 $(hostname)"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
[ "${used:-0}" -gt 1000 ] && { echo "❌ GPU 사용 중 (${used} MiB) — 다른 측정이 도는지 확인"; exit 1; }
for repo in $REPOS; do
  [ -n "${CHAIN[$repo]:-}" ] || { echo "❌ 모르는 저장소 $repo"; exit 1; }
  for s in ${CHAIN[$repo]}; do
    [ -f "$ROOT/data/traces/rag_bugloc_ys_${s}_msortfin_open.jsonl" ] || { echo "❌ 워크로드 없음 $s"; exit 1; }
    for a in $ARMS; do
      arm_senv "$a" > /dev/null || exit 1
      case $a in cb1k|cbdev) for m in $MODELS; do
        [ -s "$ROOT/results/prior_ys_1017/cbrecomp_${m}_${s}_$a.json" ] || { echo "❌ CacheBlend 구간 파일 없음 cbrecomp_${m}_${s}_$a.json — speed-server 에서 만든 파일을 복사해 올 것(속도와 같은 구간)"; exit 1; }
      done ;; esac
    done
  done
done
for m in $MODELS; do   # 외움 거르기 판별 파일이 없으면 '문맥필요' 줄이 조용히 빠진다 — 미리 알린다
  [ -s "$ROOT/results/rag_text_${m}_ys_closedoff.json" ] || echo "⚠ $m 문맥 없이 판별(rag_text_${m}_ys_closedoff.json) 없음 — 문맥필요 줄 생략됨"
done

inj_now() {
  local raw cnt tok
  raw=$(grep -o 'ckey [0-9,]*건/[0-9,]*tok' "$HOME/vllm_serve_check.log" 2>/dev/null | tail -1)
  cnt=$(echo "$raw" | sed 's/ckey //; s/건.*//; s/,//g'); tok=$(echo "$raw" | sed 's/.*\///; s/tok//; s/,//g')
  echo "${cnt:-0} ${tok:-0}"
}

# 태그 = <모델>_xq_<저장소>_<순번><시점>  (score_git 이 off 태그 앞부분으로 모델을 읽으므로 모델이 맨 앞)
tag_of() { echo "${1}_xq${SUF}_${2}_${3}${4}"; }

chain_arm() {   # <모델> <저장소> <off|x0>
  local m=$1 repo=$2 arm=$3 base="xq${SUF}_${1}_${2}_${3}"
  gpu_settle || return 1
  echo "===== [$base] 기동 $(date '+%m-%d %H:%M:%S') ====="
  arm_senv "$arm" || return 1
  local envs=(ASTKV_ROOT=$ROOT ASTKV_MODEL=$m "${SENV[@]}")
  local state="$OUT/chunkstate_$base.txt"; rm -f "$state"
  if ! env "${envs[@]}" bash "$ROOT/scripts/serve.sh" off > "$OUT/serve_$base.log" 2>&1; then
    echo "   ❌ [$base] 기동 실패"; tail -8 "$OUT/serve_$base.log"; return 1; fi
  case $arm in off|x0) ;; *) grep -q "CHUNK(tok=" "$HOME/vllm_serve_check.log" || { echo "   ❌ [$base] 서버가 청크 모드가 아니다"; return 1; } ;; esac
  local prev; prev=$(inj_now) k=0
  for s in ${CHAIN[$repo]}; do
    local label; label="$(tag_of "$m" "$repo" "$k" "$s")$arm"
    local wl="$ROOT/data/traces/rag_bugloc_ys_${s}_msortfin_open.jsonl" n
    n=$(wc -l < "$wl")
    rm -f "$ROOT/results/rag_ttft_$label.json" "$ROOT/results/rag_text_$label.json"
    arm_cenv "$arm" "$m" "$s" "$state"
    env "${CENV[@]}" PROBE_MAX_TOKENS=$MT ASTKV_ROOT=$ROOT ASTKV_MODEL=$m "$PY" "$ROOT/scripts/rag_serve_probe.py" \
      "$label" "$wl" "$CONC" > "$OUT/probe_$label.log" 2>&1
    if [ ! -s "$ROOT/results/rag_text_$label.json" ]; then
      echo "   ❌ [$label] 응답 텍스트 없음 — 프로브가 죽었다"; tail -6 "$OUT/probe_$label.log"; return 1; fi
    local got; got=$("$PY" -c "import json,sys;T=json.load(open(sys.argv[1]));print(sum(1 for v in T.values() if v))" "$ROOT/results/rag_text_$label.json")
    [ "$got" = "$n" ] || { echo "   ❌ [$label] 응답 $got ≠ 요청 $n"; return 1; }
    local now; now=$(inj_now)
    local dc=$(( ${now% *} - ${prev% *} )) dt=$(( ${now#* } - ${prev#* } ))
    echo "$dc $dt" > "$OUT/inj_$label.txt"; prev=$now
    echo "   [$label] 응답 $got/$n  주입 ${dc}건/${dt}tok"
    if [ "$arm" != off ] && [ "$dc" -eq 0 ]; then echo "   ❌ [$label] 주입 0 — 기계 확인"; return 1; fi
    if [ "$arm" = off ] && [ "$dc" -ne 0 ]; then echo "   ❌ [$label] off 팔에서 주입 ${dc}건 — 조건 오류"; return 1; fi
    k=$((k+1))
  done
  cp "$HOME/vllm_serve_check.log" "$OUT/server_$base.log" 2>/dev/null
  local ntb; ntb=$(grep -c "Traceback" "$OUT/server_$base.log" 2>/dev/null); ntb=${ntb:-0}
  [ "$ntb" -ne 0 ] && { echo "   ❌ [$base] Traceback ${ntb}건 — 체인 무효"; return 1; }
  echo "   [$base] ✅ 끝 $(date '+%H:%M:%S')"
}

echo "########## 코드 변경 실험 정답률(시점 이어 재기) 시작 $(date '+%m-%d %H:%M:%S') ##########"
echo "모델 [$MODELS]  저장소 [$REPOS]  팔 [$ARMS]  순차  생성상한 $MT  DEDUP $DEDUP  결과 $OUT"
for m in $MODELS; do
  for repo in $REPOS; do
    for a in $ARMS; do
      chain_arm "$m" "$repo" "$a" || { astkv_kill_servers; exit 1; }
    done
    k=0
    for s in ${CHAIN[$repo]}; do   # 본표와 같은 채점(시점마다, off 와 짝지어 팔마다)
      t=$(tag_of "$m" "$repo" "$k" "$s")
      for a in $ARMS; do
        [ "$a" = off ] && continue
        "$PY" "$ROOT/scripts/score_git.py" "rag_bugloc_ys_${s}_msortfin_open.jsonl" "${t}off" "${t}$a" \
          > "$OUT/score_${t}$a.log" 2>&1 || { echo "❌ 채점 실패 $t $a"; tail -5 "$OUT/score_${t}$a.log"; exit 1; }
      done
      k=$((k+1))
    done
  done
done
astkv_kill_servers
echo "########## 전부 끝 $(date '+%m-%d %H:%M:%S') ##########"
case " $ARMS " in *" x0 "*) "$PY" "$ROOT/scripts/agg_xver_carry_quality.py" "$OUT" "$SUF" ;; esac
for m in $MODELS; do   # 10-19: 모델 인자 없으면 llama 로 집계됐다(Qwen 팔별 집계 누락)
  "$PY" "$ROOT/scripts/agg_xver_carry_quality_arms.py" "$OUT" "$SUF" "$m"
done
