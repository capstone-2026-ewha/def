#!/bin/bash
# chain_prior_ys_1019.sh — 1018 판 + 검증 팔·선택지 (10-18 밤). 1018 판은 speed-server Qwen3 체인이 실행 중이라 제자리 수정 금지.
#   추가 팔 ctx0: 청크를 요청의 실제 앞부분 전체와 함께 compile(PROBE_CHUNK_CTX=1) → 주입 KV = off KV 여야 함 → 정답률이 off 와
#     같아야 정상. LegoLink-0 의 정답률 손실이 구현 문제가 아니라 "문맥 없이 따로 계산한 대가" 임을 보이는 검증.
#   XP_OUT: 결과 폴더(기본 results/prior_ys_1017). CacheBlend 구간 파일도 이 폴더에서 찾고 만든다.
#   XP_COLLECT_ONLY=1: cb 팔의 편차 수집·구간 파일 생성만 하고 측정은 건너뜀.
# (아래는 1018 판 설명)
# chain_prior_ys_1018.sh — chain_prior_ys_1017.sh 의 정답률 판 수정본 (10-17 밤). 1017 판은 speed-server 에서 실행 중이라 제자리 수정 금지.
#   바뀐 점: 정답률(XP_MEASURE=quality)은 off·우리 방법(x0)을 같은 실행에서 다시 재고, 선행 팔과 x0 를 그 off 와 짝지어 채점한다.
#   이유: 컴파일 캐시가 다르면 off 끼리도 7% 뒤집힌다(handoff §16-1). 본표 off 는 코드 수정 전 컴파일이라 짝으로 쓰면 그 흔들림이 섞인다.
#   정답률 기본 팔 = "off x0 lego16 lego32 lego0" (off 가 맨 앞이어야 채점 짝이 생긴다). 속도 판은 1017 과 같음.
# (아래는 1017 판 설명)
# chain_prior_ys_1017.sh — 선행 방법(EPIC·CacheBlend) 직접 비교, 본표와 같은 조건 (10-17).
#
# 조건: 시점마다 서버·청크 저장소를 새로 시작(본표와 같음). 통파일 m 정렬 판(msortfin) 28시점.
#   off·우리 방법은 본표 결과(results/ttft_<모델>_ys_<시점>_msort_c4/, score_git/<모델>_ys_<시점>_msortx0.json)를
#   그대로 쓴다 — 여기서는 선행 팔만 잰다. 그래서 같은 서버(speed-server 속도 / accuracy-server 정답률)에서 재야 한다.
#
# 팔 (10-16 확정 범위):
#   lego16  EPIC LegoLink-16: 청크별 계산 + 각 청크 앞 16토큰 재계산
#   lego32  EPIC LegoLink-32
#   lego0   EPIC LegoLink-0: compile 때 BOS 3개를 더 붙여 계산, 앞 4토큰 KV 는 저장 안 함, 재계산 없음
#   cb1k    CacheBlend 오프라인: 1층 K 차이 상위 15%(분모 = 청크 토큰) — LMCache 공식 구현과 같은 기준. 기본 행
#   cbdev   CacheBlend 오프라인: 모든 층 평균 K 차이 상위 15% — 참고 행("상한" 아님)
#     두 팔은 시점마다 처음 한 번 편차를 수집(cbcol: 주입 없이 계산하며 층별 K 차이 저장, 순차·1회)해
#     scripts/build_cb_recomp.py 로 재계산 구간 파일 cbrecomp_<모델>_<시점>_<팔>.json 을 만든 뒤 잰다.
#     ★ 속도(speed-server)와 정답률(accuracy-server)이 **같은 구간 파일**을 쓰도록, speed-server 에서 만든 파일을 accuracy-server 로 복사해서 쓸 것.
#     원 논문은 토큰 단위 선택, 여기는 16토큰 칸 단위 — 원고에 명시. 실제 재계산 비율은 cbrecomp_build.log.
# 청크 저장소: 미러가 아닌 별도 저장소(ASTKV_CHUNK=1). chunk ID·위치를 클라이언트가 명시, 처음 검색될 때 계산(지연 방식).
#   compile 시간은 그 요청의 TTFT 에 포함(rag_serve_probe.py PROBE_CHUNK). 저장 한도 80만(본표 미러와 같음), CPU.
#
# 측정: XP_MEASURE=speed  동시-4, max_tokens=1, 3회 (speed-server 전용)
#       XP_MEASURE=quality 순차, 생성 상한 1536, 1회, score_git 채점 (accuracy-server 가능 — 그때는 CUDA_HOME=/usr/local/cuda-13.0)
# 시간(추정): 속도 팔 하나 = 본표 재사용 팔 3회분 ≈ 모델당 약 3시간(+compile). 정답률 팔 하나 ≈ 약 1.5~3시간.
# ★GPU 사용 — 허락 후 기동.
# 사용: XP_MEASURE=speed XP_MODEL=llama XP_ARMS="lego16 lego0" [XP_SNAPS="sphinx20"] [XP_REPS=3] \
#       nohup bash scripts/chain_prior_ys_1019.sh >> results/prior_ys_1017/chain_speed.log 2>&1 &
set -u -o pipefail
ROOT=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$ROOT"
. scripts/lib_serverkill.sh
. scripts/lib_gpu_settle.sh      # 10-17: 팔 사이 GPU 비움 확인 (accuracy-server 워커 잔존 사고)
PY=$ROOT/envs/vllm/bin/python

MEASURE=${XP_MEASURE:?XP_MEASURE=speed|quality}
M=${XP_MODEL:-llama}
if [ "${XP_MEASURE:-}" = quality ]; then ARMS=${XP_ARMS:-"off x0 lego16 lego32 lego0"}; else ARMS=${XP_ARMS:-"lego16 lego32 lego0"}; fi
case "$XP_MEASURE:$ARMS" in quality:off*) ;; quality:*) echo "❌ 정답률은 XP_ARMS 맨 앞에 off 가 있어야 한다(같은 실행 채점 짝)"; exit 1 ;; esac
SNAPS=${XP_SNAPS:-"django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"}
case $MEASURE in
  speed)   CONC=4; MT=1;    REPS=${XP_REPS:-3} ;;
  quality) CONC=1; MT=1536; REPS=1 ;;
  *) echo "❌ XP_MEASURE=speed|quality"; exit 1 ;;
esac
OUT=${XP_OUT:-$ROOT/results/prior_ys_1017}; mkdir -p "$OUT"

BASE=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CHUNK=1 ASTKV_CHUNK_TOK=800000 ASTKV_CLAIM=1 ASTKV_FILL_LOG_EVERY=1)   # 10-17: 주입 합계를 정확히 남김
arm_env() {     # <팔> → 서버 env 와 클라이언트 env 를 전역 SENV / CENV 에
  case $1 in
    off)    SENV=(); CENV=() ;;      # 속도: 날짜 차 점검용 / 정답률: 같은 실행의 채점 짝
    x0)     SENV=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=256 ASTKV_MIRROR_DEDUP=1 ASTKV_MIRROR_TOK=800000 ASTKV_CLAIM=1 ASTKV_FILL_LOG_EVERY=1)
            CENV=() ;;               # 우리 방법 = 본표 설정(run_ttft_ab.sh CK_ENV). 정답률 비교를 같은 컴파일에서 하려고
    lego16) SENV=("${BASE[@]}" ASTKV_RECOMP=1); CENV=(PROBE_CHUNK=1 PROBE_FRONT_K=16) ;;
    lego32) SENV=("${BASE[@]}" ASTKV_RECOMP=1); CENV=(PROBE_CHUNK=1 PROBE_FRONT_K=32) ;;
    lego0)  SENV=("${BASE[@]}");                CENV=(PROBE_CHUNK=1 PROBE_CHUNK_DUMMY=3) ;;
    offnp)  SENV=(ASTKV_PREFIX_CACHE=off); CENV=() ;;   # 10-19: 접두사 캐시 끈 off — ctx0 의 짝(접두사 캐시 차이를 빼려고)
    ctx0)   SENV=("${BASE[@]}" ASTKV_PREFIX_CACHE=off)                   # 검증: 문맥 다 준 청크. 10-19: 접두사 캐시를 끈다 —
            CENV=(PROBE_CHUNK=1 PROBE_CHUNK_CTX=1) ;;   # 켜 두면 compile 한 앞부분이 접두사 캐시로 먼저 채워져 주입이 0 이 된다(주입 경로를 검증 못 함)
    cb1k|cbdev)                     # CacheBlend 오프라인: 시점별 재계산 구간 파일(collect_cb 가 만든다)
            SENV=("${BASE[@]}" ASTKV_RECOMP=1)
            CENV=(PROBE_CHUNK=1 "PROBE_RECOMP_FILE=$OUT/cbrecomp_${M}_${CUR_SNAP:-x}_$1.json") ;;
    cbcol)  SENV=("${BASE[@]}" "ASTKV_CHUNK_DEV_DIR=$OUT/cbdev_${M}_${CUR_SNAP:-x}")
            CENV=(PROBE_CHUNK=1 PROBE_CHUNK_DEV=1) ;;      # 편차 수집: 주입 없이 계산, 층별 K 차이 저장
    *) echo "❌ 모르는 팔 $1"; return 1 ;;
  esac
}

echo "서버 $(hostname)"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
[ "${used:-0}" -gt 1000 ] && { echo "❌ GPU 사용 중 (${used} MiB)"; exit 1; }
for a in $ARMS; do arm_env "$a" > /dev/null || exit 1; done
for s in $SNAPS; do [ -f "$ROOT/data/traces/rag_bugloc_ys_${s}_msortfin_open.jsonl" ] || { echo "❌ 워크로드 없음 $s"; exit 1; }; done

collect_cb() {   # <시점> — CacheBlend 재계산 구간 파일이 없으면 편차를 수집해 만든다 (순차, max_tokens=1, 1회)
  local s=$1; CUR_SNAP=$s
  [ -s "$OUT/cbrecomp_${M}_${s}_cb1k.json" ] && [ -s "$OUT/cbrecomp_${M}_${s}_cbdev.json" ] && return 0
  rm -rf "$OUT/cbdev_${M}_${s}"
  local SAVE_MEASURE=$MEASURE SAVE_CONC=$CONC SAVE_MT=$MT
  MEASURE=collect; CONC=1; MT=1
  one cbcol "$s" 0; local rc=$?
  MEASURE=$SAVE_MEASURE; CONC=$SAVE_CONC; MT=$SAVE_MT
  [ $rc = 0 ] || return 1
  "$PY" "$ROOT/scripts/build_cb_recomp.py" "$OUT/cbdev_${M}_${s}" "${M}_${s}" --out "$OUT" \
    | tee -a "$OUT/cbrecomp_build.log" || return 1
  [ "${XP_KEEP_DEV:-0}" = 1 ] || rm -rf "$OUT/cbdev_${M}_${s}"   # 조각 파일은 시점당 수백 MB — 구간 파일만 남긴다
}

one() {   # <팔> <시점> <반복>
  local a=$1 s=$2 r=$3 wl="$ROOT/data/traces/rag_bugloc_ys_${2}_msortfin_open.jsonl"
  CUR_SNAP=$s
  local label
  local T=${XP_TAG:-}     # 10-18: 결과 이름 구분자(검증·재수집이 본 결과를 덮지 않게). 기본 빈 문자열 = 1018 판과 같은 이름
  case $MEASURE in speed) label="pr${T}_${M}_${s}_${a}_c${CONC}_r${r}" ;; quality) label="${M}_pr${T}_${s}_${a}q" ;; collect) label="pr${T}_${M}_${s}_cbcol" ;; esac
  arm_env "$a" || return 1
  gpu_settle || return 1
  echo "===== [$label] 기동 $(date '+%m-%d %H:%M:%S') ====="
  if ! env ASTKV_ROOT=$ROOT ASTKV_MODEL=$M "${SENV[@]}" bash "$ROOT/scripts/serve.sh" off > "$OUT/serve_$label.log" 2>&1; then
    echo "   ❌ [$label] 기동 실패"; tail -8 "$OUT/serve_$label.log"; return 1; fi
  if [ "$a" != off ] && [ "$a" != x0 ] && [ "$a" != offnp ]; then
    grep -q "CHUNK(tok=" "$HOME/vllm_serve_check.log" || { echo "   ❌ [$label] 서버가 청크 모드가 아니다(ASTKV_CHUNK 전달 실패)"; return 1; }
  fi
  rm -f "$ROOT/results/rag_ttft_$label.json" "$ROOT/results/rag_text_$label.json" "$ROOT/results/rag_compile_$label.json"
  env "${CENV[@]}" PROBE_MAX_TOKENS=$MT ASTKV_ROOT=$ROOT ASTKV_MODEL=$M "$PY" "$ROOT/scripts/rag_serve_probe.py" \
    "$label" "$wl" "$CONC" > "$OUT/probe_$label.log" 2>&1
  [ -s "$ROOT/results/rag_ttft_$label.json" ] || { echo "   ❌ [$label] 프로브 산출 없음"; tail -6 "$OUT/probe_$label.log"; return 1; }
  if [ "$MEASURE" = quality ]; then
    local got n; n=$(wc -l < "$wl")
    got=$("$PY" -c "import json,sys;T=json.load(open(sys.argv[1]));print(sum(1 for v in T.values() if v))" "$ROOT/results/rag_text_$label.json" 2>/dev/null)
    [ "$got" = "$n" ] || { echo "   ❌ [$label] 응답 ${got:-0} ≠ 요청 $n"; return 1; }
  fi
  cp "$HOME/vllm_serve_check.log" "$OUT/server_$label.log" 2>/dev/null
  local ntb; ntb=$(grep -c "Traceback" "$OUT/server_$label.log" 2>/dev/null); ntb=${ntb:-0}
  [ "$ntb" -ne 0 ] && { echo "   ❌ [$label] Traceback ${ntb}건"; return 1; }
  local raw cnt tok; raw=$(grep -o 'ckey [0-9,]*건/[0-9,]*tok' "$OUT/server_$label.log" | tail -1)
  cnt=$(echo "$raw" | sed 's/ckey //; s/건.*//; s/,//g'); tok=$(echo "$raw" | sed 's/.*\///; s/tok//; s/,//g')
  echo "${cnt:-0} ${tok:-0}" > "$OUT/inj_$label.txt"
  if [ "$a" = cbcol ]; then
    local np; np=$(ls "$OUT/cbdev_${M}_${s}"/*.npy 2>/dev/null | wc -l)
    [ "$np" -gt 0 ] || { echo "   ❌ [$label] 편차 조각 0개"; return 1; }
    echo "   [$label] 편차 조각 ${np}개"; return 0
  fi
  if [ "$a" != off ] && [ "$a" != offnp ] && [ "${cnt:-0}" -eq 0 ]; then
    echo "   ❌ [$label] 주입 0 — 청크 저장소가 안 돌았다"; grep "ASTKV CHUNK" "$OUT/server_$label.log" | tail -2; return 1; fi
  if { [ "$a" = off ] || [ "$a" = offnp ]; } && [ "${cnt:-0}" -ne 0 ]; then echo "   ❌ [$label] off 에서 주입 ${cnt}건"; return 1; fi
  echo "   [$label] $(grep -E '후반' "$OUT/probe_$label.log" | sed 's/.*후반/후반/')  주입 ${cnt}건/${tok}tok  $(grep -E 'compile 합' "$OUT/probe_$label.log" | sed 's/.*compile/compile/')"
  if [ "$MEASURE" = quality ] && [ "$a" != off ]; then
    local offlab="${M}_pr${XP_TAG:-}_${s}_offq"
    [ -s "$ROOT/results/rag_text_$offlab.json" ] || { echo "   ❌ 같은 실행 off 응답 없음($offlab) — XP_ARMS 맨 앞에 off 를 둘 것"; return 1; }
    "$PY" "$ROOT/scripts/score_git.py" "rag_bugloc_ys_${s}_msortfin_open.jsonl" "$offlab" "$label" \
      > "$OUT/score_$label.log" 2>&1 || { echo "   ❌ 채점 실패 $label"; tail -4 "$OUT/score_$label.log"; return 1; }
  fi
}

echo "########## 선행 비교(본표 조건) $MEASURE 시작 $(date '+%m-%d %H:%M:%S') ##########"
echo "모델 $M  팔 [$ARMS]  시점 $(echo $SNAPS | wc -w)개  동시-$CONC  생성 $MT  반복 $REPS  결과 $OUT"
# 날짜 차 점검(속도만): 본표 off 를 그대로 쓰므로, 맨 앞에서 두 시점 off 를 1회씩 다시 재 본표 값과 나란히 둔다
if [ "$MEASURE" = speed ] && [ "${XP_CHECK-django20 sympy18}" != "" ]; then
  for s in ${XP_CHECK-django20 sympy18}; do
    one off "$s" chk || { astkv_kill_servers; exit 1; }
    "$PY" - "$ROOT" "$M" "$s" "pr${XP_TAG:-}_${M}_${s}_off_c${CONC}_rchk" <<'PY'
import json, sys, statistics as st
R, m, s, lab = sys.argv[1:5]
v = json.load(open(f'{R}/results/rag_ttft_{lab}.json')); now = st.mean(v[len(v)//2:])
b = json.load(open(f'{R}/results/ttft_{m}_ys_{s}_msort_c4/summary.json'))['off']
print(f"   [점검] {s} off 본표 {b:.3f}s / 오늘 {now:.3f}s  차 {(now-b)/b*100:+.1f}%  (±2% 안이면 본표 off·우리 방법을 그대로 써도 됨)")
PY
  done
fi
for a in $ARMS; do
  for s in $SNAPS; do
    case $a in cb1k|cbdev) collect_cb "$s" || { astkv_kill_servers; exit 1; } ;; esac
    case $a in cb1k|cbdev) [ "${XP_COLLECT_ONLY:-0}" = 1 ] && continue ;; esac
    for r in $(seq 0 $((REPS-1))); do
      one "$a" "$s" "$r" || { astkv_kill_servers; exit 1; }
    done
  done
done
astkv_kill_servers
echo "########## 전부 끝 $(date '+%m-%d %H:%M:%S') ##########"
