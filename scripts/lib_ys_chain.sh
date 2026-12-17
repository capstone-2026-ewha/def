#!/bin/bash
# lib_ys_chain.sh — 새 워크로드(연도별 시점) 측정 공용 함수 (10-01).
#
# 왜: run_ttft_ab.sh 기본 동시 요청은 8, run_quality_512.sh 기본 생성 상한은 512 다. 본표 조건은
# 동시 4 · 3회 / 순차 · 1536 이다. 체인마다 값을 손으로 넘기면 하나만 빠져도 그 칸이 다른 조건으로
# 재진다(08-30 잘림 재발과 같은 부류). 그래서 조건을 여기 한 곳에 고정하고, 셀이 끝날 때마다
# 결과 파일에서 조건을 다시 읽어 확인한다. 다르면 1 을 돌려 체인을 멈춘다.
#
# 사용 (체인 스크립트에서):
#   . scripts/lib_ys_chain.sh
#   ys_preflight || exit 1
#   ys_speed qwen django20 m   || exit 1      # 정렬 판(sortfin) = 본표
#   ys_quality qwen django20 m || exit 1
#   ys_speed qwen django20 m fin              # 넷째 인자로 판을 바꿈(fin = 섞기 판, 절제)
YS_ROOT=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
YS_CONC=4          # 속도 동시 요청 (본표)
YS_REPS=3          # 속도 반복
YS_QMT=1536        # 품질 생성 상한
YS_QCONC=1         # 품질 순차
YS_FILT='^(Worker\|^(Engine\|^INFO\|^WARNING'
. "$YS_ROOT/scripts/lib_serverkill.sh"

# 10-06: 조립 판을 문맥 자리에 함께 쓴다 — m(통파일) / bmm(스니펫) / lim(LlamaIndex). LlamaIndex 는 파일 이름 앞머리가 rag_li_.
_ys_wl()  { case $2 in li*) echo "rag_li_ys_${1}_${2}${3:-sortfin}_open.jsonl" ;; *) echo "rag_bugloc_ys_${1}_${2}${3:-sortfin}_open.jsonl" ;; esac; }
_ys_tag() { local v=${3:-sortfin}; echo "ys_${1}_${2}${v%fin}"; }      # 예: ys_django20_msort / ys_django20_m
_ys_n()   { wc -l < "$YS_ROOT/data/traces/$1"; }

ys_preflight() {
  local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  if [ "${used:-0}" -gt 1000 ]; then
    echo "[ys] ❌ GPU 가 이미 쓰이는 중 (${used} MiB) — 다른 측정·서버가 도는지 확인. 측정 중 수동 serve.sh 금지(10-01 충돌)"; return 1; fi
  echo "[ys] GPU 비어 있음. 조건: 속도 동시-$YS_CONC ${YS_REPS}회 / 품질 동시-$YS_QCONC 생성상한 $YS_QMT"
}

ys_speed() {   # <모델> <시점이름> <s|m|l> [sortfin|fin]
  local m=$1 nm=$2 c=$3 v=${4:-sortfin}
  [ "$m" = mistral ] && case $c in s|bms|lis) false ;; *) true ;; esac && { echo "[ys] ❌ Mistral 은 s 만 (문맥 창 32k) — 통파일 s / 스니펫 bms / LlamaIndex lis"; return 1; }
  local wl; wl=$(_ys_wl "$nm" "$c" "$v"); local tag; tag=$(_ys_tag "$nm" "$c" "$v")
  [ -f "$YS_ROOT/data/traces/$wl" ] || { echo "[ys] ❌ 워크로드 없음 $wl"; return 1; }
  # 10-06: 재개용. YS_SKIP_DONE=1 이면 결과(summary.json)가 이미 있는 칸은 다시 재지 않고 조건만 재확인.
  if [ "${YS_SKIP_DONE:-0}" = 1 ] && [ -s "$YS_ROOT/results/ttft_${m}_${tag}_c$YS_CONC/summary.json" ]; then
    echo "[ys] ⏭ 속도 $m $tag 이미 있음 — 건너뜀"; ys_check_speed "$m" "$nm" "$c" "$v"; return; fi
  echo "########## [ys] 속도 $m $tag 시작 $(date '+%m-%d %H:%M:%S') ##########"
  env ASTKV_ROOT=$YS_ROOT ASTKV_MODEL=$m TTFT_TAG_SUFFIX=_${tag}_c$YS_CONC TTFT_CONC=$YS_CONC TTFT_REPS=$YS_REPS \
      TTFT_WL=$YS_ROOT/data/traces/$wl bash "$YS_ROOT/scripts/run_ttft_ab.sh" 2>&1 | grep --line-buffered -v "$YS_FILT"
  local rc=${PIPESTATUS[0]}; astkv_kill_servers 2>&1 | tail -1
  [ "$rc" = 0 ] || { echo "[ys] ❌ 속도 $m $tag 실패 (rc=$rc)"; return 1; }
  ys_check_speed "$m" "$nm" "$c" "$v"
}

ys_check_speed() {   # 결과 summary.json 에서 조건 재확인
  local m=$1 nm=$2 c=$3 v=${4:-sortfin}
  local tag; tag=$(_ys_tag "$nm" "$c" "$v"); local wl; wl=$(_ys_wl "$nm" "$c" "$v")
  "$YS_ROOT/envs/vllm/bin/python" - "$YS_ROOT" "${m}_${tag}_c$YS_CONC" "$wl" "$YS_CONC" "$YS_REPS" "$(_ys_n "$wl")" <<'PY'
import json, sys, glob, os
R, tag, wl, conc, reps, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
p = f'{R}/results/ttft_{tag}/summary.json'
if not os.path.exists(p): sys.exit(f'[ys] ❌ {p} 없음')
s = json.load(open(p)); bad = []
if s.get('conc') != conc: bad.append(f"동시 {s.get('conc')} ≠ {conc}")
if len(s.get('reps', [])) != reps: bad.append(f"반복 {len(s.get('reps', []))} ≠ {reps}")
if s.get('workload') != wl: bad.append(f"워크로드 {s.get('workload')} ≠ {wl}")
if any(r.get('inj_tok', 0) <= 0 for r in s.get('reps', [])): bad.append('주입 0 인 반복 있음')
fs = glob.glob(f'{R}/results/rag_ttft_tt{tag}_r*.json')
if len(fs) != 2 * reps: bad.append(f'팔별 결과 파일 {len(fs)} ≠ {2 * reps}')
for f in fs:
    k = len(json.load(open(f)))
    if k != n: bad.append(f'{os.path.basename(f)} 요청 {k} ≠ {n}')
if bad: sys.exit('[ys] ❌ 속도 조건 불일치: ' + '; '.join(bad))
print(f"[ys] ✅ 속도 확인 {tag}: 동시 {conc}, {reps}회, 요청 {n}, {s['delta_pct']:+.1f}%, 재사용률 {s['reuse_pct']:.1f}%")
PY
}

ys_quality() {   # <모델> <시점이름> <s|m|l> [sortfin|fin]
  local m=$1 nm=$2 c=$3 v=${4:-sortfin}
  [ "$m" = mistral ] && case $c in s|bms|lis) false ;; *) true ;; esac && { echo "[ys] ❌ Mistral 은 s 만 (문맥 창 32k) — 통파일 s / 스니펫 bms / LlamaIndex lis"; return 1; }
  local wl; wl=$(_ys_wl "$nm" "$c" "$v"); local tag; tag=$(_ys_tag "$nm" "$c" "$v")
  [ -f "$YS_ROOT/data/traces/$wl" ] || { echo "[ys] ❌ 워크로드 없음 $wl"; return 1; }
  # 10-06: 재개용. YS_SKIP_DONE=1 이면 채점 결과가 이미 있는 칸은 건너뜀(채점은 측정이 끝나야 써진다).
  if [ "${YS_SKIP_DONE:-0}" = 1 ] && [ -s "$YS_ROOT/results/score_git/${m}_${tag}x0.json" ]; then
    echo "[ys] ⏭ 품질 $m $tag 이미 있음 — 건너뜀"; return 0; fi
  echo "########## [ys] 품질 $m $tag 시작 $(date '+%m-%d %H:%M:%S') ##########"
  env ASTKV_ROOT=$YS_ROOT ASTKV_MODEL=$m QUAL_WL=$YS_ROOT/data/traces/$wl QUAL_MT=$YS_QMT QUAL_CONC=$YS_QCONC \
      QUAL_TAG=${m}_${tag} bash "$YS_ROOT/scripts/run_quality_512.sh" 2>&1 | grep --line-buffered -v "$YS_FILT"
  local rc=${PIPESTATUS[0]}; astkv_kill_servers 2>&1 | tail -1
  [ "$rc" = 0 ] || { echo "[ys] ❌ 품질 $m $tag 실패 (rc=$rc)"; return 1; }
  ys_check_quality "$m" "$nm" "$c" "$v"
}

ys_check_quality() {   # 응답 수, 잘림(FINAL 줄 없음) 수, 채점까지
  local m=$1 nm=$2 c=$3 v=${4:-sortfin}
  local tag; tag=$(_ys_tag "$nm" "$c" "$v"); local wl; wl=$(_ys_wl "$nm" "$c" "$v")
  "$YS_ROOT/envs/vllm/bin/python" - "$YS_ROOT" "${m}_${tag}" "$(_ys_n "$wl")" <<'PY' || return 1
import json, sys, re, os
R, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
FIN = re.compile(r'FINAL:\s*`?([^\s`*]+)`?')
bad = []
for arm in ('off', 'x0'):
    p = f'{R}/results/rag_text_{tag}{arm}.json'
    if not os.path.exists(p): sys.exit(f'[ys] ❌ {p} 없음')
    T = json.load(open(p)); k = sum(1 for v in T.values() if v)
    nofin = sum(1 for v in T.values() if not FIN.findall(v or ''))
    print(f'[ys]    {arm}: 응답 {k}/{n}, FINAL 줄 없음(잘림 후보) {nofin}')
    if k != n: bad.append(f'{arm} 응답 {k} ≠ {n}')
if bad: sys.exit('[ys] ❌ 품질 조건 불일치: ' + '; '.join(bad))
PY
  "$YS_ROOT/envs/vllm/bin/python" "$YS_ROOT/scripts/score_git.py" "$wl" "${m}_${tag}off" "${m}_${tag}x0"
}

# ---------------------------------------------------------------- 문맥 없이 (10-02)
# 이슈 글만 주고 묻는 판별용 응답. 결과는 results/rag_text_<모델>_ys_closedoff.json — 기존 Lite 판
# (rag_text_fclosedoff.json, rag_text_<모델>_fclosedoff.json)과 이름이 겹치지 않는다. 이미 있으면 멈춘다.
# 생성 상한은 본 측정과 같은 1536 (예전 Lite 판의 64 는 FINAL 형식에서 잘려 '못 외움'으로 잘못 분류됨).
closed_run() {   # <모델> <워크로드 파일 이름> <결과 라벨> <정답 키 파일 이름>
  local m=$1 wl="$YS_ROOT/data/traces/$2" label=$3 key=$4
  local out="$YS_ROOT/results/rag_text_${label}.json"
  [ -f "$wl" ] || { echo "[ys] ❌ 워크로드 없음 $wl"; return 1; }
  [ -s "$out" ] && { echo "[ys] ❌ $out 이미 있음 — 덮어쓰지 않는다(바뀌면 표시 집합이 바뀜). 지우고 다시"; return 1; }
  local log="$YS_ROOT/results/closedbook_ys"; mkdir -p "$log"
  echo "########## [ys] 문맥 없이 $m $label 시작 $(date '+%m-%d %H:%M:%S')  산출 $out ##########"
  if ! env ASTKV_ROOT=$YS_ROOT ASTKV_MODEL=$m bash "$YS_ROOT/scripts/serve.sh" off > "$log/serve_${label}.log" 2>&1; then
    echo "[ys] ❌ 기동 실패"; tail -8 "$log/serve_${label}.log"; astkv_kill_servers 2>&1 | tail -1; return 1; fi
  env ASTKV_ROOT=$YS_ROOT ASTKV_MODEL=$m PROBE_MAX_TOKENS=$YS_QMT "$YS_ROOT/envs/vllm/bin/python" \
      "$YS_ROOT/scripts/rag_serve_probe.py" "$label" "$wl" $YS_QCONC 2>&1 | tee "$log/probe_${label}.log" | grep --line-buffered -E "모델|/|전체"
  astkv_kill_servers 2>&1 | tail -1
  check_closed "$label" "$key"
}

check_closed() {   # <결과 라벨> <정답 키 파일 이름> — 응답 수, 잘림 수, 외움 수
  "$YS_ROOT/envs/vllm/bin/python" - "$YS_ROOT" "$1" "$2" <<'PY'
import json, sys, re, os
R, label, keyf = sys.argv[1:4]
p = f'{R}/results/rag_text_{label}.json'
if not os.path.exists(p): sys.exit(f'[ys] ❌ {p} 없음 — 프로브가 죽었다')
T = json.load(open(p)); K = json.load(open(f'{R}/results/judge/{keyf}'))
FIN = re.compile(r'FINAL:\s*`?([^\s`*]+)`?')
fp = lambda t: (FIN.findall(t or '') or [None])[-1]
got = sum(1 for i in K if T.get(i)); nofin = sum(1 for i in K if not fp(T.get(i)))
memo = sum(1 for i in K if fp(T.get(i)) == K[i]['answer'])
incl = sum(1 for i in K if K[i]['answer'] in (T.get(i) or ''))
print(f'[ys]    {label}: 응답 {got}/{len(K)}, FINAL 줄 없음(잘림 후보) {nofin}, '
      f'FINAL 로 맞힘(=외움 표시) {memo} ({memo/len(K)*100:.1f}%), 포함 규칙으로 맞힘 {incl}')
if got != len(K): sys.exit('[ys] ❌ 응답 수 부족')
PY
}

# 새 워크로드(10-02): results/rag_text_<모델>_ys_closedoff.json
ys_closed()       { closed_run "$1" rag_bugloc_ys_closed.jsonl "${1}_ys_closedoff" bugloc_ys_closed_key.json; }
ys_check_closed() { check_closed "${1}_ys_closedoff" bugloc_ys_closed_key.json; }
# 국내 트랙 Lite 재판별(10-02): results/rag_text_<모델>_lite_closedfinoff.json (08-26 64토큰 판과 다른 이름)
lite_closed()     { closed_run "$1" rag_bugloc_lite_closedfin.jsonl "${1}_lite_closedfinoff" bugloc_lite_closedfin_key.json; }
