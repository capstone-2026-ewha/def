#!/bin/bash
# chain_fresh_dd0_1024.sh — "새로 시작 + DEDUP=0" (10-24). 표 2 의 비교 기준을 이어 재기와 같은 저장 설정으로 맞춘다.
#
# 왜: 시점 이어 재기 주 결과는 DEDUP=0 인데 "같은 칸 새로 시작" 열은 본표(DEDUP=1)다. 그래서 이어 재기 이득(+7%p)에
#   DEDUP 차이가 섞여 있다는 지적(10-24 검토). 체인 첫 시점 4칸에서 DEDUP 0/1 이 1%p 안이었지만 14칸 전부는 없다.
#
# 무엇을: 본표와 똑같이 시점마다 서버·미러를 새로 시작하되(run_ttft_ab.sh / run_quality_512.sh 그대로),
#   재사용 팔 env 만 ASTKV_MIRROR_DEDUP=0 (CK_EXTRA 로 뒤에 붙임 — env 는 뒤 값이 이긴다, 확인함).
#   시점 = 이어 재기에서 앞 시점 캐시를 들고 온 14칸 (django20~23, sympy18~22, pytest20~22, sphinx21~22) = 585요청.
#   결과 이름은 본표와 섞이지 않게 판 이름에 dd0 를 붙인다: ttft_<모델>_ys_<시점>_msortdd0_c4/, rag_text_<모델>_ys_<시점>_msortdd0{off,x0}.json
#   off 팔도 같은 실행에서 다시 잰다(정답률은 같은 실행 off 짝이 필요, 속도는 날짜 차 점검용).
#   속도 실행 중에는 vLLM 프로세스 RSS 를 30초마다 기록한다(results/fresh_dd0_1024/rss_<모델>_<시점>.log — 미러 메모리 실측).
#
# 조건: 속도 동시-4·3회·max_tokens=1 (speed-server 만), 정답률 순차·1536 (accuracy-server). lib_ys_chain 값 그대로.
# 시간(추정): 속도 모델당 약 3시간, 정답률 모델당 약 1.5시간.
#
# ★GPU — 허락 후. 사용:
#   speed-server: FD_MEASURE=speed   nohup bash scripts/chain_fresh_dd0_1024.sh >> results/fresh_dd0_1024/chain_speed.log 2>&1 &
#   accuracy-server: CUDA_HOME=/usr/local/cuda-13.0 FD_MEASURE=quality nohup bash scripts/chain_fresh_dd0_1024.sh >> results/fresh_dd0_1024/chain_quality.log 2>&1 &
#   FD_MODELS="qwen llama"(기본) FD_SNAPS=...(기본 14칸) FD_DRY=1(명령만 출력)
# 집계: 속도 → agg_xver_carry_arms.py 에 dd0 기준 추가 예정 / 정답률 → score_git 결과 results/score_git/<모델>_ys_<시점>_msortdd0x0.json
set -u -o pipefail
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
. scripts/lib_gpu_settle.sh
MEASURE=${FD_MEASURE:-speed}
MODELS=${FD_MODELS:-"qwen llama"}
SNAPS=${FD_SNAPS:-"django20 django21 django22 django23 sympy18 sympy19 sympy20 sympy21 sympy22 pytest20 pytest21 pytest22 sphinx21 sphinx22"}
OUT=$R/results/fresh_dd0_1024; mkdir -p "$OUT"
DRY=${FD_DRY:-0}
PY=$R/envs/vllm/bin/python

case $MEASURE in
  speed)   ;;
  quality) ;;
  *) echo "❌ FD_MEASURE=speed|quality"; exit 1 ;;
esac
[ "$DRY" = 1 ] || ys_preflight || exit 1
echo "########## [fresh-dd0] $MEASURE 시작 $(date '+%m-%d %H:%M:%S')  모델 [$MODELS]  시점 $(echo $SNAPS | wc -w)칸 ##########"

rss_start() {   # <파일> — 이 프로젝트 env 의 python 프로세스 RSS 합(KiB)을 30초마다
  local f=$1
  ( while true; do
      tot=0
      # 10-25: 명령줄만 보면 vLLM 워커(명령줄을 VLLM::Worker_TP0 로 바꿈)가 빠져 3 GiB 로 잘못 잼 → 실행 파일(/proc/<pid>/exe)로 찾는다
      for p in $(for q in /proc/[0-9]*; do readlink -f $q/exe 2>/dev/null | grep -q "^${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/envs/vllm/" && basename $q; done); do
        r=$(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null); tot=$((tot + ${r:-0}))
      done
      echo "$(date +%s) $tot" >> "$f"; sleep 30
    done ) > /dev/null 2>&1 < /dev/null & echo $!     # 10-24: 출력을 끊지 않으면 $(...) 가 서브셸이 끝날 때까지 멈춘다(첫 기동 때 실제로 멈춤)
}

NF=0
for m in $MODELS; do
  for s in $SNAPS; do
    wl=rag_bugloc_ys_${s}_msortfin_open.jsonl; tag=ys_${s}_msortdd0
    [ -f data/traces/$wl ] || { echo "❌ 워크로드 없음 $wl"; exit 1; }
    if [ "$MEASURE" = speed ]; then
      if [ -s "results/ttft_${m}_${tag}_c$YS_CONC/summary.json" ]; then echo "[fresh-dd0] ⏭ 속도 $m $tag 있음 — 건너뜀"; continue; fi
      cmd=(env ASTKV_ROOT=$R ASTKV_MODEL=$m TTFT_TAG_SUFFIX=_${tag}_c$YS_CONC TTFT_CONC=$YS_CONC TTFT_REPS=$YS_REPS
           TTFT_WL=$R/data/traces/$wl TTFT_CK_EXTRA="ASTKV_MIRROR_DEDUP=0" bash scripts/run_ttft_ab.sh)
    else
      if [ -s "results/score_git/${m}_${tag}x0.json" ]; then echo "[fresh-dd0] ⏭ 정답률 $m $tag 있음 — 건너뜀"; continue; fi
      cmd=(env ASTKV_ROOT=$R ASTKV_MODEL=$m QUAL_WL=$R/data/traces/$wl QUAL_MT=$YS_QMT QUAL_CONC=$YS_QCONC
           QUAL_TAG=${m}_${tag} QUAL_CK_EXTRA="ASTKV_MIRROR_DEDUP=0" bash scripts/run_quality_512.sh)
    fi
    if [ "$DRY" = 1 ]; then echo "[dry] ${cmd[*]}"; continue; fi
    gpu_settle || exit 1
    echo "########## [fresh-dd0] $MEASURE $m $tag 시작 $(date '+%m-%d %H:%M:%S') ##########"
    rpid=""; [ "$MEASURE" = speed ] && rpid=$(rss_start "$OUT/rss_${m}_${s}.log")
    "${cmd[@]}" 2>&1 | grep --line-buffered -v "$YS_FILT"; rc=${PIPESTATUS[0]}
    [ -n "$rpid" ] && kill $rpid 2>/dev/null
    astkv_kill_servers 2>&1 | tail -1
    if [ "$rc" != 0 ]; then echo "[fresh-dd0] ❌ $m $tag 실패 (rc=$rc) — 기록하고 계속"; NF=$((NF+1)); continue; fi
    if [ "$MEASURE" = speed ]; then
      "$PY" - "$R" "$m" "$tag" "$YS_CONC" <<'PYEOF'
import json, sys
R, m, tag, c = sys.argv[1:]
d = json.load(open(f'{R}/results/ttft_{m}_{tag}_c{c}/summary.json'))
base = f'{R}/results/ttft_{m}_{tag.replace("msortdd0","msort")}_c{c}/summary.json'
try: b = json.load(open(base))['delta_pct']
except Exception: b = float('nan')
inj = [r['inj_tok'] for r in d['reps']]
print(f"[fresh-dd0] {m} {tag}: off {d['off']:.3f}s 재사용 {d['x0']:.3f}s  변화 {d['delta_pct']:+.1f}%  (본표 DEDUP=1 {b:+.1f}%)  주입 {min(inj):,}~{max(inj):,} tok")
if min(inj) == 0: print("   ❌ 주입 0 — 재사용 팔 무효"); sys.exit(1)
PYEOF
      [ $? = 0 ] || { NF=$((NF+1)); }
    else
      n=$(wc -l < data/traces/$wl)
      "$PY" - "$R" "$m" "$tag" "$n" <<'PYEOF'
import json, sys, re
R, m, tag, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
F = re.compile(r'FINAL:\s*`?([^\s`*]+)`?')
for arm in ('off', 'x0'):
    t = json.load(open(f'{R}/results/rag_text_{m}_{tag}{arm}.json'))
    tr = sum(1 for v in t.values() if not F.findall(v or ''))
    print(f"[fresh-dd0] {m} {tag}{arm}: 응답 {len(t)}/{n}  잘림 {tr}")
    if len(t) != n: print("   ❌ 응답 수 ≠ 요청 수"); sys.exit(1)
PYEOF
      [ $? = 0 ] || { NF=$((NF+1)); continue; }
      "$PY" scripts/score_git.py "$wl" "${m}_${tag}off" "${m}_${tag}x0" 2>&1 | tail -3
    fi
    echo "[fresh-dd0] ✅ $m $tag 끝 $(date '+%m-%d %H:%M:%S')"
  done
done
echo "########## [fresh-dd0] $MEASURE 전부 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
