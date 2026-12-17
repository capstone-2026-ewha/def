#!/bin/bash
# chain_trim2x2_1104.sh — "재계산 대신 배치" 검증: 순서 고정(켬/끔) × 경계 재계산(TRIM 0/32) 2×2, 통파일 l, 28시점 (11-04).
#
# 왜: Cache-Craft·KVShare·SparseX 는 재사용 KV 를 10~60% 재계산으로 고친다. 우리는 재계산 0 에 순서 고정(같은 파일이 같은
#   이웃을 갖게 배치)으로 손실을 막는다. 손실이 "구간 경계에서 이웃이 달라져" 생기는 것이라면, 이웃이 같을 때(켬)는 경계
#   재계산을 넣어도 안 좋아지고, 이웃이 다를 때(끔)는 좋아져야 한다. 설계 메모: docs/exp_trim2x2_20261104.md
#
# 무엇을: 재사용 팔 env 에 ASTKV_CKEY_TRIM=32 만 더한다(각 주입 구간의 앞·뒤 32토큰을 주입하지 않고 모델이 계산 —
#   claim_connector.py:709,779). 나머지는 본표·절제와 같다(DEDUP=1, CKEY_MIN 256, 미러 80만; lib_ys_chain 조건).
#   칸: 켬(sortfin)+TRIM32 → 태그 ys_<시점>_lsorttr32 / 끔(fin)+TRIM32 → ys_<시점>_ltr32.
#   속도 체인은 2×2 의 빈 칸 "끔+TRIM0" 속도(ys_<시점>_l, 정답률만 있음)도 함께 잰다. 켬+TRIM0 은 본표(lsort)·절제 정답률(l) 그대로.
#   결과: 속도 results/ttft_<모델>_<태그>_c4/summary.json, 정답률 results/score_git/<모델>_<태그>x0.json (+ rag_text_<모델>_<태그>{off,x0}.json)
#
# 점검: 속도 칸이 끝나면 본표(lsort) 재사용률과 비교해 찍는다. TRIM 이 적용됐으면 재사용률이 몇 %p 낮아야 한다
#   (구간당 64토큰 덜 주입). 본표와 똑같으면 env 가 서버에 안 닿은 것 → ❌ 로 표시하고 계속.
#
# 조건: 속도 동시-4·3회·max_tokens=1 (speed-server), 정답률 순차·1536 (accuracy-server). 시간(추정, 10-08·10-25 실측 기준):
#   속도 1칸(28시점·3회) ≈ 1.5h → 모델당 3칸 4.5h, 둘 9h. 정답률 Llama l ≈ 4h/칸, Qwen3 ≈ 3.5h/칸 → 2칸씩 15h.
#
# ★GPU — 허락 후. 사용:
#   speed-server: TR_MEASURE=speed   nohup bash scripts/chain_trim2x2_1104.sh >> results/trim2x2_1104/chain_speed.log 2>&1 &
#   accuracy-server: TR_MEASURE=quality nohup bash scripts/chain_trim2x2_1104.sh >> results/trim2x2_1104/chain_quality.log 2>&1 &
#   TR_MODELS="llama qwen"(기본, 이 순서) TR_SNAPS=...(기본 28시점) TR_TRIM=32 TR_DRY=1(명령만 출력)
#   TR_CELLS="sorttr fintr fin0"(기본; 정답률은 fin0 자동 제외) — 켬+TRIM / 끔+TRIM / 끔+TRIM0(속도만)
set -u -o pipefail
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"
. scripts/lib_ys_chain.sh
. scripts/lib_gpu_settle.sh
MEASURE=${TR_MEASURE:-speed}
MODELS=${TR_MODELS:-"llama qwen"}
SNAPS=${TR_SNAPS:-"django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"}
TRIM=${TR_TRIM:-32}
CELLS=${TR_CELLS:-"sorttr fintr fin0"}
OUT=$R/results/trim2x2_1104; mkdir -p "$OUT"
DRY=${TR_DRY:-0}
PY=$R/envs/vllm/bin/python

case $MEASURE in
  speed)   ;;
  quality) ;;   # set CUDA_HOME yourself if FlashInfer JIT picks up an old nvcc
  *) echo "❌ TR_MEASURE=speed|quality"; exit 1 ;;
esac
[ "$DRY" = 1 ] || ys_preflight || exit 1
echo "########## [trim2x2] $MEASURE 시작 $(date '+%m-%d %H:%M:%S')  모델 [$MODELS]  칸 [$CELLS]  TRIM=$TRIM  시점 $(echo $SNAPS | wc -w)개 ##########"

NF=0
for m in $MODELS; do
  for cell in $CELLS; do
    case $cell in
      sorttr) v=sortfin; tag_sfx=lsorttr$TRIM; extra="ASTKV_CKEY_TRIM=$TRIM" ;;
      fintr)  v=fin;     tag_sfx=ltr$TRIM;     extra="ASTKV_CKEY_TRIM=$TRIM" ;;
      fin0)   v=fin;     tag_sfx=l;            extra="" ;;
      *) echo "❌ 모르는 칸 $cell"; exit 1 ;;
    esac
    [ "$MEASURE" = quality ] && [ "$cell" = fin0 ] && { echo "[trim2x2] ⏭ 정답률 끔+TRIM0 은 절제(ys_<시점>_l)에 이미 있음 — 건너뜀"; continue; }
    for s in $SNAPS; do
      wl=rag_bugloc_ys_${s}_l${v}_open.jsonl; tag=ys_${s}_${tag_sfx}
      [ -f data/traces/$wl ] || { echo "❌ 워크로드 없음 $wl"; exit 1; }
      if [ "$MEASURE" = speed ]; then
        if [ -s "results/ttft_${m}_${tag}_c$YS_CONC/summary.json" ]; then echo "[trim2x2] ⏭ 속도 $m $tag 있음 — 건너뜀"; continue; fi
        cmd=(env ASTKV_ROOT=$R ASTKV_MODEL=$m TTFT_TAG_SUFFIX=_${tag}_c$YS_CONC TTFT_CONC=$YS_CONC TTFT_REPS=$YS_REPS
             TTFT_WL=$R/data/traces/$wl TTFT_CK_EXTRA="$extra" bash scripts/run_ttft_ab.sh)
      else
        if [ -s "results/score_git/${m}_${tag}x0.json" ]; then echo "[trim2x2] ⏭ 정답률 $m $tag 있음 — 건너뜀"; continue; fi
        cmd=(env ASTKV_ROOT=$R ASTKV_MODEL=$m QUAL_WL=$R/data/traces/$wl QUAL_MT=$YS_QMT QUAL_CONC=$YS_QCONC
             QUAL_TAG=${m}_${tag} QUAL_CK_EXTRA="$extra" bash scripts/run_quality_512.sh)
      fi
      if [ "$DRY" = 1 ]; then echo "[dry] ${cmd[*]}"; continue; fi
      gpu_settle || exit 1
      echo "########## [trim2x2] $MEASURE $m $tag 시작 $(date '+%m-%d %H:%M:%S') ##########"
      "${cmd[@]}" 2>&1 | grep --line-buffered -v "$YS_FILT"; rc=${PIPESTATUS[0]}
      astkv_kill_servers 2>&1 | tail -1
      if [ "$rc" != 0 ]; then echo "[trim2x2] ❌ $m $tag 실패 (rc=$rc) — 기록하고 계속"; NF=$((NF+1)); continue; fi
      if [ "$MEASURE" = speed ]; then
        "$PY" - "$R" "$m" "$tag" "$YS_CONC" "$s" "$cell" <<'PYEOF'
import json, sys, os
R, m, tag, c, s, cell = sys.argv[1:]
d = json.load(open(f'{R}/results/ttft_{m}_{tag}_c{c}/summary.json'))
base = f'{R}/results/ttft_{m}_ys_{s}_lsort_c{c}/summary.json'      # 본표 켬+TRIM0
b = json.load(open(base)) if os.path.exists(base) else None
inj = [r['inj_tok'] for r in d['reps']]
print(f"[trim2x2] {m} {tag}: off {d['off']:.3f}s 재사용 {d['x0']:.3f}s  변화 {d['delta_pct']:+.1f}%  재사용률 {d['reuse_pct']:.1f}%  주입 {min(inj):,}~{max(inj):,} tok"
      + (f"  (본표 lsort {b['delta_pct']:+.1f}% / {b['reuse_pct']:.1f}%)" if b else "  (본표 없음)"))
if min(inj) == 0: print("   ❌ 주입 0 — 재사용 팔 무효"); sys.exit(1)
if cell != 'fin0' and b and abs(d['reuse_pct'] - b['reuse_pct']) < 0.05:
    print("   ❌ 재사용률이 본표와 같음 — TRIM 이 서버에 안 닿았을 가능성"); sys.exit(1)
PYEOF
        [ $? = 0 ] || NF=$((NF+1))
      else
        n=$(wc -l < data/traces/$wl)
        "$PY" - "$R" "$m" "$tag" "$n" <<'PYEOF'
import json, sys, re
R, m, tag, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
F = re.compile(r'FINAL:\s*`?([^\s`*]+)`?')
for arm in ('off', 'x0'):
    t = json.load(open(f'{R}/results/rag_text_{m}_{tag}{arm}.json'))
    tr = sum(1 for v in t.values() if not F.findall(v or ''))
    print(f"[trim2x2] {m} {tag}{arm}: 응답 {len(t)}/{n}  잘림 {tr}")
    if len(t) != n: print("   ❌ 응답 수 ≠ 요청 수"); sys.exit(1)
PYEOF
        [ $? = 0 ] || { NF=$((NF+1)); continue; }
        "$PY" scripts/score_git.py "$wl" "${m}_${tag}off" "${m}_${tag}x0" 2>&1 | tail -3
      fi
      echo "[trim2x2] ✅ $m $tag 끝 $(date '+%m-%d %H:%M:%S')"
    done
  done
done
echo "########## [trim2x2] $MEASURE 전부 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
