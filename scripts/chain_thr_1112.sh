#!/bin/bash
# chain_thr_1112.sh — 256 문턱 민감도 실측 (11-12). ★GPU, speed-server. 통파일 m, 재사용 팔만 3회(동시-4, max_tokens=1), off 는 본표(results/ttft_<모델>_ys_<시점>_msort_c4/summary.json) 값과 비교.
# 설정은 본표와 같고 ASTKV_CKEY_MIN 만 바꾼다. 결과: results/rag_ttft_thr<문턱>_<모델>_<시점>_m_r<r>.json, results/thr_1112/inj_*.txt
set -u
R=${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; cd "$R"; . scripts/lib_serverkill.sh
PY=$R/envs/vllm/bin/python; OUT=$R/results/thr_1112; mkdir -p "$OUT"
THRS=${TH_THRS:-"64 1024 128 512"}; MODELS=${TH_MODELS:-"qwen llama"}; REPS=${TH_REPS:-3}
SNAPS=${TH_SNAPS:-"django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"}
NF=0
echo "########## [thr] 시작 $(date '+%m-%d %H:%M:%S') 문턱 [$THRS] 모델 [$MODELS] 시점 $(echo $SNAPS | wc -w) 반복 $REPS ##########"
for thr in $THRS; do for m in $MODELS; do for s in $SNAPS; do for r in $(seq 0 $((REPS-1))); do
  label=thr${thr}_${m}_${s}_m_r$r; wl=$R/data/traces/rag_bugloc_ys_${s}_msortfin_open.jsonl
  [ -s "$OUT/inj_$label.txt" ] && [ -s "$R/results/rag_ttft_$label.json" ] && { echo "⏭ $label"; continue; }
  echo "===== [$label] 기동 $(date '+%m-%d %H:%M:%S') ====="
  if ! env ASTKV_MODEL=$m ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=$thr ASTKV_MIRROR_DEDUP=1 ASTKV_MIRROR_TOK=800000 ASTKV_CLAIM=1 bash scripts/serve.sh off > "$OUT/serve_$label.log" 2>&1; then echo "   ❌ 기동 실패"; NF=$((NF+1)); continue; fi
  rm -f "$R/results/rag_ttft_$label.json"
  ASTKV_MODEL=$m PROBE_MAX_TOKENS=1 ASTKV_ROOT=$R "$PY" scripts/rag_serve_probe.py "$label" "$wl" 4 > "$OUT/probe_$label.log" 2>&1
  [ -s "$R/results/rag_ttft_$label.json" ] || { echo "   ❌ 프로브 산출 없음"; NF=$((NF+1)); continue; }
  ntb=$(grep -c "Traceback" "$HOME/vllm_serve_check.log" 2>/dev/null); [ "${ntb:-0}" -ne 0 ] && { echo "   ❌ Traceback"; NF=$((NF+1)); continue; }
  raw=$(grep -a -o 'ckey [0-9,]*건/[0-9,]*tok' "$HOME/vllm_serve_check.log" | tail -1)
  echo "$(echo "$raw" | sed 's/ckey //; s/건.*//; s/,//g') $(echo "$raw" | sed 's/.*\///; s/tok//; s/,//g')" > "$OUT/inj_$label.txt"
  echo "   [$label] ✅ 주입 $(cat "$OUT/inj_$label.txt")"
done; done; done; done
astkv_kill_servers 2>&1 | tail -1
echo "########## [thr] 끝 $(date '+%m-%d %H:%M:%S') — 실패 ${NF}칸 ##########"
