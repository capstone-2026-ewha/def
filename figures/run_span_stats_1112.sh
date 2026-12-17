#!/bin/bash
# 11-12 CPU 전용: 후보 수 1·4·8 × s/m/l × 28시점 오프라인 시뮬레이션 (구간 수·길이·라운드, 해시 충돌 확인). GPU 사용 없음.
cd ${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; export ASTKV_ROOT=$PWD CUDA_VISIBLE_DEVICES="" SIM_PREFIX=1
S=figures/sim_span_stats.py; O=results/yearsnap/span_stats_1112; mkdir -p $O
SN="django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"
for cand in 4 1 8; do for sz in l m s; do for s in $SN; do
  echo "$cand $sz $s"
done; done; done | xargs -P 24 -L 1 bash -c 'ASTKV_CKEY_CAND=$0 SIM_OUT='$O'/c$0_$1_$2.json envs/vllm/bin/python -I '$S' data/traces/rag_bugloc_ys_$2_$1sortfin_open.jsonl 256 > '$O'/c$0_$1_$2.log 2>&1 || echo "FAIL $0 $1 $2"'
echo "DONE $(ls $O/*.json | wc -l) json"
