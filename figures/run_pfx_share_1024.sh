#!/bin/bash
cd ${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}; export ASTKV_ROOT=$PWD CUDA_VISIBLE_DEVICES=""
T=figures; mkdir -p figures/out
# Fig. 1(a) input: writes figures/out/pfx_share_1024.log (CPU only)
exec > figures/out/pfx_share_1024.log
SN="django20 django19 django21 django22 django23 sympy18 matplotlib23 scikitlearn19 sympy19 sympy20 matplotlib22 scikitlearn18 sympy17 sphinx21 sphinx20 astropy22 sympy22 scikitlearn23 sympy21 matplotlib21 xarray20 sphinx22 astropy23 xarray22 pytest19 pytest22 pytest20 pytest21"
for sz in m s l; do for s in $SN; do
  wl=data/traces/rag_bugloc_ys_${s}_${sz}sortfin_open.jsonl
  a=$(SIM_PREFIX=1 envs/vllm/bin/python -I $T/claim_sim_c.py $wl 256 2>/dev/null | grep -E '^\[SIM')
  b=$(envs/vllm/bin/python -I $T/claim_sim_c.py $wl 256 2>/dev/null | grep -E '^\[SIM')
  echo "$sz $s | pfx_on: $a | pfx_off: $b"
done; done
echo EXIT
