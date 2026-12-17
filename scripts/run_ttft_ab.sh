#!/bin/bash
# run_ttft_ab.sh — 모델 일반화용 TTFT A/B: off vs 재사용만 (재계산 없음).
#
# 조건은 Qwen 기준값(−17.6%, handoff_20260830 §3)과 같게 고정한다:
#   동시-8, max_tokens=1, 문맥 m(≈2.7만 토큰), 3회 반복, 재사용 팔은 ckey-rot 주입만.
# 이 조건을 바꾸면 Qwen 수치와 나란히 놓을 수 없다.
#
# **정답 채점을 하지 않으므로 closed-book 필터와 무관하다.** 품질 축은 별도.
#
# 손잡이(주입량을 실제로 바꾸는 값)는 Qwen 값에 고정한다 — CKEY_MIN=256,
# MIRROR_TOK=800000, MIRROR_DEDUP=1, CLAIM=1. 모델마다 맞추면 최적화가 되어
# 일반화 주장이 깎인다. 256 은 토큰 단위라 토크나이저가 다르면 같은 256 이 서로 다른
# 분량의 코드가 되지만, 파라미터를 같게 두고 결과가 달라지게 두는 편이 정직하다.
#
# 게이트에는 교정할 숫자를 두지 않는다. 예전에는 "주입 ≥ 20000 tok" 이었는데 그 값은
# Qwen 관측치에서 온 것이라, 모델마다 맞추면 **기계 고장**과 **이 모델은 재사용이 적음**
# 을 같은 실패로 취급하게 된다. 뒤엣것은 버릴 실패가 아니라 결과다. 그래서 게이트는
# "주입이 0 인가" 만 보고, 실제 주입량과 재사용률은 결과 표의 열로 싣는다.
#
# 팔마다 서버를 새로 띄운다 — 한 서버에서 이어 재면 앞 프로브가 미러를 데워놔
# 뒤 팔의 주입률이 부풀려진다 (content-key 매칭은 세션이 아니라 내용 기준).
#
# 사용: ASTKV_MODEL=llama bash scripts/run_ttft_ab.sh
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib_serverkill.sh"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=$ROOT/envs/vllm/bin/python
ASTKV_PY=$PY
export ASTKV_MODEL=${ASTKV_MODEL:-qwen}
WL=${TTFT_WL:-$ROOT/data/traces/rag_bugloc_m_open.jsonl}
REPS=${TTFT_REPS:-3}
# 중단된 실행을 이어 채울 때만 쓴다 (예: r2 짝만 다시 → TTFT_REP_START=2).
# 재는 조건은 그대로이고 시작 반복 번호만 옮긴다. 집계는 r0 부터 전부 읽는다.
REP_START=${TTFT_REP_START:-0}
CONC=${TTFT_CONC:-8}
MT=1                                  # TTFT 정의 — 바꾸지 말 것
TAG=$("$PY" "$ROOT/scripts/model_select.py" tag) || exit 1
# 같은 모델을 다른 문맥으로 잴 때만 쓴다 (예: TTFT_WL=...s_open.jsonl TTFT_TAG_SUFFIX=_s).
# 결과 파일은 TAG 로만 구분되므로(§3-3) 안 주면 앞서 잰 m 결과를 덮어쓴다.
TAG="$TAG${TTFT_TAG_SUFFIX:-}"
LOGDIR=$ROOT/results/ttft_$TAG
mkdir -p "$LOGDIR"

CK_ENV=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=256
        ASTKV_MIRROR_DEDUP=1 ASTKV_MIRROR_TOK=${TTFT_MIRROR_TOK:-800000} ASTKV_CLAIM=1)
# 09-11: TTFT_MIRROR_TOK — 미러 창 축소 곡선(호스트 메모리 한도 답)에만 쓴다. 본표는 80만 고정.
#        TTFT_CK_EXTRA  — 재사용 팔 서버에 env 추가 (예: "ASTKV_NO_CUT=1", "ASTKV_RECOMP=1"). run_quality_512 의 QUAL_CK_EXTRA 와 같은 꼴.
[ -n "${TTFT_CK_EXTRA:-}" ] && CK_ENV+=($TTFT_CK_EXTRA)

# arm <라벨> <주입필요?> <env...>
arm() {
  local label=$1 need=$2; shift 2
  echo "===== [$label] 기동 $(date +%H:%M:%S) ====="
  if ! env "$@" bash "$ROOT/scripts/serve.sh" off > "$LOGDIR/serve_$label.log" 2>&1; then
    echo "   ❌ [$label] 기동 실패"; tail -8 "$LOGDIR/serve_$label.log"; return 1
  fi
  # 앞 실행 산출물이 남아 있으면 프로브가 죽어도 성공처럼 보인다 (2026-08-25 사고).
  rm -f "$ROOT/results/rag_ttft_$label.json"
  PROBE_MAX_TOKENS=$MT ASTKV_ROOT=$ROOT "$PY" "$ROOT/scripts/rag_serve_probe.py" \
    "$label" "$WL" "$CONC" 2>&1 | tee "$LOGDIR/probe_$label.log" | grep -E "모델|후반"
  if [ ! -s "$ROOT/results/rag_ttft_$label.json" ]; then
    echo "   ❌ [$label] 프로브 산출 없음 — 프로브가 죽었다"
    tail -6 "$LOGDIR/probe_$label.log"; return 1
  fi
  cp "$HOME/vllm_serve_check.log" "$LOGDIR/server_$label.log" 2>/dev/null
  local ntb; ntb=$(grep -c "Traceback" "$LOGDIR/server_$label.log" 2>/dev/null); ntb=${ntb:-0}
  [ "$ntb" -ne 0 ] && { echo "   ❌ [$label] Traceback ${ntb}건 — arm 무효"; return 1; }
  if [ "$need" = 1 ]; then
    local raw cnt tok
    raw=$(grep -o 'ckey [0-9,]*건/[0-9,]*tok' "$LOGDIR/server_$label.log" 2>/dev/null | tail -1)
    cnt=$(echo "$raw" | sed 's/ckey //; s/건.*//; s/,//g'); cnt=${cnt:-0}
    tok=$(echo "$raw" | sed 's/.*\///; s/tok//; s/,//g');   tok=${tok:-0}
    echo "$cnt $tok" > "$LOGDIR/inj_$label.txt"
    echo "   [$label] 주입 ${cnt}건 / ${tok} tok"
    # 교정값 없는 게이트: 0 이면 기계가 안 돈 것이다. 적게 주입되는 것은 결과이므로
    # 여기서 막지 않고 아래 집계의 재사용률 열로 드러낸다.
    if [ "$cnt" -eq 0 ] || [ "$tok" -eq 0 ]; then
      # 09-13: 게이트 팔(정책·스트림 게이트)은 설계상 주입 0 이 정상 — TTFT_ALLOW_ZERO_INJ=1 이면 결과로 기록하고 계속
      if [ "${TTFT_ALLOW_ZERO_INJ:-0}" = 1 ]; then echo "   [$label] 주입 0 (게이트 팔 — 허용)"; else
      echo "   ❌ [$label] 주입 0 — 재사용 팔이 성립하지 않는다 (기계 확인 필요)"; return 1; fi
    fi
  fi
  echo "   [$label] ✅ Traceback 0"
}

echo "########## TTFT A/B  모델=$TAG  동시-$CONC  max_tokens=$MT  반복 $REP_START..$((REPS-1)) ##########"
echo "워크로드 $(basename "$WL")   로그 $LOGDIR"
for r in $(seq $REP_START $((REPS-1))); do
  arm "tt${TAG}_r${r}off" 0 || exit 1
  arm "tt${TAG}_r${r}x0"  1 "${CK_ENV[@]}" || exit 1
done
astkv_kill_servers

echo; echo "########## 집계 ##########"
"$PY" - "$ROOT" "$TAG" "$REPS" "$WL" "$CONC" << 'PYEOF'
import json, os, sys, statistics as st
root, tag, reps, wl = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
conc = int(sys.argv[5])          # 09-05: l 은 KV 예산 때문에 동시-4 로 재므로 산출물에 동시성을 남긴다
sys.path.insert(0, f'{root}/scripts')
from model_select import resolve_model
LOGDIR = f'{root}/results/ttft_{tag}'

def cost(label):
    p = f'{root}/results/rag_ttft_{label}.json'
    if not os.path.exists(p): return None
    v = json.load(open(p))
    return st.mean(v[len(v)//2:])          # 후반 절반 평균 = 주지표

def inj(label):
    p = f'{LOGDIR}/inj_{label}.txt'
    if not os.path.exists(p): return None
    c, t = open(p).read().split()
    return int(c), int(t)

# 전체 프롬프트 토큰 — 재사용률의 분모. 응답을 만든 모델의 토크나이저로 센다
# (handoff_20260830 §10-3 의 "실제 주입 / 전체 토큰" 과 같은 정의).
from transformers import AutoTokenizer
model = resolve_model(root)
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
total = sum(len(tok.apply_chat_template(json.loads(l)['msgs'], tokenize=True,
                                        add_generation_prompt=True, return_dict=False))
            for l in open(wl))

rows = []
print(f"{'반복':>4} {'off':>9} {'재사용만':>10} {'차':>9} {'주입 tok':>10} {'재사용률':>9}")
for r in range(reps):
    a, b = cost(f'tt{tag}_r{r}off'), cost(f'tt{tag}_r{r}x0')
    ij = inj(f'tt{tag}_r{r}x0')
    if a is None or b is None:
        print(f'{r:>4} {"(없음)":>9}'); continue
    rate = ij[1] / total * 100 if ij else float('nan')
    rows.append((a, b, ij[1] if ij else 0, rate))
    print(f'{r:>4} {a:>8.3f}s {b:>9.3f}s {(b-a)/a*100:>+8.1f}% {ij[1] if ij else 0:>10,d} {rate:>8.1f}%')

if rows:
    ao = st.mean(x[0] for x in rows); bo = st.mean(x[1] for x in rows)
    ra = st.mean(x[3] for x in rows)
    sd = st.pstdev([(y-x)/x*100 for x, y, _, _ in rows]) if len(rows) > 1 else 0.0
    print(f"\n  전체 프롬프트 토큰 {total:,d} ({tag} 토크나이저)")
    print(f"  평균  off {ao:.3f}s → 재사용만 {bo:.3f}s   **{(bo-ao)/ao*100:+.1f}%**  "
          f"(반복 SD {sd:.1f}%p)   재사용률 {ra:.1f}%")
    print(f"  Qwen 기준값: off 13.32s → 10.98s  −17.6%,  재사용률 61.8%")
    print( "   (동시-8, max_tokens=1, 문맥 m, 3회. 재사용률 = 실제 주입 / 전체 토큰)")
    json.dump({'model': tag, 'model_path': model, 'workload': os.path.basename(wl),
               'conc': conc, 'total_prompt_tokens': total,
               'reps': [{'off': x[0], 'x0': x[1], 'inj_tok': x[2], 'reuse_pct': x[3]}
                        for x in rows],
               'off': ao, 'x0': bo, 'delta_pct': (bo-ao)/ao*100, 'reuse_pct': ra},
              open(f'{LOGDIR}/summary.json', 'w'), indent=1)
    print(f"  저장: results/ttft_{tag}/summary.json")
PYEOF
echo "완료 $(date +%H:%M:%S)"
