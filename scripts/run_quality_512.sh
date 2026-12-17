#!/bin/bash
# run_quality_512.sh — 품질 판정용 긴 생성. off vs 재계산 0%(주입만) 두 팔만.
#
# 왜: 지금까지 품질을 max_tokens=64 로 쟀는데 그건 답의 **서론**에서 잘린다.
# 2026-08-25 밤 채점에서 22쌍 중 20쌍이 "표현만 다름" 으로 나왔으나, 서론만 보고
# 내린 판정이라 뒷부분의 내용 차이를 못 봤다. 512 토큰으로 늘려 다시 본다.
#
# 판정 절차는 동일: 완전일치 수를 세고, 다른 것만 라벨 가리고 내용 비교.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib_serverkill.sh"   # 서버만 골라 죽인다(에이전트 셸 보호)
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=$ROOT/envs/vllm/bin/python
ASTKV_PY=$PY
WL=${QUAL_WL:-$ROOT/data/traces/rag_django_n40_k16.jsonl}
MT=${QUAL_MT:-512}
CONC=${QUAL_CONC:-1}      # 품질은 순차(1)가 기본. 동시-8 재현성 확인용으로 8 을 넘긴다.
TAG=${QUAL_TAG:-q512}
LOGDIR=$ROOT/results/quality_$TAG
mkdir -p "$LOGDIR"

CK_ENV=(ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=256
        ASTKV_MIRROR_DEDUP=1 ASTKV_MIRROR_TOK=800000 ASTKV_CLAIM=1)
# 선별 재계산을 켤 때 쓴다: QUAL_CK_EXTRA="ASTKV_RECOMP=1"
# 신호·비율은 프로브가 환경에서 읽는다(RECOMP_SIG / RECOMP_X / RECOMP_SPANS).
[ -n "${QUAL_CK_EXTRA:-}" ] && CK_ENV+=($QUAL_CK_EXTRA)

run_arm() {                       # run_arm <라벨> <주입필요?> <env...>
  local label=$1 need=$2; shift 2
  echo "===== [$label] 기동 $(date +%H:%M:%S) ====="
  if ! env "$@" bash "$ROOT/scripts/serve.sh" off > "$LOGDIR/serve_$label.log" 2>&1; then
    echo "   ❌ [$label] 기동 실패"; tail -8 "$LOGDIR/serve_$label.log"; return 1
  fi
  rm -f "$ROOT/results/rag_text_$label.json" "$ROOT/results/rag_ttft_$label.json"
  PROBE_MAX_TOKENS=$MT ASTKV_ROOT=$ROOT "$PY" "$ROOT/scripts/rag_serve_probe.py" \
    "$label" "$WL" "$CONC" 2>&1 | tee "$LOGDIR/probe_$label.log" | grep -E "후반|TPOT"
  # 프로브가 죽어도 서버 로그엔 Traceback 이 없다. 산출물로 확인한다.
  # rag_ttft_*.json 은 MT 값과 무관하게 항상 나오므로 이것이 보편 검사다.
  if [ ! -s "$ROOT/results/rag_ttft_$label.json" ]; then
    echo "   ❌ [$label] 프로브 산출 없음 — 프로브가 죽었다"
    tail -6 "$LOGDIR/probe_$label.log"; return 1
  fi
  # max_tokens=1 이면 프로브가 비스트리밍 경로라 **텍스트를 안 남긴다**(정상).
  # 무조건 요구하면 비용 축(MT=1) 실행이 전부 실패로 잘린다 — 2026-08-27 실제 발생,
  # off 팔 4개만 돌고 ck 팔이 한 번도 안 돌았다.
  if [ "$MT" -gt 1 ] && [ ! -s "$ROOT/results/rag_text_$label.json" ]; then
    echo "   ❌ [$label] 출력 텍스트 없음 — 프로브가 죽었다"
    tail -6 "$LOGDIR/probe_$label.log"; return 1
  fi
  cp "$HOME/vllm_serve_check.log" "$LOGDIR/server_$label.log" 2>/dev/null
  # `|| echo 0` 금지: grep -c 는 0건에도 "0" 출력 + 종료코드 1 → 게이트 무력화
  local ntb; ntb=$(grep -c "Traceback" "$LOGDIR/server_$label.log" 2>/dev/null); ntb=${ntb:-0}
  [ "$ntb" -ne 0 ] && { echo "   ❌ [$label] Traceback ${ntb}건 — arm 무효"; return 1; }
  if [ "$need" = 1 ]; then
    # 교정값 없는 게이트 (2026-09-03). 예전에는 "주입 ≥ 20000 tok" 이었는데 그 값은 Qwen
    # 관측치라, 모델을 바꾸면 **기계 고장**과 **이 모델은 재사용이 적음**을 같은 실패로
    # 취급한다. 뒤엣것은 버릴 실패가 아니라 결과다. 0 만 막고 실제 주입량·재사용률은
    # 집계에서 표의 열로 싣는다 (handoff_20260903 §3-5).
    local raw cnt tok
    raw=$(grep -o 'ckey [0-9,]*건/[0-9,]*tok' "$LOGDIR/server_$label.log" 2>/dev/null | tail -1)
    cnt=$(echo "$raw" | sed 's/ckey //; s/건.*//; s/,//g'); cnt=${cnt:-0}
    tok=$(echo "$raw" | sed 's/.*\///; s/tok//; s/,//g');   tok=${tok:-0}
    echo "$cnt $tok" > "$LOGDIR/inj_$label.txt"
    echo "   [$label] 주입 ${cnt}건 / ${tok} tok"
    if [ "$cnt" -eq 0 ] || [ "$tok" -eq 0 ]; then
      echo "   ❌ [$label] 주입 0 — 재사용 팔이 성립하지 않는다 (기계 확인 필요)"; return 1
    fi
  fi
  echo "   [$label] ✅ Traceback 0"
}

# 모델 (ASTKV_MODEL, 기본 qwen). serve.sh·프로브·집계가 같은 출처(scripts/model_select.py)를
# 읽는다. 결과 파일명은 TAG 로만 구분되므로 **모델이 다르면 TAG 도 다르게** 줄 것
# (예: QUAL_TAG=llama_q512) — 아니면 Qwen 결과를 덮어쓴다.
MODEL_PATH=$("$PY" "$ROOT/scripts/model_select.py") || exit 1
echo "########## 긴 생성 품질 판정  max_tokens=$MT  동시-$CONC  태그=$TAG ##########"
echo "   모델 $MODEL_PATH"
if [ "${QUAL_SKIP_OFF:-0}" = 1 ]; then echo "  (off 생략 — QUAL_SKIP_OFF; 재계산 팔은 기존 off 와 비교)"; else run_arm "${TAG}off" 0 || exit 1; fi   # 09-08 복원
if [ "${QUAL_OFF_ONLY:-0}" != "1" ]; then
  run_arm "${TAG}x0"  1 "${CK_ENV[@]}" || exit 1
fi

[ "${QUAL_OFF_ONLY:-0}" = "1" ] && { echo "완료(off 만) $(date +%H:%M:%S)"; exit 0; }
echo; echo "########## 1차 집계 (완전일치 수) ##########"
"$PY" - "$ROOT" "$TAG" "$WL" "$LOGDIR" << 'PYEOF'
import json, os, sys, difflib, statistics as st
from transformers import AutoTokenizer
root, tag, wl, logdir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, f'{root}/scripts')
from model_select import resolve_model
model = resolve_model(root)        # ASTKV_MODEL — 서버·프로브와 같은 모델의 토크나이저
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
print(f"  모델 {model}")

# 재사용률 = 실제 주입 토큰 / 전체 프롬프트 토큰 (handoff_20260830 §10-3 과 같은 정의).
# 모델마다 다른 것이 정상이고 그 자체가 결과다 — 통제할 대상이 아니다.
reuse_pct = inj_tok = None
_p = f'{logdir}/inj_{tag}x0.txt'
if os.path.exists(_p):
    _c, inj_tok = (int(x) for x in open(_p).read().split())
    _total = sum(len(tok.apply_chat_template(json.loads(l)['msgs'], tokenize=True,
                                             add_generation_prompt=True, return_dict=False))
                 for l in open(wl))
    reuse_pct = inj_tok / _total * 100
    print(f"  주입 {inj_tok:,d} tok / 전체 {_total:,d} tok → 재사용률 {reuse_pct:.1f}%")
off = json.load(open(f'{root}/results/rag_text_{tag}off.json'))
ck  = json.load(open(f'{root}/results/rag_text_{tag}x0.json'))
ks = sorted(set(off) & set(ck), key=int)
rs, exact = [], 0
for k in ks:
    a = tok.encode(off[k], add_special_tokens=False)
    b = tok.encode(ck[k],  add_special_tokens=False)
    rs.append(difflib.SequenceMatcher(None, a, b).ratio()); exact += (a == b)
lens = [len(tok.encode(off[k], add_special_tokens=False)) for k in ks]
print(f"  생성 길이(off) 중앙값 {st.median(lens):.0f} tok  (max_tokens 설정과 비교할 것)")
print(f"  완전일치 {exact}/{len(ks)}   유사도 평균 {st.mean(rs):.3f}   "
      f"<0.3 {sum(1 for r in rs if r<0.3)}건")
json.dump({'model': model, 'exact': exact, 'n': len(ks), 'mean': st.mean(rs),
           'lt03': sum(1 for r in rs if r < 0.3), 'ratios': rs,
           'gen_len_median': st.median(lens),
           'inj_tok': inj_tok, 'reuse_pct': reuse_pct},
          open(f'{root}/results/quality_{tag}/summary.json', 'w'))
print(f"\n  → 다른 답만 골라 라벨 가리고 내용 채점하는 것이 2단계다.")
PYEOF
echo "완료 $(date +%H:%M:%S)"
