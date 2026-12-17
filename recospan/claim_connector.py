"""claim_connector.py — 설계안 D: 스케줄러 수준 claim-skip (vLLM KVConnector V1).

무엇 (entry_dedup §6o Path B)
  forward 안에서 토큰을 빼는 기존 skip(세그먼트/qpos)은 attention 메타데이터를
  바꿔 커널-디스패치 비용을 냈다. 여기서는 **스케줄러가** hit-스팬을 아예 계산
  대상에서 제외한다: 스팬을 external-computed 로 전진시키고 KV 는 forward 전에
  paged cache 로 직접 주입한다. forward 는 항상 연속-접미 청크만 보므로 표준
  FA2 경로가 그대로 돈다 — 세그먼트 기계 전체(구멍 계산·qpos·fill op)가 필요 없다.

역할 분리 (vLLM 이 커넥터를 스케줄러/워커 프로세스에 하나씩 만든다)
  SCHEDULER: 요청별 fingerprint map 파싱(sampling_params.extra_args, 워커와 동일
    소스) + **미러 원장**(_mirror: 워커 테이블에 어떤 (fp,pos,len) 이 기록됐는지의
    사본). 워커의 record 규칙(청크 ≥ MIN_CHUNK, 스팬 완전 포함, miss 만 기록)을
    scheduler_output 의 청크 경계로 그대로 재현한다 — 프로세스가 달라 실물 테이블을
    볼 수 없기 때문이다. claim 은 "미러에 있는 스팬이 현재 위치에서 정확히 시작"
    할 때만 성립한다.
  WORKER: build_connector_meta 로 받은 claim 들에 대해 start_load_kv(forward 직전,
    같은 CUDA 스트림)에서 세션 테이블의 엔트리를 paged KV cache 슬롯에 index_copy.

정합성 전제 (serve.sh 가 강제)
  - ASTKV_CACHE_BUDGET_MB=0 (LRU 축출 없음): 축출은 미러가 재현할 수 없다.
  - ASTKV_ASYNC_RECORD=0: 지연 insert 는 claim 이 소비하는 시점(다음 스텝의
    start_load_kv)보다 늦을 수 있다. sync record 는 forward 중 완료 → 다음 스텝의
    claim 이 항상 실물을 본다.
  - ASTKV_SEGMENT=off, ASTKV_PROMOTE=0, ASTKV_ENTRY_DTYPE 미설정(bf16),
    ASTKV_GPU_CACHE=0 (CPU pinned + 무제한): v0 범위.
  미러가 있다고 한 엔트리가 워커에 없으면 **RuntimeError 로 즉사**한다 — 스팬이
  계산도 주입도 안 된 채 지나가면 조용한 출력 오염이므로 죽는 쪽이 옳다.

무손실 아님 (§6o에 기록)
  claim 은 청크 경계를 바꾼다. MIN_CHUNK 게이트와 같은 이유(청크 길이 → 커널
  디스패치 → 비트 발산)로 off 와 비트 동일이 아니다. 검증 목표는
  (1) 주입 KV 의 비트 정확성(재계산 대비), (2) 출력 텍스트 일치율이다.
"""
import os
from dataclasses import dataclass, field

import torch

from recospan.cache_scope import peek_table, table_key
from recospan.fingerprint_map_encode import (
    decode_recomp,
    decode_fingerprint_map,
    decode_session_id,
)

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)

# 워커 record 게이트와 반드시 같은 값이어야 미러가 정확하다.
MIN_CHUNK = int(os.environ.get("ASTKV_MIN_CHUNK", "2048"))
# 이 길이 미만의 claim 은 안 한다 — 스팬당 스케줄링 라운드 1회가 비용이므로
# 짧은 스팬은 라운드 폭발(§6o: sk8 기하에서 D 가 지는 이유)만 만든다.
CLAIM_MIN = int(os.environ.get("ASTKV_CLAIM_MIN", "64"))
STATS_EVERY = int(os.environ.get("ASTKV_CLAIM_STATS_EVERY", "200"))
# 진단용 분리 스위치: 청크 컷(경계 변화)은 그대로 두고 claim(주입)만 끈다.
# base0 vs cutonly = 순수 청크-경계 비트 발산, cutonly vs cl64 = 순수 주입 효과.
CUT_ONLY = os.environ.get("ASTKV_CLAIM_CUTONLY", "0") == "1"
# 09-28 진단용 (mirror 전용): 기록·매칭·청크 컷은 그대로 두고 **주입만** 끈다.
# CUT_ONLY 는 TIER=mirror 경로에 닿지 않아(아래 mirror 분기가 먼저 반환) 따로 둔다.
# 쓰임: off / 기록만(이 값 1) / 재사용 세 팔로 "이득 = 건너뛴 계산 − 주입·기록 비용" 을
# 항별로 잰다. 기본 0 = 기존 동작.
MIR_RECORD_ONLY = os.environ.get("ASTKV_MIRROR_RECORD_ONLY", "0") == "1"

# ── TIER=mirror: 세션별 CPU KV 미러 (2026-08-18, entry_dedup §6q) ──────────────
# D(claim)의 실패 분석이 준 재해석: 이 워크로드의 TTFT 는 축출-미스 재계산이
# 지배한다(off 도 hit 59→9% 추락). 기회는 D 가 본 568k tok/run 그대로인데,
# D 는 스팬당 스케줄링 라운드로 지불하다 죽었다. mirror 는 같은 기회를
# **라운드 0** 으로 먹는다: 계산된 전 구간을 (session, position) 좌표로 CPU 에
# 기록해 두고, 재방문 시 prefix-hit 프런티어부터의 연속 구간을 admission 의
# 표준 external-KV 경로 **한 번**으로 주입한다. 스케줄러 패치(ASTKV_CLAIM)와
# 컷은 전혀 쓰지 않는다. fp map 도 안 쓴다(session_id 만) — AST 와 독립인
# 위치-키 계층이고, AST-선별 기록은 그 위의 메모리-제약 모드다.
TIER = os.environ.get("ASTKV_TIER", "ast")          # ast | mirror
RING_SLOTS = int(os.environ.get("ASTKV_RING_SLOTS", "16"))
GBUF_SLOTS = int(os.environ.get("ASTKV_GBUF_SLOTS", "4"))
# 미러 총량 상한 (rank 당, 토큰 단위 LRU — 스케줄러가 결정해 meta 로 지시하므로
# 워커와 결정론적으로 일치한다). **활성 세트 전체를 덮어야 한다**: p14 실측
# 세션 평균 23.4k × 14 ≈ 328k tok. 게다가 replay 는 세션 라운드로빈이라
# 상한 미달 시 LRU 가 "다음에 올 세션"을 정확히 골라 내리는 최악 패턴 —
# 96k/240k 모두 evict 244회/run 스래싱으로 hit≈0 이었다. 440k ≈ 21.5GB/rank
# pageable(총 43GB, v0 실측으로 감내 검증). pinned 는 주입 스테이징만.
MIRROR_TOK = int(os.environ.get("ASTKV_MIRROR_TOK", "440000"))
# 기록 선별: all(기본) = 계산 전 구간 / ast = fp-스팬 bounding 병합 구간만.
# ast 는 "캐시할 가치가 있는 영역을 AST 가 알려준다"는 선별 모드 — 스팬 사이
# 갭(≤ MIRROR_SEL_GAP)을 이어붙여 suffix-claim 의 연속성을 지키면서 기록량을
# 줄인다 (전량 미러 대비 메모리 절감 vs TTFT 이득 트레이드오프 측정용).
MIRROR_SEL = os.environ.get("ASTKV_MIRROR_SEL", "all")
MIRROR_SEL_GAP = int(os.environ.get("ASTKV_MIRROR_SEL_GAP", "256"))
# 디코드-구간 기록 (기본 on): 디코드 KV 는 청크 길이 1 로 계산된 값이라 프리필
# 재계산 값과 비트가 다르다(MIN_CHUNK 게이트와 같은 기전). 출력-일치 검증에서
# 이 발산의 몫을 분리하려면 0 으로 — 프리필 구간만 기록한다(v0 방식).
MIRROR_DECODE = os.environ.get("ASTKV_MIRROR_DECODE", "1") == "1"
# content-key 주입 (entry_dedup §6r/§6s, T09 경로). off | oracle | rot.
#   oracle: 위치-이동 매칭 구간을 **회전 없이** 주입 — RoPE 위상이 틀려 출력은
#   무효, TTFT 상한 측정 전용 (기존 hit_oracle 과 같은 관행).
#   rot: K 에 RoPE Δ-rotation(R(dst−src)) 적용 후 주입 — 위상은 정확해지고
#   문맥-혼합 오차만 남는다 (CacheBlend 계열의 근사). V 는 위치-무관.
MIRROR_CKEY = os.environ.get("ASTKV_MIRROR_CKEY", "off")
# content-key run 최소 길이. §6r 실측: 1024+ 연속이 이동-몫의 61% — 요청당
# 대형 run ~3-4개라 mid-prefill 라운드가 소수로 유지된다.
CKEY_MIN = int(os.environ.get("ASTKV_CKEY_MIN", "1024"))
# 내용-중복 기록 제거: 전역 인덱스에 이미 있는 구간은 기록하지 않는다 (소스는
# 기존 세션 것을 쓴다). RAG 형 콜드-세션 스트림에선 자기-재방문(위치-키)이
# 없어 자기-기록의 가치가 0 인데 기록 비용은 모든 요청에 곱해진다 — dedup 이
# 그 비용을 신규-내용 몫으로 줄인다. 멀티턴(위치-키 가치 있음)에선 끌 것.
MIRROR_DEDUP = os.environ.get("ASTKV_MIRROR_DEDUP", "0") == "1"
# claim 경로 상세 로그 (디버그 전용 — 성능 측정에서는 반드시 0)
CLAIM_DEBUG = os.environ.get("ASTKV_CLAIM_DEBUG", "0") == "1"
# 09-11 처방 2 후보: 프리필 청크를 claim 경계에서 끊지 않는다 (astkv_next_claim_start 가 항상 None).
# claim 은 스케줄 라운드 경계(청크 시작)에서만 잡히므로 조각 많은 긴 요청의 라운드 수가 off 와 같아진다.
# 대가: 청크 중간에서 시작하는 스팬은 다음 라운드 경계까지 놓친다(재사용률 소폭 감소). 기본 0 = 기존 동작.
NO_CUT = os.environ.get("ASTKV_NO_CUT", "0") == "1"
# 09-12 처방 1 보완: 길이 게이트가 끈 요청(astkv_reuse=0)은 기록도 하지 않는다 (ASTKV_GATE_RECORD=1).
# 근거: Agentless 스트림에서 정책 팔이 주입 0 인데 +9.5% — 기록 경로 비용. 짧은 요청은 소스로서의 가치도 낮다. 기본 0 = 기존 동작(기록 유지).
GATE_RECORD = os.environ.get("ASTKV_GATE_RECORD", "0") == "1"
# 09-13 처방 1 최종형 — 스트림 단위 재사용률 게이트 (ASTKV_STREAM_GATE=1).
#   요청 도착 시 프롬프트를 셀 단위로 해시해 "그림자 인덱스"(KV 와 별개로 항상 유지하는 16-gram 해시 사전)와 대조 → 주입 가능 토큰 비율 r.
#   직전 N 개 요청의 r 평균 ≥ R 이면 켬(주입·기록), 아니면 둘 다 끔. 길이 규칙(L ≥ LMIN, 0 = 무시)과 OR.
#   그림자 인덱스는 게이트와 무관하게 모든 요청의 계산 청크를 인덱싱(CPU 해시만, KV 복사 없음) — 꺼진 상태에서도 r 이 회복돼 다시 켜질 수 있다.
STREAM_GATE = os.environ.get("ASTKV_STREAM_GATE", "0") == "1"
STREAM_GATE_R = float(os.environ.get("ASTKV_STREAM_GATE_R", "0.3"))
STREAM_GATE_N = int(os.environ.get("ASTKV_STREAM_GATE_N", "20"))
STREAM_GATE_LMIN = int(os.environ.get("ASTKV_STREAM_GATE_LMIN", "0"))
STREAM_GATE_TOK = int(os.environ.get("ASTKV_STREAM_GATE_TOK", os.environ.get("ASTKV_MIRROR_TOK", "800000")))  # 그림자 인덱스 창
# content-key 인덱스의 해시당 소스 후보 수. 1 이면 흔한 gram(파일 헤더·import
# 줄)이 첫-등장 위치로 고정돼 잘못된 소스에서 확장이 즉사한다 — 후보 여럿을
# 두고 최장 run 을 고른다.
CKEY_CAND = int(os.environ.get("ASTKV_CKEY_CAND", "4"))
# 품질 완화 (P5): rot 주입은 문맥-혼합 오차가 남는다 — run 경계와 질의-근접부가
# 취약하다. TRIM = run 양끝을 재계산으로 남김, TAIL = 프롬프트 후미 보호.
CKEY_TRIM = int(os.environ.get("ASTKV_CKEY_TRIM", "0"))
CKEY_TAIL = int(os.environ.get("ASTKV_CKEY_TAIL", "0"))
# 주기적 재계산 앵커 (CacheBlend 선택적-재계산의 균일-간격 경량 근사):
# claim 을 SPAN 으로 캡하고, 직전 claim 끝에서 GAP 토큰은 강제로 재계산한다 —
# 주입 KV 의 문맥-혼합 오차를 주기적으로 '진짜 문맥' 계산이 보정한다.
CKEY_SPAN = int(os.environ.get("ASTKV_CKEY_SPAN", "0"))   # 0 = 무제한
CKEY_GAP = int(os.environ.get("ASTKV_CKEY_GAP", "0"))     # 0 = 없음
# T30 선별 재계산: 요청이 xargs 로 넘긴 구간 [(a,b), ...] 안에서는 주입을 금지하고
# 모델이 직접 계산하게 한다. CKEY_SPAN/GAP 이 균일 간격 고정인 것과 달리 임의
# 구간이라 신호(uniform/ast/oracle)를 바꿔 끼울 수 있다. 신호 계산은 클라이언트
# 몫 — 스케줄러 핫패스에서 AST 파싱을 하지 않고, 신호 교체가 서버를 안 건드린다.
RECOMP = os.environ.get("ASTKV_RECOMP", "0") == "1"
# 10-17 청크 저장소 (선행 방법 EPIC·CacheBlend 팔 전용, TIER=mirror 위에서만).
#   미러(이전 요청 기록 + 내용 해시 매칭)를 쓰지 않는다. 클라이언트가 명시한다:
#     compile 요청 xargs 'astkv_chunk_put' = "cid:a:b;..."  → 그 요청 [a,b) 의 KV 를 cid 로 저장
#     link 요청   xargs 'astkv_chunk_get' = "cid:dst:n;..." → 저장된 cid 를 [dst,dst+n) 에 주입
#   (EPIC 의 cache ID 방식. 내용 해시 매칭·자기 기록·CKEY_MIN 없음.) 위치가 다르므로 K 는
#   R(dst−src) 회전(MIRROR_CKEY=rot 필수). 재계산 구간(ASTKV_RECOMP)은 주입을 자른다 — LegoLink-k 의
#   앞 k 토큰, CacheBlend 오프라인 15%. 저장 위치는 워커 CPU 버퍼(미러와 같은 경로).
#   CHUNK_TOK = 청크 저장소 토큰 한도(LRU, 청크 통째 축출). 기본은 본표 미러와 같은 80만.
CHUNK = os.environ.get("ASTKV_CHUNK", "0") == "1"
CHUNK_TOK = int(os.environ.get("ASTKV_CHUNK_TOK", "800000"))
CHUNK_MIN = int(os.environ.get("ASTKV_CHUNK_MIN", "16"))   # 이보다 짧은 주입은 안 함(라운드 비용)
# 10-17 CacheBlend 오프라인 편차 수집: link 요청 xargs 'astkv_chunk_dev'="cid:dst:n;..." 이면 주입 없이
#   그냥 계산하고, 계산이 끝난 [dst,dst+n) 의 K 를 층마다 블록에서 꺼내 청크 저장소의 K(R(dst−src) 회전)와
#   비교 → 토큰별 제곱 L2(헤드·차원 합) (L, n) fp32 를 DEV_DIR 에 저장. 1층 행이 CacheBlend 공식 구현
#   (LMCache: 0·1층 전체 재계산 후 1층 K 차이로 선택)과 같은 기준이다 — 0층을 전체 재계산하면 1층 K 는
#   곧 전체 프리필의 1층 K 이므로.
CHUNK_DEV_DIR = os.environ.get("ASTKV_CHUNK_DEV_DIR", "")
# 10-17: 주입 통계 로그 주기. 50 이면 마지막 0~49건이 로그에 안 남아 체인이 읽는 주입 토큰이 낮게 잡힌다
#   (sphinx20 LegoLink-0: 로그 495k / 실제 약 599k). 기본은 예전과 같은 50, 선행 비교·이어 재기 체인은 1.
FILL_LOG_EVERY = max(1, int(os.environ.get("ASTKV_FILL_LOG_EVERY", "50")))
# 기록 경로 타이밍 계측 (진단 전용 — 성능 측정에서는 0). 2026-08-24 flush 스레드
# 수정 후 기록 비용 +23.5% 의 정체를 귀속하기 위해 도입.
TIMING = os.environ.get("ASTKV_TIMING", "0") == "1"
# 11-12 계측 전용 (기본 0 = 동작 변화 없음). 스케줄러 쪽에서 요청 도착·주입 구간·스텝·종료를 시각과 함께 한 줄씩 남긴다.
# 구간 수·길이, 요청당 스케줄 스텝, 조회 시간, 동시 요청끼리의 재사용을 로그에서 집계한다. TTFT 측정 실행에는 켜지 말 것.
SPANLOG = os.environ.get("ASTKV_SPANLOG", "0") == "1"


def _slog(ev, **kw):
    import json as _j, time as _t
    print("[SPANLOG] " + _j.dumps(dict(ev=ev, t=round(_t.time(), 4), **kw)), flush=True)


@dataclass
class AstkvClaimMeta(KVConnectorMetadata):
    """스케줄러→워커. 순수 파이썬 타입만 담아 직렬화(pickle) 문제를 피한다.

    claims 항목: (req_id, skey, start_pos, n_tokens,
                  spans=[(fp, pos, n), ...], block_ids=[int, ...])
    block_ids 는 요청의 **전체** 블록 리스트(그룹 0) — 절대 위치 p 의 슬롯은
    block_ids[p // block_size] * block_size + p % block_size.
    """
    claims: list = field(default_factory=list)
    # TIER=mirror 전용. records: 이번 스텝 계산 청크 중 미러에 없던 구간의 기록
    # 지시 [(skey, start, len, block_ids)], evicts: LRU 로 통째 내릴 세션 [skey].
    records: list = field(default_factory=list)
    evicts: list = field(default_factory=list)
    # 10-17 CHUNK 편차 수집: [(파일 이름, 청크 skey, src_start, dst_start, n, block_ids)]
    devs: list = field(default_factory=list)


class AstkvClaimConnector(KVConnectorBase_V1, SupportsHMA):

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self._block_size = vllm_config.cache_config.block_size
        if role == KVConnectorRole.SCHEDULER:
            # req_id -> (fmap 정렬 [(s,e,fp)...], starts 정렬 [s...],
            #            by_start {s: [(e,fp)...]}, skey)
            self._fp: dict = {}
            self._mirror: set = set()          # (skey, fp, pos, n)
            self._staged: dict = {}            # req_id -> (pos, n, spans)
            # T30: req_id -> 재계산 구간 튜플, 그리고 이분탐색용 시작 위치 목록
            self._recomp: dict = {}
            self._recomp_st: dict = {}
            self._pending: list = []           # 확정 claim (이번 스텝 meta 로)
            self._stat = {"claims": 0, "tokens": 0, "spans": 0, "mirror": 0}
            # TIER=mirror: 세션 커버리지(병합 구간)와 토큰-단위 LRU 원장
            self._cov: dict = {}               # skey -> [(s,e), ...] 정렬 병합
            self._sess_of: dict = {}           # req_id -> skey
            self._touch: dict = {}             # skey -> 마지막 접근 스텝
            self._step = 0
            self._tok_total = 0                # 미러 총 토큰 (rank 무관 좌표 수)
            self._blocks: dict = {}            # req_id -> 전체 블록 리스트 (그룹 0)
            self._req: dict = {}               # req_id -> Request (해시 대조용)
            self._cellh: dict = {}             # skey -> {cell_idx: 토큰해시}
            self._ckey: dict = {}              # 토큰해시 -> (src_skey, src_pos) 전역
            # 스트라이드-1 gram 사전: skey -> {pos: hash}. 16-격자 인덱스는 두
            # 세션의 오프셋 차가 16 의 배수일 때만 매칭돼 기회의 15/16 을 잃는다
            # (§6r 44% vs 실측 1.5% 의 정체 — 2026-08-18 격자 사고).
            self._gram1: dict = {}
            # 스트림 게이트 그림자 인덱스 (STREAM_GATE): 해시 -> [(skey,pos)], skey -> {pos: hash}, 세션 순서/토큰 수
            self._sh_ckey: dict = {}; self._sh_gram1: dict = {}; self._sh_order: list = []; self._sh_tok = 0
            self._gate_hist: list = []; self._gate_on = False; self._gate_k = 0; self._gate_r_of: dict = {}
            # 10-17 청크 저장소: cid -> {skey, src, n, toks, rec, ready}, 요청별 put/get 해석 캐시, LRU
            self._chk: dict = {}
            self._chkq: dict = {}              # req_id -> (puts, gets, gets_starts)
            self._chkok: dict = {}             # (req_id, j) -> 토큰 대조 결과
            self._chk_touch: dict = {}         # cid -> 마지막 사용 스텝
            self._chk_tok = 0
            self._chk_stat = {"put": 0, "dup_put": 0, "miss": 0, "mismatch": 0, "evict": 0}
            self._chkdev: dict = {}            # req_id -> [[cid, dst, n, 진행 포인터], ...]
        else:
            self._kv: list = []                # 레이어 순서의 paged KV 텐서
            self._wstat = {"claims": 0, "tokens": 0}
            # TIER=mirror: skey -> {'k': (L,cap,kv) cpu, 'v': 동일, 'cap': int}
            self._mir: dict = {}
            # 주입 H2D 스테이징 (pinned, 8192tok × 더블버퍼 핑퐁 + 이벤트)
            self._stg = None
            # 기록 D2H 스테이징 (pinned 링 + 이벤트) 와 지연-반영 큐.
            # 동기 D2H 는 콜드-단발에서 요청당 +1.5s 를 물렸다(cs_mir vs cs_off).
            self._rstg = None
            self._rpend = []   # (ev, stgK, stgV, skey, start, n)
            # flush(핀→pageable memcpy, 요청당 수백 MB)를 백그라운드 스레드로 —
            # 동기 flush 는 스텝 진입부를 막아 요청당 ~0.1s 를 물렸다(rag4 귀속).
            import threading
            self._flk = threading.Lock()
            self._flt = None
            self._tm = {}          # ASTKV_TIMING 계측 누적
        self._sl_look = {}; self._sl_cut = {}   # 11-12 SPANLOG 누적 (요청별 조회 시간·횟수)
        if CHUNK and (TIER != "mirror" or MIRROR_CKEY != "rot"):
            raise RuntimeError("[ASTKV CHUNK] ASTKV_CHUNK=1 은 TIER=mirror·MIRROR_CKEY=rot 에서만 (주입·회전 경로를 같이 쓴다)")
        print(f"[ASTKV CLAIM] connector 생성 role={role.name} "
              f"{'CHUNK(tok=' + str(CHUNK_TOK) + ') ' if CHUNK else ''}"
              f"{'CUT_ONLY ' if CUT_ONLY else ''}"
              f"{'MIR_RECORD_ONLY ' if MIR_RECORD_ONLY else ''}"
              f"{'NO_CUT ' if NO_CUT else ''}"
              f"CLAIM_MIN={CLAIM_MIN} MIN_CHUNK={MIN_CHUNK} "
              f"block_size={self._block_size}", flush=True)

    # ================= 스케줄러 측 =================

    def _get_fp(self, request):
        rid = request.request_id
        got = self._fp.get(rid)
        if got is None:
            sp = request.sampling_params
            xargs = (sp.extra_args or {}) if sp is not None else {}
            fmap = sorted(decode_fingerprint_map(xargs) or [])
            sess = decode_session_id(xargs) or "__nosession__"
            by_start: dict = {}
            for (s, e, fp) in fmap:
                by_start.setdefault(s, []).append((e, fp))
            starts = sorted(by_start)
            got = (fmap, starts, by_start, table_key(sess))
            self._fp[rid] = got
        return got

    def _claimable(self, request, pos: int, stage: bool) -> int:
        """pos 에서 정확히 시작하는 미러-hit 스팬들의 연속 병합 길이.

        스팬 단위로만 전진한다(엔트리는 통짜라 부분 주입 불가). 마지막 프롬프트
        토큰은 절대 claim 하지 않는다 — 첫 디코드의 logits 를 낼 forward 가
        필요하다(prefix cache 가 전체-hit 을 안 만드는 것과 같은 이유).
        """
        fmap, starts, by_start, skey = self._get_fp(request)
        if not fmap:
            return 0
        limit = request.num_prompt_tokens - 1     # claim 가능 끝(미포함 상한)
        if pos >= limit:
            return 0
        spans = []
        p = pos
        while p < limit:
            best_e = -1
            best_fp = None
            for (e, fp) in by_start.get(p, ()):
                # 중첩(부모/자식) 대비: 미러에 있는 것 중 가장 긴 스팬 채택
                if e <= limit and e > best_e and (skey, fp, p, e - p) in self._mirror:
                    best_e, best_fp = e, fp
            if best_e < 0:
                break
            spans.append((best_fp, p, best_e - p))
            p = best_e
        total = p - pos
        if total < CLAIM_MIN:
            return 0
        if stage:
            self._staged[request.request_id] = (pos, total, spans)
        return total

    # ---- TIER=mirror 스케줄러 측 ------------------------------------------------
    def _recomp_of(self, request):
        """요청의 재계산 구간 [(a,b), ...] (정렬). 요청당 1회 디코드 후 캐시."""
        if not RECOMP:
            return ()
        rid = request.request_id
        got = self._recomp.get(rid)
        if got is None:
            sp = request.sampling_params
            xargs = (sp.extra_args or {}) if sp is not None else {}
            got = tuple(decode_recomp(xargs))
            self._recomp[rid] = got
            self._recomp_st[rid] = [a for a, _ in got]
        return got

    def _recomp_clip(self, request, pos, n):
        """[pos, pos+n) 을 재계산 구간에 맞춰 자른다.

        pos 자체가 구간 안이면 0 (= 모델이 계산). 뒤에 구간이 걸리면 그 시작
        까지만. 자르기만 하고 구간을 건너뛰는 것은 기존 컷 루프가 한다 —
        _mir_claimable 이 0 을 돌려주면 astkv_next_claim_start 의 스캔이
        자연히 그 구간을 지나간다.
        """
        if not RECOMP or n <= 0:
            return n
        iv = self._recomp_of(request)
        if not iv:
            return n
        import bisect
        starts = self._recomp_st[request.request_id]
        j = bisect.bisect_right(starts, pos) - 1
        if j >= 0 and pos < iv[j][1]:
            return 0
        k = bisect.bisect_right(starts, pos)
        if k < len(iv) and iv[k][0] < pos + n:
            return iv[k][0] - pos
        return n

    def _stream_gate_visit(self, request):
        """STREAM_GATE: 요청 도착 시 1회 — 그림자 인덱스 대조로 r 을 재고 게이트 상태를 갱신. 도착 시점의 상태가 이 요청의 켬/끔."""
        rid = request.request_id
        if rid in self._gate_r_of:
            return
        toks = request.all_token_ids; L = request.num_prompt_tokens; bs = self._block_size
        matched, p = 0, 0
        while p + bs <= L:
            n, _, _ = self._mir_ckey_run(toks, p, L - 1, self._sh_ckey, self._sh_gram1)
            if n >= CKEY_MIN:
                matched += n; p += n
            else:
                p += bs
        r = matched / max(1, L)
        self._gate_hist.append(r)
        if len(self._gate_hist) > STREAM_GATE_N:
            del self._gate_hist[0]
        mean = sum(self._gate_hist) / len(self._gate_hist)
        prev = self._gate_on
        self._gate_on = mean >= STREAM_GATE_R
        self._gate_k += 1
        self._gate_r_of[rid] = (r, self._gate_on)
        if self._gate_on != prev:
            print(f"[ASTKV GATE] 전환 {'on' if self._gate_on else 'off'} req#{self._gate_k} r={r:.2f} mean{STREAM_GATE_N}={mean:.2f}", flush=True)
        print(f"[ASTKV GATE r] k={self._gate_k} r={r:.3f} mean={mean:.3f} on={int(self._gate_on)} L={L}", flush=True)

    def _reuse_on(self, request):
        """09-09 처방 검증: 클라이언트가 extra_args['astkv_reuse']=0 을 보내면 이 요청은 claim 하지 않는다
        (기록은 그대로 — 뒤 요청의 소스로는 쓰인다). 키가 없으면 켜짐(기존 동작).
        09-13 STREAM_GATE: 도착 시 게이트 상태(또는 L ≥ LMIN)와 AND."""
        rid = request.request_id
        if not hasattr(self, '_reuse_of'):
            self._reuse_of = {}
        v = self._reuse_of.get(rid)
        if v is None:
            sp = request.sampling_params
            xargs = (sp.extra_args or {}) if sp is not None else {}
            try:
                v = int(xargs.get('astkv_reuse', 1)) != 0
            except (TypeError, ValueError):
                v = True
            if STREAM_GATE:
                if rid not in self._gate_r_of:
                    self._stream_gate_visit(request)
                on = self._gate_r_of[rid][1] or (STREAM_GATE_LMIN > 0 and request.num_prompt_tokens >= STREAM_GATE_LMIN)
                v = v and on
            self._reuse_of[rid] = v
        return v

    def _sess_key(self, request):
        rid = request.request_id
        sk = self._sess_of.get(rid)
        if sk is None:
            sp = request.sampling_params
            xargs = (sp.extra_args or {}) if sp is not None else {}
            sk = table_key(decode_session_id(xargs) or "__nosession__")
            self._sess_of[rid] = sk
        return sk

    def _cov_run(self, skey, pos):
        """pos 부터의 연속 커버 길이 (없으면 0)."""
        for (a, b) in self._cov.get(skey, ()):
            if a <= pos < b:
                return b - pos
        return 0

    def _cov_add(self, skey, a, b):
        """[a,b) 를 커버리지에 병합하고 순증가 토큰 수를 반환."""
        iv = self._cov.setdefault(skey, [])
        added = b - a
        out = []
        for (x, y) in iv:
            if y < a or b < x:
                out.append((x, y))
            else:
                added -= max(0, min(b, y) - max(a, x))
                a, b = min(a, x), max(b, y)
        out.append((a, b))
        out.sort()
        self._cov[skey] = out
        return max(0, added)

    # ---- TIER=mirror claim 탐색 (위치-키 우선, 실패 시 content-key) ------------
    def _mir_poskey_run(self, skey, toks, pos, limit):
        """pos 부터 위치-키(자기 세션 같은 좌표) 해시-일치 연속 길이."""
        bs = self._block_size
        cells = self._cellh.get(skey)
        if not cells:
            return 0
        p = pos
        while p + bs <= limit + 1 and p + bs <= len(toks):
            if cells.get(p // bs) != hash(tuple(toks[p:p + bs])):
                break
            p += bs
        return p - pos

    def _mir_ckey_run(self, toks, pos, limit, ckey=None, gram1=None):
        """pos 부터 content-key(전역 역인덱스, 위치-이동) 연속 매칭.
        소스 오프셋 임의(스트라이드-1 인덱스), 소스는 연속이어야 한다(워커가 한
        구간 memcpy). 반환 (n, src_skey, src_pos). ckey/gram1 을 주면 그 인덱스(그림자)로 대조."""
        bs = self._block_size
        if ckey is None:
            ckey, gram1 = self._ckey, self._gram1
        if pos + bs > len(toks):
            return 0, None, 0
        h0 = hash(tuple(toks[pos:pos + bs]))
        cands = ckey.get(h0)
        if not cands:
            return 0, None, 0
        best = (0, None, 0)
        for (sk, sp) in cands:
            g1 = gram1.get(sk, {})
            p, q = pos + bs, sp + bs
            while p + bs <= limit + 1 and p + bs <= len(toks):
                if g1.get(q) != hash(tuple(toks[p:p + bs])):
                    break
                p += bs
                q += bs
            if p - pos > best[0]:
                best = (p - pos, sk, sp)
        return best

    # ---- 10-17 청크 저장소 (CHUNK) 스케줄러 측 --------------------------------
    @staticmethod
    def _chk_parse(v, cast_last=int):
        out = []
        for item in str(v or "").split(";"):
            if not item:
                continue
            cid, x, y = item.split(":")
            out.append((cid, int(x), int(y)))
        return out

    def _chk_req(self, request):
        """요청의 put/get 을 한 번 해석해 캐시. put 은 처음 볼 때 청크 원장에 등록한다."""
        rid = request.request_id
        got = self._chkq.get(rid)
        if got is not None:
            return got
        sp = request.sampling_params
        xargs = (sp.extra_args or {}) if sp is not None else {}
        puts = self._chk_parse(xargs.get("astkv_chunk_put"))
        gets = sorted((dst, n, cid) for (cid, dst, n) in self._chk_parse(xargs.get("astkv_chunk_get")))
        toks = request.all_token_ids
        live = []
        for (cid, a, b) in puts:
            if cid in self._chk:          # 이미 있거나 다른 요청이 기록 중 — 다시 기록하지 않는다
                self._chk_stat["dup_put"] += 1
                continue
            self._chk[cid] = {"skey": f"chunk:{cid}", "src": a, "n": b - a,
                              "toks": tuple(toks[a:b]), "rec": a, "ready": False}
            self._chk_stat["put"] += 1
            live.append((cid, a, b))
        got = self._chkq[rid] = (live, gets, [g[0] for g in gets])
        return got

    def _chk_dev_of(self, request):
        """편차 수집 구간 [[cid, dst, n, ptr]] (요청당 1회 해석)."""
        rid = request.request_id
        got = self._chkdev.get(rid)
        if got is None:
            sp = request.sampling_params
            xargs = (sp.extra_args or {}) if sp is not None else {}
            got = self._chkdev[rid] = [[cid, dst, n, dst] for (cid, dst, n)
                                       in self._chk_parse(xargs.get("astkv_chunk_dev"))]
        return got

    def _chk_claimable(self, request, pos, stage):
        """pos 가 들어 있는 get 구간의 남은 부분을 주입. 시작점이 구간 중간이어도 된다
        (재계산 구간이 앞을 잘랐을 때). 반환 토큰 수."""
        import bisect
        _, gets, starts = self._chk_req(request)
        if not gets:
            return 0
        limit = request.num_prompt_tokens - 1
        if pos >= limit:
            return 0
        j = bisect.bisect_right(starts, pos) - 1
        if j < 0:
            return 0
        dst, n, cid = gets[j]
        if pos >= dst + n:
            return 0
        ent = self._chk.get(cid)
        if ent is None or not ent["ready"]:
            if stage:
                self._chk_stat["miss"] += 1
            return 0
        key = (request.request_id, j)
        ok = self._chkok.get(key)
        if ok is None:                     # 내용 대조 1회 — 다르면 이 구간은 주입하지 않고 계산
            ok = (n == ent["n"] and tuple(request.all_token_ids[dst:dst + n]) == ent["toks"])
            self._chkok[key] = ok
            if not ok:
                self._chk_stat["mismatch"] += 1
        if not ok:
            return 0
        off = pos - dst
        m = min(dst + n, limit) - pos
        m = self._recomp_clip(request, pos, m)
        if m < CHUNK_MIN:
            return 0
        spans = [("__ckey__", ent["skey"], ent["src"] + off, m)]
        used = [cid]
        # 10-17 수정: 바로 붙은 다음 청크를 같은 claim 에 이어 담는다. vLLM 스케줄러는 한 라운드에 claim 을
        #   한 번만 잡고 다음 claim 시작점에서 청크를 끊는데, 다음 시작점 탐색은 "지금 위치 자체"를 후보로
        #   못 쓴다(거리 0 = 안 끊음). 그래서 청크 A 주입이 청크 B 시작에서 끝나면 B 를 통째로 계산했다
        #   (LegoLink-0 주입이 LegoLink-16 의 38~52%, 이 워크로드의 이웃 청크는 100% 바로 붙어 있음).
        #   재계산 구간이 다음 청크 시작에 있으면(LegoLink-k) 거기서 멈추므로 LegoLink-k 결과는 영향 없음.
        tot = m
        p = pos + m
        k = j
        while (p == dst + n) and k + 1 < len(gets):
            k += 1
            dst, n, cid = gets[k]
            if dst != p:
                break
            ent2 = self._chk.get(cid)
            if ent2 is None or not ent2["ready"]:
                break
            key2 = (request.request_id, k)
            ok2 = self._chkok.get(key2)
            if ok2 is None:
                ok2 = (n == ent2["n"] and tuple(request.all_token_ids[dst:dst + n]) == ent2["toks"])
                self._chkok[key2] = ok2
                if not ok2:
                    self._chk_stat["mismatch"] += 1
            if not ok2:
                break
            m2 = self._recomp_clip(request, dst, min(dst + n, limit) - dst)
            if m2 < CHUNK_MIN:
                break
            spans.append(("__ckey__", ent2["skey"], ent2["src"], m2))
            used.append(cid)
            tot += m2
            p = dst + m2
        if stage:
            self._staged[request.request_id] = (pos, tot, spans)
            for c_ in used:
                self._chk_touch[c_] = self._step
        return tot

    def _chk_next_start(self, request, pos, num_new):
        """(pos, pos+num_new) 안의 첫 주입 시작점까지의 거리. 후보는 get 구간 시작과 재계산 구간 끝."""
        _, gets, _ = self._chk_req(request)
        if not gets:
            return None
        hi = pos + num_new
        cand = {g[0] for g in gets}
        for (a, b) in self._recomp_of(request):
            cand.add(b)
        for q in sorted(c for c in cand if pos < c < hi):
            if self._chk_claimable(request, q, stage=False) > 0:
                return q - pos
        return None

    def _chk_records(self, chunks, meta):
        """compile 요청의 put 구간을 기록 지시로. 접두사 캐시로 이번 요청에서 계산되지 않은
        앞부분도 블록에 KV 가 있으므로 같이 기록한다(rec 포인터가 앞에서부터 채운다)."""
        for (rid, off, m) in chunks:
            if m <= 0:
                continue
            q = self._chkq.get(rid)
            req = self._req.get(rid)
            bids = self._blocks.get(rid)
            if not q or req is None or not bids:
                continue
            end = min(off + m, req.num_prompt_tokens)
            for (cid, a, b) in q[0]:
                ent = self._chk.get(cid)
                if ent is None or ent["ready"]:
                    continue
                r0, r1 = ent["rec"], min(b, end)
                if r1 <= r0:
                    continue
                meta.records.append((ent["skey"], r0, r1 - r0, bids, b + 16))
                ent["rec"] = r1
                if r1 == b:
                    ent["ready"] = True        # 이번 스텝 wait_for_save 기록 → 다음 주입 전 flush
                    self._chk_tok += ent["n"]
                    self._chk_touch[cid] = self._step
        for (rid, off, m) in chunks:            # 편차 수집 (주입 없음 요청)
            if m <= 0:
                continue
            req = self._req.get(rid)
            bids = self._blocks.get(rid)
            if req is None or not bids:
                continue
            devs = self._chk_dev_of(req)
            if not devs:
                continue
            end = min(off + m, req.num_prompt_tokens)
            sess = decode_session_id((req.sampling_params.extra_args or {})) or rid
            for d in devs:
                cid, dst, n, ptr = d
                ent = self._chk.get(cid)
                if ent is None or not ent["ready"]:
                    continue                  # 청크가 없으면 비교할 대상이 없다 — 클라이언트가 compile 을 먼저 한다
                r1 = min(dst + n, end)        # 접두사 캐시로 앞부분이 이번에 계산 안 됐어도 블록 KV 는 같은 문맥 값
                if r1 <= ptr:
                    continue
                meta.devs.append((f"{sess}__{cid}__{dst}__{ptr}_{r1 - ptr}", ent["skey"],
                                  ent["src"] + (ptr - dst), ptr, r1 - ptr, bids))
                d[3] = r1
                self._chk_touch[cid] = self._step
        while self._chk_tok > CHUNK_TOK:
            ready = [c for c, e in self._chk.items() if e["ready"]]
            if len(ready) <= 1:
                break
            old = min(ready, key=lambda c: self._chk_touch.get(c, -1))
            e = self._chk.pop(old)
            self._chk_touch.pop(old, None)
            self._chk_tok -= e["n"]
            meta.evicts.append(e["skey"])
            self._chk_stat["evict"] += 1
        st = self._chk_stat
        if st["put"] and (st["put"] + st["miss"]) % 200 == 1:
            print(f"[ASTKV CHUNK] 청크 {len(self._chk):,}개 {self._chk_tok:,}tok  put {st['put']:,} "
                  f"중복put {st['dup_put']:,} miss {st['miss']:,} 내용불일치 {st['mismatch']:,} "
                  f"축출 {st['evict']:,}", flush=True)

    def _mir_claimable(self, request, pos, stage):
        """mirror 의 claim 판정: 위치-키 run 우선, 없으면 (CKEY 모드) content-key.
        반환 토큰 수. stage=True 면 _staged 에 (pos, n, spans) 기록 —
        spans 항목: (kind, src_skey, src_pos, n), kind ∈ {__mirror__, __ckey__}."""
        bs = self._block_size
        skey = self._sess_key(request)
        if not self._reuse_on(request):      # 09-09 길이 게이트: 이 요청은 주입 off
            return 0
        if CHUNK:                            # 10-17 청크 저장소: 미러 탐색을 하지 않는다
            return self._chk_claimable(request, pos, stage)
        toks = request.all_token_ids
        limit = request.num_prompt_tokens - 1
        if pos >= limit:
            return 0
        if pos % bs == 0:            # 위치-키는 셀 격자 대조라 정렬 필수
            n = self._mir_poskey_run(skey, toks, pos, limit)
            n = min(n, limit - pos)
            n = self._recomp_clip(request, pos, n)
            if n > 0:
                if stage:
                    self._staged[request.request_id] = (
                        pos, n, [("__mirror__", skey, pos, n)])
                if CLAIM_DEBUG:
                    print(f'[CDBG] {request.request_id} pos={pos} poskey n={n} '
                          f'stage={stage}', flush=True)
                return n
        if MIRROR_CKEY != "off":     # ckey 는 dst/src 모두 비정렬 허용
            climit = min(limit, request.num_prompt_tokens - 1 - CKEY_TAIL)
            if pos >= climit:
                if CLAIM_DEBUG and stage:
                    print(f'[CDBG] {request.request_id} pos={pos} TAIL초과', flush=True)
                return 0
            if CKEY_GAP:
                lastc = getattr(self, "_lastc", None)
                if lastc is None:
                    lastc = self._lastc = {}
                le = lastc.get(request.request_id, -10**9)
                if pos < le + CKEY_GAP:
                    return 0          # 앵커 구간 — 강제 재계산
            n, sk, sp = self._mir_ckey_run(toks, pos, climit)
            n = min(n, climit - pos) - CKEY_TRIM   # 끝 트림 (경계 재계산)
            if CKEY_SPAN:
                n = min(n, CKEY_SPAN)
            n = self._recomp_clip(request, pos, n)
            if n >= CKEY_MIN:
                if stage:
                    self._staged[request.request_id] = (
                        pos, n, [("__ckey__", sk, sp, n)])
                    if CKEY_GAP:
                        self._lastc[request.request_id] = pos + n
                if CLAIM_DEBUG:
                    print(f'[CDBG] {request.request_id} pos={pos} ckey n={n} '
                          f'src=({sk},{sp}) stage={stage}', flush=True)
                return n
        if CLAIM_DEBUG and stage:
            print(f'[CDBG] {request.request_id} pos={pos} MISS (limit={limit})',
                  flush=True)
        return 0

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        # WAITING(신규/재개) 경로 — 표준 훅. 동기 로드이므로 두 번째 원소 False.
        if TIER == "mirror":
            # 셀 토큰-해시 대조가 오염을 막는다(불일치 = miss). 위치-키 run 우선,
            # CKEY 모드에선 content-key(위치-이동, 전역 역인덱스) 폴백.
            skey = self._sess_key(request)
            self._req[request.request_id] = request
            if STREAM_GATE:
                self._stream_gate_visit(request)
            self._touch[skey] = self._step
            if SPANLOG:
                import time as _t
                _slog("arrive", rid=request.request_id, skey=str(skey), n_prompt=request.num_prompt_tokens, pfx=num_computed_tokens)
                _q0 = _t.perf_counter()
            n = self._mir_claimable(request, num_computed_tokens,
                                    stage=not MIR_RECORD_ONLY)
            if SPANLOG:
                a = self._sl_look.setdefault(request.request_id, [0.0, 0]); a[0] += _t.perf_counter() - _q0; a[1] += 1
            if MIR_RECORD_ONLY:      # 매칭까지 하고 주입만 버린다
                return (0, False)
            return (n, False) if n > 0 else (0, False)
        if CUT_ONLY:
            self._get_fp(request)      # 미러 갱신용 fp map 은 계속 파싱
            return (0, False)
        n = self._claimable(request, num_computed_tokens, stage=True)
        return (n, False) if n > 0 else (0, False)

    def astkv_running_claim(self, request) -> int:
        # RUNNING 루프(프리필 계속) 경로 — 스케줄러 패치가 부른다.
        if TIER == "mirror":
            if SPANLOG:
                import time as _t
                _q0 = _t.perf_counter()
            n = self._mir_claimable(request, request.num_computed_tokens,
                                    stage=not MIR_RECORD_ONLY)
            if SPANLOG:
                a = self._sl_look.setdefault(request.request_id, [0.0, 0]); a[0] += _t.perf_counter() - _q0; a[1] += 1
            return 0 if MIR_RECORD_ONLY else n
        if CUT_ONLY:
            return 0
        return self._claimable(request, request.num_computed_tokens, stage=True)

    def astkv_next_claim_start(self, request, pos: int, num_new: int):
        if not SPANLOG:
            return self._astkv_next_claim_start(request, pos, num_new)
        import time as _t
        _q0 = _t.perf_counter()
        r = self._astkv_next_claim_start(request, pos, num_new)
        a = self._sl_cut.setdefault(request.request_id, [0.0, 0]); a[0] += _t.perf_counter() - _q0; a[1] += 1
        return r

    def _astkv_next_claim_start(self, request, pos: int, num_new: int):
        """(pos, pos+num_new) 안에서 시작하는 첫 claimable 스팬까지의 거리.

        여기서 청크를 끊으면 다음 스케줄링 라운드의 astkv_running_claim 이 그
        위치에서 잡는다. 없으면 None(끊지 않음).
        """
        # 09-28: 기록만 팔(MIR_RECORD_ONLY)은 잡지 않으므로 끊으면 안 된다.
        # 끊으면 다음 라운드가 같은 자리에서 다시 끊어 라운드가 폭발한다
        # (실측: 요청당 1.18s → 8.0s). 그래서 이 팔은 기록·매칭 비용만 잰다.
        if NO_CUT or MIR_RECORD_ONLY:
            return None
        if CHUNK:
            return self._chk_next_start(request, pos, num_new)
        if TIER == "mirror":
            bs = self._block_size
            start = ((pos // bs) + 1) * bs        # pos 자신 제외, 셀-정렬
            hi = pos + num_new
            q = start
            while q < hi:
                if self._mir_claimable(request, q, stage=False) > 0:
                    qq = q + CKEY_TRIM        # run 시작 W 는 재계산 (경계 완화)
                    if CLAIM_DEBUG:
                        print(f'[CDBG] {request.request_id} CUT pos={pos} '
                              f'q={qq} num_new={num_new}', flush=True)
                    return min(qq, hi) - pos
                q += bs
            if CLAIM_DEBUG:
                print(f'[CDBG] {request.request_id} NOCUT pos={pos} '
                      f'num_new={num_new}', flush=True)
            return None
        fmap, starts, by_start, skey = self._get_fp(request)
        if not fmap:
            return None
        import bisect
        i = bisect.bisect_right(starts, pos)
        hi = pos + num_new
        while i < len(starts) and starts[i] < hi:
            s = starts[i]
            if self._claimable(request, s, stage=False) > 0:
                return s - pos
            i += 1
        return None

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens <= 0:
            self._staged.pop(request.request_id, None)
            return
        st = self._staged.pop(request.request_id, None)
        if st is None or st[1] != num_external_tokens:
            raise RuntimeError(
                f"[ASTKV CLAIM] staged/alloc 불일치 req={request.request_id} "
                f"staged={st} external={num_external_tokens}")
        pos, total, spans = st
        block_ids = blocks.get_block_ids()[0]
        if TIER == "mirror":
            skey = self._sess_key(request)
        else:
            _, _, _, skey = self._get_fp(request)
        self._pending.append((request.request_id, skey, pos, total,
                              spans, list(block_ids)))
        if SPANLOG:
            _slog("claim", rid=request.request_id, pos=pos, n=total,
                  src=[(str(sp[1]), sp[2], sp[3]) for sp in spans])
        s = self._stat
        s["claims"] += 1
        s["tokens"] += total
        s["spans"] += len(spans)
        if s["claims"] % STATS_EVERY == 1:
            print(f'[ASTKV CLAIM] {s["claims"]:,}건  토큰 {s["tokens"]:,}  '
                  f'스팬 {s["spans"]:,}  미러 {len(self._mirror):,}entry',
                  flush=True)

    def _mirror_chunk(self, rid: str, off: int, m: int) -> None:
        """워커 record 재현: 이번 스텝 계산 청크 [off, off+m) 에 완전히 들어간
        스팬을 미러에 기록. 조건은 kv_reuse_hook.record_spans 와 동일해야 한다
        (m ≥ MIN_CHUNK, 스팬 완전 포함; hit 스팬은 워커가 기록 안 하지만 그 경우
        미러에 이미 있으므로 set-add 는 멱등이라 구분이 필요 없다)."""
        if m < MIN_CHUNK:
            return
        ent = self._fp.get(rid)
        if not ent:
            return
        fmap, _, _, skey = ent
        end = off + m
        for (s, e, fp) in fmap:
            if s >= off and e <= end:
                self._mirror.add((skey, fp, s, e - s))

    def _sel_spans(self, rid):
        """SEL=ast: fp-스팬을 갭 ≤ MIRROR_SEL_GAP 로 병합한 셀-정렬 구간 목록."""
        got = getattr(self, "_selcache", None)
        if got is None:
            got = self._selcache = {}
        sp = got.get(rid)
        if sp is None:
            req = self._req.get(rid)
            fmap = self._get_fp(req)[0] if req is not None else []
            bs = self._block_size
            merged = []
            for (a, b, _fp) in fmap:
                a = (a // bs) * bs
                b = ((b + bs - 1) // bs) * bs
                if merged and a - merged[-1][1] <= MIRROR_SEL_GAP:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            sp = got[rid] = [(a, b) for a, b in merged]
        return sp

    def _mirror_records(self, scheduler_output, meta):
        """TIER=mirror: 이번 스텝 계산 청크에서 커버리지에 없는 구간을 기록
        지시로 만들고, 토큰-단위 LRU 초과분을 세션 통째 evict 지시로 만든다.
        커버리지·LRU 결정을 스케줄러가 하고 meta 로 워커에 내리므로 두 프로세스가
        결정론적으로 일치한다(원장-실물 정합, D 의 _mirror 와 같은 원리)."""
        self._step += 1
        nst = scheduler_output.num_scheduled_tokens
        # 블록 원장: 신규는 전체 리스트, cached 는 증분(new_block_ids) append,
        # resumed 는 대체. records 의 슬롯 계산이 여기 원장을 쓴다.
        for nr in scheduler_output.scheduled_new_reqs:
            self._blocks[nr.req_id] = list(nr.block_ids[0])
        cr = scheduler_output.scheduled_cached_reqs
        for i, rid in enumerate(cr.req_ids):
            nb = cr.new_block_ids[i]
            if nb is None:
                continue
            if rid in cr.resumed_req_ids:
                self._blocks[rid] = list(nb[0])
            else:
                self._blocks.setdefault(rid, []).extend(nb[0])
        chunks = [(nr.req_id, nr.num_computed_tokens, nst.get(nr.req_id, 0))
                  for nr in scheduler_output.scheduled_new_reqs]
        chunks += [(rid, cr.num_computed_tokens[i], nst.get(rid, 0))
                   for i, rid in enumerate(cr.req_ids)]
        bs = self._block_size
        if CHUNK:                       # 10-17: 미러 기록·LRU 대신 청크 put 기록만
            for nr in scheduler_output.scheduled_new_reqs:
                rq = self._req.get(nr.req_id)
                if rq is not None:
                    self._chk_req(rq)     # put 등록이 기록보다 먼저
            self._chk_records(chunks, meta)
            return
        for (rid, off, m) in chunks:
            if m <= 0:
                continue
            skey = self._sess_of.get(rid)
            req = self._req.get(rid)
            if skey is None or req is None:
                continue          # 세션 미상(consult 전) — 다음 방문에 잡는다
            if STREAM_GATE and MIRROR_CKEY != "off":
                # 그림자 인덱스: 계산 청크의 셀 정렬 구간을 스트라이드-1 로 해시 (KV 기록과 무관, 항상)
                _bs = self._block_size; _toks = req.all_token_ids
                _end = min(off + m, req.num_prompt_tokens); _a0 = ((off + _bs - 1) // _bs) * _bs; _a1 = (_end // _bs) * _bs
                if _a1 > _a0:
                    _g = self._sh_gram1.get(skey)
                    if _g is None:
                        _g = self._sh_gram1[skey] = {}; self._sh_order.append(skey)
                    for _q in range(_a0, _a1 - _bs + 1):
                        _h = hash(tuple(_toks[_q:_q + _bs])); _g[_q] = _h
                        _l = self._sh_ckey.get(_h)
                        if _l is None:
                            self._sh_ckey[_h] = [(skey, _q)]
                        elif len(_l) < CKEY_CAND:
                            _l.append((skey, _q))
                    self._sh_tok += _a1 - _a0
                    while self._sh_tok > STREAM_GATE_TOK and len(self._sh_order) > 1:
                        _old = self._sh_order.pop(0); _gone = self._sh_gram1.pop(_old, None) or {}
                        for _q, _h in _gone.items():
                            _l = self._sh_ckey.get(_h)
                            if _l:
                                _l[:] = [c for c in _l if c[0] != _old]
                                if not _l: self._sh_ckey.pop(_h, None)
                        self._sh_tok -= len(_gone) + (_bs - 1 if _gone else 0)
            if (GATE_RECORD or STREAM_GATE) and not self._reuse_on(req):
                continue          # 게이트가 끈 요청: 주입도 기록도 없음 (off 와 동일 경로)
            self._touch[skey] = self._step
            # 디코드 생성분도 기록한다 — 다음 turn 의 같은 위치 토큰이 다르면
            # 셀 해시 대조가 miss 로 떨어뜨리므로(오염 불가) 캡이 필요 없다.
            # 생성이 트레이스 응답과 일치하는 turn 은 claim 이 응답 구간을 넘어
            # 이어진다. 셀(블록) 완전 정렬로 자르고 셀마다 토큰 해시를 남긴다.
            if MIRROR_DECODE:
                end = min(off + m, len(req.all_token_ids))
            else:
                end = min(off + m, req.num_prompt_tokens)
            a0 = ((off + bs - 1) // bs) * bs
            a1 = (end // bs) * bs
            if a1 <= a0:
                continue
            gaps, p = [], a0
            for (x, y) in self._cov.get(skey, ()):
                if y <= p or x >= a1:
                    continue
                if x > p:
                    gaps.append((p, x))
                p = max(p, y)
                if p >= a1:
                    break
            if p < a1:
                gaps.append((p, a1))
            if not gaps:
                continue
            bids = self._blocks.get(rid)
            if not bids:
                continue
            # 워커 버퍼를 한 번에 프롬프트 크기로 잡게 하는 힌트 — 선형 성장의
            # 반복 전체-복사(콜드 세션 20k tok = 수 GB memcpy)가 cs_mir 의
            # +12.3s 유력 범인이다.
            hint = req.num_prompt_tokens + 4096   # 디코드 기록 여유 포함
            if MIRROR_SEL == "ast":
                sel = self._sel_spans(rid)
                cut = []
                for (g0, g1) in gaps:
                    for (x, y) in sel:
                        lo, hi = max(g0, x), min(g1, y)
                        if hi - lo >= bs:
                            cut.append((lo, hi))
                gaps = cut
            toks = req.all_token_ids
            cells = self._cellh.setdefault(skey, {})
            g1map = self._gram1.setdefault(skey, {}) if MIRROR_CKEY != "off" else None
            if MIRROR_DEDUP and MIRROR_CKEY != "off":
                # gap 을 "전역-신규" 연속 구간으로 재분할 (셀 해시가 _ckey 에
                # 있으면 그 내용은 이미 소스가 있다 — 기록 스킵)
                nd = []
                for (g0, g1) in gaps:
                    run0 = None
                    for c in range(g0 // bs, g1 // bs):
                        h = hash(tuple(toks[c * bs:(c + 1) * bs]))
                        if h in self._ckey:
                            if run0 is not None:
                                nd.append((run0, c * bs))
                                run0 = None
                        elif run0 is None:
                            run0 = c * bs
                    if run0 is not None:
                        nd.append((run0, (g1 // bs) * bs))
                gaps = [g for g in nd if g[1] - g[0] >= bs]
            for (g0, g1) in gaps:
                for c in range(g0 // bs, g1 // bs):
                    cells[c] = hash(tuple(toks[c * bs:(c + 1) * bs]))
                if g1map is not None:
                    # 스트라이드-1: 구간 내부 모든 오프셋의 16-gram 을 인덱싱해야
                    # 상대 세션의 임의-오프셋 내용과 매칭된다.
                    for q in range(g0, g1 - bs + 1):
                        h = hash(tuple(toks[q:q + bs]))
                        g1map[q] = h
                        lst = self._ckey.get(h)
                        if lst is None:
                            self._ckey[h] = [(skey, q)]
                        elif len(lst) < CKEY_CAND:
                            lst.append((skey, q))
                meta.records.append((skey, g0, g1 - g0, bids, hint))
                self._tok_total += self._cov_add(skey, g0, g1)
        # LRU: 한도 초과 시 가장 오래된 세션부터 통째 evict
        while self._tok_total > MIRROR_TOK and len(self._cov) > 1:
            old_sk = min(self._touch, key=self._touch.get)
            freed = sum(b - a for (a, b) in self._cov.pop(old_sk, ()))
            self._touch.pop(old_sk, None)
            self._cellh.pop(old_sk, None)
            gone1 = self._gram1.pop(old_sk, None)
            if gone1 and MIRROR_CKEY != "off":
                for q, h in gone1.items():
                    lst = self._ckey.get(h)
                    if lst:
                        lst[:] = [c for c in lst if c[0] != old_sk]
                        if not lst:
                            self._ckey.pop(h, None)
            self._tok_total -= freed
            meta.evicts.append(old_sk)
            print(f"[ASTKV MIRROR] evict {old_sk} ({freed:,} tok) "
                  f"→ 총 {self._tok_total:,} tok", flush=True)

    def build_connector_meta(self, scheduler_output):
        meta = AstkvClaimMeta(claims=self._pending)
        if SPANLOG:
            _slog("step", sched=dict(scheduler_output.num_scheduled_tokens), nclaim=len(self._pending))
        self._pending = []
        self._staged.clear()      # alloc 실패/미스케줄로 남은 잠정분 폐기
        if TIER == "mirror":
            self._mirror_records(scheduler_output, meta)
            return meta
        # 미러 갱신 — 이번 스텝 forward 가 record 할 내용을 예약 기록한다.
        # (소비는 다음 스텝의 claim 조회 → forward 완료 후이므로 시점 정합)
        nst = scheduler_output.num_scheduled_tokens
        for nr in scheduler_output.scheduled_new_reqs:
            self._mirror_chunk(nr.req_id, nr.num_computed_tokens,
                               nst.get(nr.req_id, 0))
        cr = scheduler_output.scheduled_cached_reqs
        for i, rid in enumerate(cr.req_ids):
            self._mirror_chunk(rid, cr.num_computed_tokens[i],
                               nst.get(rid, 0))
        return meta

    def request_finished(self, request, block_ids):
        if SPANLOG:
            lk = self._sl_look.pop(request.request_id, [0.0, 0]); ct = self._sl_cut.pop(request.request_id, [0.0, 0])
            _slog("fin", rid=request.request_id, look_s=round(lk[0], 6), look_n=lk[1], cut_s=round(ct[0], 6), cut_n=ct[1])
        self._recomp.pop(request.request_id, None)
        self._recomp_st.pop(request.request_id, None)
        self._fp.pop(request.request_id, None)
        self._staged.pop(request.request_id, None)
        if CHUNK:
            self._chkdev.pop(request.request_id, None)
            q = self._chkq.pop(request.request_id, None)
            for k in [k for k in self._chkok if k[0] == request.request_id]:
                self._chkok.pop(k, None)
            for (cid, a, b) in (q[0] if q else ()):   # 끝까지 기록 못 한 put 은 버린다(다음 compile 이 다시 등록)
                e = self._chk.get(cid)
                if e is not None and not e["ready"]:
                    self._chk.pop(cid, None)
        if TIER == "mirror":
            self._blocks.pop(request.request_id, None)
            self._sess_of.pop(request.request_id, None)
            self._req.pop(request.request_id, None)
            getattr(self, "_selcache", {}).pop(request.request_id, None)
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        return self.request_finished(request, block_ids)

    # ================= 워커 측 =================

    def register_kv_caches(self, kv_caches):
        # dict 순서를 믿지 않는다 — 레이어 번호로 정렬해 엔트리 K(L,n,kv)의
        # 레이어 축과 맞춘다.
        import re

        def lidx(name):
            m = re.search(r"layers\.(\d+)\.", name)
            if m is None:
                raise RuntimeError(f"[ASTKV CLAIM] 레이어 번호 없는 캐시: {name}")
            return int(m.group(1))

        items = sorted(kv_caches.items(), key=lambda kv: lidx(kv[0]))
        self._kv = []
        for name, t in items:
            if t.shape[0] != 2 or t.shape[2] != self._block_size:
                raise RuntimeError(
                    f"[ASTKV CLAIM] 예상 밖 KV 레이아웃 {name}: {tuple(t.shape)} "
                    f"(기대 (2, nblk, {self._block_size}, kvh, hd))")
            nblk, bs, kvh, hd = t.shape[1], t.shape[2], t.shape[3], t.shape[4]
            # (nblk, bs, kvh, hd) → (nblk*bs, kvh*hd) 평탄 뷰 — 슬롯 행 단위 주입
            self._kv.append((t[0].view(nblk * bs, kvh * hd),
                             t[1].view(nblk * bs, kvh * hd)))
        print(f"[ASTKV CLAIM] KV 캐시 등록 {len(self._kv)}층 "
              f"dtype={items[0][1].dtype} dev={items[0][1].device}", flush=True)

    def start_load_kv(self, forward_context, **kwargs):
        meta = self._get_connector_metadata()
        if not isinstance(meta, AstkvClaimMeta) or not meta.claims:
            return
        if TIMING:                                    # 09-29: 주입 경로 계측
            import time as _t
            _l0 = _t.perf_counter()
        if TIER == "mirror":
            self._flush_records(wait=True)  # 진행 중 flush 합류 후 주입 (정합)
            if getattr(self, "_flush_err", 0):
                raise RuntimeError(
                    f"[ASTKV MIRROR] flush 실패 {self._flush_err}건 이후 주입 요청 — "
                    "미러에 기록 안 된 메모리를 주입하게 되므로 중단")
        if not self._kv:
            raise RuntimeError("[ASTKV CLAIM] KV 캐시 미등록 상태에서 claim 수신")
        kflat0 = self._kv[0][0]
        dev, dtype = kflat0.device, kflat0.dtype
        bs = self._block_size
        L = len(self._kv)
        if TIMING:
            _l1 = _t.perf_counter()
            self._load_timing_pending = (_l0, _l1, dev,
                                         sum(c[3] for c in meta.claims), len(meta.claims))
        for (rid, skey, start, total, spans, block_ids) in meta.claims:
            if TIER == "mirror":
                # 10-17: 청크 모드는 바로 붙은 청크를 한 claim 에 여러 구간으로 담는다(미러는 항상 1구간)
                o = 0
                for (kind, src_skey, src_pos, n) in spans:
                    assert kind in ("__mirror__", "__ckey__")
                    self._mirror_inject(rid, src_skey, src_pos, start + o, n,
                                        block_ids, dev, dtype, bs, L,
                                        ckey=(kind == "__ckey__"))
                    o += n
                assert o == total, f"[ASTKV CLAIM] 구간 합 {o} ≠ claim {total}"
                continue
            table = peek_table(skey)
            if table is None:
                raise RuntimeError(f"[ASTKV CLAIM] 세션 테이블 없음 skey={skey}")
            ks, vs = [], []
            for (fp, pos, n) in spans:
                entry = None
                for e in table.table.get(fp, ()):  # lookup() 은 통계를 오염시키므로 raw 탐색
                    if e.pos_origin == pos and e.n_tokens == n:
                        entry = e
                        break
                if entry is None:
                    raise RuntimeError(
                        f"[ASTKV CLAIM] 미러-워커 불일치: 엔트리 없음 "
                        f"req={rid} fp={fp[:12]} pos={pos} n={n}")
                if entry.k_scale is not None:
                    raise RuntimeError("[ASTKV CLAIM] 양자화 엔트리는 v0 미지원")
                ks.append(entry.K)
                vs.append(entry.V)
            # (L, total, kv_dim) 로 이어붙여 디바이스로. CPU pinned 엔트리는
            # non_blocking H2D — 같은 스트림의 뒤 index_copy 가 순서를 보장한다.
            K_all = torch.cat(ks, dim=1).to(dev, dtype=dtype, non_blocking=True)
            V_all = torch.cat(vs, dim=1).to(dev, dtype=dtype, non_blocking=True)
            if K_all.shape[1] != total:
                raise RuntimeError(
                    f"[ASTKV CLAIM] 스팬 합({K_all.shape[1]}) ≠ claim({total})")
            pos_t = torch.arange(start, start + total, dtype=torch.long)
            blk = torch.as_tensor(block_ids, dtype=torch.long)[
                torch.div(pos_t, bs, rounding_mode="floor")]
            slots = (blk * bs + pos_t % bs).to(dev, non_blocking=True)
            for li in range(L):
                kf, vf = self._kv[li]
                kf.index_copy_(0, slots, K_all[li])
                vf.index_copy_(0, slots, V_all[li])
            w = self._wstat
            w["claims"] += 1
            w["tokens"] += total
            if w["claims"] % STATS_EVERY == 1:
                print(f'[ASTKV CLAIM FILL] {w["claims"]:,}건  '
                      f'토큰 {w["tokens"]:,} 주입', flush=True)
        if TIMING:
            self._load_timing_done()

    def _load_timing_done(self):
        """09-29 주입 경로 계측 (ASTKV_TIMING=1 전용). GPU 복사·회전이 비동기라
        끝에서 동기화해 실제 걸린 시간을 잰다 — 측정용이며 평소 경로에는 없다."""
        import time as _t
        _l0, _l1, dev, toks, ncl = self._load_timing_pending
        torch.cuda.synchronize(dev)
        _l2 = _t.perf_counter()
        tm = self._tm
        tm["ld_wait"] = tm.get("ld_wait", 0.0) + (_l1 - _l0)
        tm["ld_inj"] = tm.get("ld_inj", 0.0) + (_l2 - _l1)
        tm["ld_calls"] = tm.get("ld_calls", 0) + 1
        tm["ld_claims"] = tm.get("ld_claims", 0) + ncl
        tm["ld_tok"] = tm.get("ld_tok", 0) + toks
        if tm["ld_calls"] % 100 == 0:
            print(f'[ASTKV LOADTIME] calls={tm["ld_calls"]} claims={tm["ld_claims"]} '
                  f'tok={tm["ld_tok"]} 기록합류대기 {tm["ld_wait"]:.3f}s '
                  f'주입 {tm["ld_inj"]:.3f}s', flush=True)

    # ---- TIER=mirror 워커 측 ---------------------------------------------------
    def _mir_buf(self, skey, need_end):
        """세션 미러 버퍼 (pageable CPU). cap 부족 시 1.5배+need 로 성장."""
        kflat0 = self._kv[0][0]
        kvd, dtype = kflat0.shape[1], kflat0.dtype
        L = len(self._kv)
        b = self._mir.get(skey)
        if b is None or b["cap"] < need_end:
            # pageable + 선형 성장(+8192tok). pinned 본체는 caching-allocator
            # 유보 누적으로 금지(2026-08-18 OOM) — pinned 는 주입 스테이징만.
            newcap = need_end + 8192
            # inference_mode 밖에서 할당한다. wait_for_save(forward 문맥)에서
            # 선할당되면 inference tensor 가 되고, 백그라운드 flush 스레드의
            # in-place copy_ 가 거부돼 스레드가 조용히 죽는다 — 미러가 빈 채로
            # 남아 초기화 안 된 메모리를 주입했다 (2026-08-24 발견: T33·P5 의
            # 서버 로그에 Traceback 158~382건. §6s P2 선할당 이후 전부 해당).
            with torch.inference_mode(False):
                nk = torch.empty(L, newcap, kvd, dtype=dtype)
                nv = torch.empty(L, newcap, kvd, dtype=dtype)
            if b is not None:
                nk[:, : b["cap"]] = b["k"]
                nv[:, : b["cap"]] = b["v"]
            b = {"k": nk, "v": nv, "cap": newcap}
            self._mir[skey] = b
        return b

    def _slots_of(self, block_ids, start, n, bs, dev):
        pos_t = torch.arange(start, start + n, dtype=torch.long)
        blk = torch.as_tensor(block_ids, dtype=torch.long)[
            torch.div(pos_t, bs, rounding_mode="floor")]
        return (blk * bs + pos_t % bs).to(dev, non_blocking=True)

    STG_TOK = 8192

    def _get_stg(self, L, kvd, dtype):
        if self._stg is None:
            mk = lambda: (torch.empty(L, self.STG_TOK, kvd, dtype=dtype,
                                      pin_memory=True),
                          torch.empty(L, self.STG_TOK, kvd, dtype=dtype,
                                      pin_memory=True),
                          torch.cuda.Event())
            self._stg = [mk(), mk()]      # 핑퐁 2개 (K,V,event)
        return self._stg

    def _rope_table(self):
        """모델이 실제로 쓰는 vLLM rotary 객체(get_rope)와 그 cos_sin_cache(fp32).

        hf_config.rope_parameters 를 그대로 get_rope 에 넘기면 rope_type 에 따라
        vLLM 이 고른 클래스(default / llama3 / yarn / …)가 각도를 만든다. 그래서
        스케일링 종류별 분기가 여기 없어도 모델과 같은 inv_freq 가 나온다.

        rope_theta 하나로 inv_freq 를 직접 계산하던 구판은 rope_scaling 이 있는
        모델에서 틀렸다 — Llama-3.1(llama3 스케일링) 은 저주파 35개 차원을 1/8
        속도로 돌리는데 구판은 균일 속도로 돌려 통제 실험 잔차가 0.156 (Qwen 0.073
        의 2.1배) 이었다 (2026-09-03). 2026-08-24 rope_theta 판독 버그와 같은 부류
        (예외 없이 그럴듯한 값이 나옴). rot_unit_check 는 가짜 config 라 못 잡았다.
        """
        got = getattr(self, "_rope_tbl", None)
        if got is not None:
            return got
        from vllm.model_executor.layers.rotary_embedding import get_rope
        hf = self._vllm_config.model_config.hf_config
        hd = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
        rp = getattr(hf, "rope_parameters", None)
        if not isinstance(rp, dict) or rp.get("rope_theta") is None:
            raise RuntimeError(
                "[ASTKV] hf_config.rope_parameters 에 rope_theta 가 없다 — 기본값으로 "
                f"조용히 넘어가면 회전이 전부 틀어진다 (rope_parameters={rp!r})")
        max_pos = int(getattr(hf, "max_position_embeddings"))
        # 10-06: 회전 짝 방식. neox(앞 절반·뒤 절반 짝)가 기본이고, ERNIE-4.5 는 모델 코드가
        # is_neox_style=False(이웃한 두 차원 짝, ernie45_moe.py)로 고정이다. 모델 코드와 같게 맞춘다.
        neox = getattr(hf, "model_type", "") not in ("ernie4_5_moe", "ernie4_5")
        # dtype=fp32 로 별도 인스턴스를 만든다 (모델 인스턴스는 bf16 캐시일 수 있음).
        # RotaryEmbedding 은 CustomOp 라 생성 시 current vllm config 가 있어야 한다.
        # 모델 생성 시점이 아닌 첫 claim 시점에 여기 오므로 컨텍스트를 직접 건다.
        from vllm.config import (set_current_vllm_config,
                                 get_current_vllm_config_or_none)
        if get_current_vllm_config_or_none() is None:
            with set_current_vllm_config(self._vllm_config):
                rope = get_rope(hd, max_position=max_pos, is_neox_style=neox,
                                rope_parameters=rp, dtype=torch.float32)
        else:
            rope = get_rope(hd, max_position=max_pos, is_neox_style=neox,
                            rope_parameters=rp, dtype=torch.float32)
        if rope.rotary_dim != hd:
            raise RuntimeError(
                f"[ASTKV] 부분 회전(rotary_dim={rope.rotary_dim} != head_dim={hd}) 은 "
                "_rot_delta_ 가 지원하지 않는다")
        if bool(rope.is_neox_style) != neox:
            raise RuntimeError(f"[ASTKV] 회전 짝 방식 불일치 (get_rope={rope.is_neox_style}, 기대={neox})")
        self._rope_neox = neox
        tbl = rope.cos_sin_cache.detach().to("cpu", torch.float32)   # (max_pos, hd)
        got = self._rope_tbl = (tbl, hd, max_pos, rp.get("rope_type", "default"),
                                type(rope).__name__)
        print(f"[ASTKV ROPE] rope_type={got[3]} cls={got[4]} theta={rp['rope_theta']} "
              f"hd={hd} max_pos={max_pos} neox={neox}", flush=True)
        return got

    def _delta_cs(self, delta, dev):
        """R(Δ) 의 cos/sin (hd/2,) — Δ 는 스팬 공통이라 벡터 하나면 된다.

        cos_sin_cache[|Δ|] 행이 곧 (cos(inv_freq·|Δ|), sin(inv_freq·|Δ|)) 이다.
        YaRN 은 행에 mscale 이 곱해져 있으므로 노름으로 나눠 순수 회전으로 만든다
        (src K 와 dst K 양쪽에 같은 mscale 이 이미 들어 있어 R(Δ) 는 순수 회전이
        맞다). Δ<0 은 sin 부호만 뒤집는다.
        """
        key = (delta, str(dev))
        cache = getattr(self, "_dcs", None)
        if cache is None:
            cache = self._dcs = {}
        got = cache.get(key)
        if got is None:
            tbl, hd, max_pos, _, _ = self._rope_table()
            d = abs(int(delta))
            if d >= max_pos:
                raise RuntimeError(
                    f"[ASTKV] |Δ|={d} 가 max_position_embeddings={max_pos} 를 넘는다")
            h = hd // 2
            row = tbl[d]
            cos, sin = row[:h], row[h:]
            nrm = torch.sqrt(cos * cos + sin * sin).clamp_min(1e-12)   # YaRN mscale 제거
            cos = cos / nrm
            sin = sin / nrm
            if delta < 0:
                sin = -sin
            got = (cos.to(dev), sin.to(dev), hd)
            if len(cache) > 256:
                cache.clear()
            cache[key] = got
        return got

    def _rot_delta_(self, K, delta, dev):
        """K (L, n, kvh*hd) 에 R(Δ) 를 제자리 적용 — vLLM 은 RoPE 적용 후 K 를
        캐시하므로, 위치 src 의 K 를 dst 로 옮길 때 R(dst−src) 만 곱하면 위상이
        정확해진다 (neox 분할). K dtype 그대로 연산 — fp32 전체-사본은 claim 당
        수백 MB 를 물렸고, rot 의 정밀도는 어차피 문맥-혼합 근사가 지배한다."""
        if delta == 0:
            return
        cos, sin, hd = self._delta_cs(delta, dev)
        cos = cos.to(K.dtype)
        sin = sin.to(K.dtype)
        Kv = K.view(K.shape[0], K.shape[1], -1, hd)
        if getattr(self, "_rope_neox", True):
            h = hd // 2
            x1 = Kv[..., :h]
            x2 = Kv[..., h:]
            n1 = x1 * cos - x2 * sin
            Kv[..., h:] = x1 * sin + x2 * cos
            Kv[..., :h] = n1
        else:
            # 10-06: 이웃 짝(2i, 2i+1) — ERNIE-4.5. cos/sin 의 i 번째 주파수가 i 번째 짝에 붙는다.
            x1 = Kv[..., 0::2].clone()
            x2 = Kv[..., 1::2]
            Kv[..., 0::2] = x1 * cos - x2 * sin
            Kv[..., 1::2] = x1 * sin + x2 * cos

    def _mirror_inject(self, rid, src_skey, src_start, dst_start, total,
                       block_ids, dev, dtype, bs, L, ckey=False):
        """소스 세션 미러 [src_start, src_start+total) → 요청 슬롯
        [dst_start, ...). ckey=True 면 위치-이동(oracle: 회전 없음, 출력 무효)."""
        b = self._mir.get(src_skey)
        if b is None or b["cap"] < src_start + total:
            raise RuntimeError(
                f"[ASTKV MIRROR] 원장-실물 불일치: 미러 없음 skey={src_skey} "
                f"[{src_start},{src_start + total})")
        kvd = self._kv[0][0].shape[1]
        stg = self._get_stg(L, kvd, dtype)
        # pageable 미러 → pinned 스테이징(CPU memcpy) → async H2D → scatter.
        # 버퍼 재사용 전 event 동기로 이전 H2D 완료를 보장한다(핑퐁).
        for i, c0 in enumerate(range(0, total, self.STG_TOK)):
            c1 = min(total, c0 + self.STG_TOK)
            n = c1 - c0
            sk, sv, ev = stg[i % 2]
            ev.synchronize()
            sk[:, :n].copy_(b["k"][:, src_start + c0:src_start + c1])
            sv[:, :n].copy_(b["v"][:, src_start + c0:src_start + c1])
            K = sk[:, :n].to(dev, non_blocking=True)
            V = sv[:, :n].to(dev, non_blocking=True)
            ev.record()
            if ckey and MIRROR_CKEY == "rot":
                self._rot_delta_(K, dst_start - src_start, dev)
            slots = self._slots_of(block_ids, dst_start + c0, n, bs, dev)
            for li in range(L):
                kf, vf = self._kv[li]
                kf.index_copy_(0, slots, K[li])
                vf.index_copy_(0, slots, V[li])
        w = self._wstat
        w["claims"] += 1
        w["tokens"] += total
        if ckey:
            w["ckey"] = w.get("ckey", 0) + 1
            w["ckey_tok"] = w.get("ckey_tok", 0) + total
        if w["claims"] % FILL_LOG_EVERY == 0 or w["claims"] == 1:
            print(f'[ASTKV MIRROR FILL] {w["claims"]:,}건 토큰 {w["tokens"]:,} 주입 '
                  f'(ckey {w.get("ckey", 0):,}건/{w.get("ckey_tok", 0):,}tok)',
                  flush=True)

    def _chunk_devs(self, devs):
        """편차 수집: 블록의 K(이번 요청 문맥으로 계산된 값) vs 청크 저장소 K(따로 계산, 회전)."""
        import numpy as np
        if not CHUNK_DEV_DIR:
            raise RuntimeError("[ASTKV CHUNK] astkv_chunk_dev 요청인데 ASTKV_CHUNK_DEV_DIR 가 없다")
        os.makedirs(CHUNK_DEV_DIR, exist_ok=True)
        dev = self._kv[0][0].device
        bs = self._block_size
        L = len(self._kv)
        for (name, skey, src, dst, n, block_ids) in devs:
            b = self._mir.get(skey)
            if b is None or b["cap"] < src + n:
                raise RuntimeError(f"[ASTKV CHUNK] 편차 수집: 청크 버퍼 없음 {skey} [{src},{src + n})")
            out = torch.empty(L, n, dtype=torch.float32)
            CH = 2048
            for c0 in range(0, n, CH):
                c1 = min(n, c0 + CH)
                slots = self._slots_of(block_ids, dst + c0, c1 - c0, bs, dev)
                Kp = b["k"][:, src + c0:src + c1].to(dev).contiguous()     # (L, m, kvd), 회전이 view 를 쓰므로 연속 필수
                self._rot_delta_(Kp, dst - src, dev)
                for li, (kf, _vf) in enumerate(self._kv):
                    Kf = torch.index_select(kf, 0, slots)                    # (m, kvd) 문맥 값
                    out[li, c0:c1] = (Kf.float() - Kp[li].float()).pow(2).sum(-1).cpu()
            # 10-18: 텐서 병렬이면 워커마다 KV 헤드 일부만 든다. 예전에는 두 워커가 같은 이름으로 저장해 한쪽(헤드 절반)만
            #   남았다. 이제 워커 번호를 붙이고 build_cb_recomp.py 가 워커들을 더해 전체 헤드 합을 만든다.
            rk = self._kv[0][0].device.index or 0
            np.save(os.path.join(CHUNK_DEV_DIR, f"{name}.tp{rk}.npy"), out.numpy())
        print(f"[ASTKV CHUNK DEV] {len(devs)}조각 저장 → {CHUNK_DEV_DIR}", flush=True)

    def wait_for_layer_load(self, layer_name):
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return

    def _flush_worker(self, done):
        import time as _t
        _f0 = _t.perf_counter() if TIMING else 0.0
        for (ev, sk_t, sv_t, skey, start, n) in done:
            _e0 = _t.perf_counter() if TIMING else 0.0
            ev.synchronize()
            _e1 = _t.perf_counter() if TIMING else 0.0
            b = self._mir_buf(skey, start + n)
            with self._flk:
                b["k"][:, start:start + n].copy_(sk_t[:, :n])
                b["v"][:, start:start + n].copy_(sv_t[:, :n])
            if TIMING:
                self._tm["flush_ev"] = self._tm.get("flush_ev", 0.0) + (_e1 - _e0)
                self._tm["flush_cp"] = self._tm.get("flush_cp", 0.0) + (_t.perf_counter() - _e1)
        if TIMING:
            self._tm["flush"] = self._tm.get("flush", 0.0) + (_t.perf_counter() - _f0)

    def _flush_records(self, wait=False):
        """pending 기록(D2H 완료분)을 백그라운드 스레드로 미러 본체에 반영.
        wait=True(주입 직전)면 진행 중 flush 까지 합류해 정합을 보장한다."""
        import threading
        if self._rpend:
            done = self._rpend
            self._rpend = []
            prev = self._flt
            def run():
                if prev is not None:
                    prev.join()
                try:
                    self._flush_worker(done)
                except Exception as e:      # 조용한 사망 금지
                    self._flush_err = getattr(self, "_flush_err", 0) + 1
                    print(f"[ASTKV MIRROR] ❌ flush 실패 #{self._flush_err}: {e!r}",
                          flush=True)
                    raise
            t = threading.Thread(target=run, daemon=True)
            t.start()
            self._flt = t
        if wait and self._flt is not None:
            self._flt.join()
            self._flt = None

    def wait_for_save(self):
        """TIER=mirror: forward 완료 후 이번 스텝 계산분 중 신규-위치를 기록.
        D2H 는 pinned 링에 async 로 걸고 미러 본체 반영은 지연한다(다음 스텝) —
        동기 D2H 는 콜드-단발 TTFT 에 그대로 얹혔다. 정합: start_load_kv 가 주입
        전에 _flush_records() 로 pending 을 먼저 반영한다."""
        if TIER != "mirror":
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, AstkvClaimMeta):
            return
        # wait=True: 링 스테이징(4슬롯) 재사용 전에 이전 flush 가 그 슬롯 읽기를
        # 끝냈음을 보장. forward 동안 스레드가 이미 일했으므로 실대기는 ~0.
        # 디코딩 스텝(기록·축출 없음)은 flush join 없이 즉시 빠진다.
        # 주의 — 이건 TPOT 손해의 해결책이 아니다. 2026-08-25 실측:
        #   · 조기 반환은 잘 걸린다 (기록스텝 100회당 skip 183회).
        #   · 그런데 TPOT 은 안 변한다. 같은 요청끼리 짝지은 비교로 수정 전후
        #     비율 0.996 / 0.985 (95% CI 가 1 을 포함) — 이득도 손해도 없음.
        #   · 손해의 본체는 join 이 아니라 아래 기록 경로다. TIMING 계측에서
        #     wait_for_save 총 24.66s 중 join 은 3.26s(13%) 뿐이고, 나머지
        #     ~21s(기록스텝당 ~214ms)가 index_select 수집 + D2H 스테이징이다.
        #   · ck vs off TPOT 손해는 짝지은 비교로 +14% (1.139 / 1.144) 로 실재.
        # 그러므로 TPOT 을 줄이려면 이 조기 반환이 아니라 기록 경로를 봐야 한다.
        if CHUNK and meta.devs:
            self._flush_records(wait=True)   # 청크 버퍼 반영 후 비교
            self._chunk_devs(meta.devs)
        if not meta.records and not meta.evicts:
            if TIMING:
                self._tm["skip"] = self._tm.get("skip", 0) + 1
            return
        # _t0/_t1 은 함수 끝 TIMING 블록이 쓴다. 조기 반환 뒤에 두어야 디코딩
        # 스텝에는 계측 비용이 안 붙는다(이 조기 반환이 이 수정의 목적).
        import time as _t
        _t0 = _t.perf_counter() if TIMING else 0.0
        self._flush_records(wait=True)
        _t1 = _t.perf_counter() if TIMING else 0.0
        for skey in meta.evicts:
            with self._flk:
                self._mir.pop(skey, None)
        if not meta.records or not self._kv:
            return
        bs = self._block_size
        dev = self._kv[0][0].device
        kvd, dtype = self._kv[0][0].shape[1], self._kv[0][0].dtype
        L = len(self._kv)
        CH = 1024
        if self._rstg is None:
            mk = lambda: (torch.empty(L, CH, kvd, dtype=dtype, pin_memory=True),
                          torch.empty(L, CH, kvd, dtype=dtype, pin_memory=True),
                          torch.cuda.Event())
            self._rstg = [mk() for _ in range(RING_SLOTS)]
        ri = 0
        gbuf = getattr(self, "_gbuf", None)
        if gbuf is None or gbuf[0][0].shape[1] < CH:
            self._gbuf = gbuf = [(torch.empty(L, CH, kvd, dtype=dtype, device=dev),
                                  torch.empty(L, CH, kvd, dtype=dtype, device=dev))
                                 for _ in range(GBUF_SLOTS)]
        for rec in meta.records:
            (skey, start, n, block_ids) = rec[:4]
            hint = rec[4] if len(rec) > 4 else 0
            self._mir_buf(skey, max(start + n, hint))   # 성장 1회로 선할당
            for c0 in range(0, n, CH):
                c1 = min(n, c0 + CH)
                m = c1 - c0
                sk_t, sv_t, ev = self._rstg[ri % len(self._rstg)]
                gk, gv = self._gbuf[ri % GBUF_SLOTS]
                ri += 1
                ev.synchronize()          # 링 재사용 전 이전 D2H 완료 보장
                slots = self._slots_of(block_ids, start + c0, m, bs, dev)
                for li, (kf, vf) in enumerate(self._kv):
                    torch.index_select(kf, 0, slots, out=gk[li, :m])
                    torch.index_select(vf, 0, slots, out=gv[li, :m])
                sk_t[:, :m].copy_(gk[:, :m], non_blocking=True)
                sv_t[:, :m].copy_(gv[:, :m], non_blocking=True)
                ev.record()
                self._rpend.append((ev, sk_t, sv_t, skey, start + c0, m))
        if TIMING:
            tm = self._tm
            tm["join"] = tm.get("join", 0.0) + (_t1 - _t0)
            tm["total"] = tm.get("total", 0.0) + (_t.perf_counter() - _t0)
            tm["steps"] = tm.get("steps", 0) + 1
            if tm["steps"] % 50 == 0:
                print(f'[ASTKV TIMING] steps={tm["steps"]} skip={tm.get("skip",0)} '
                      f'chunks={tm.get("chunks",0)} '
                      f'wait_for_save 총 {tm["total"]:.2f}s '
                      f'(join {tm["join"]:.2f}s, ring-sync {tm.get("ring",0):.2f}s) '
                      f'flush-thread 누적 {tm.get("flush",0):.2f}s '
                      f'(memcpy {tm.get("flush_cp",0):.2f}s, ev-sync {tm.get("flush_ev",0):.2f}s)',
                      flush=True)
        # 링(4개) 초과분은 위 ev.synchronize 가 자연 스로틀 — pending 은 링과
        # 함께 최대 4개까지만 미반영 상태로 남는다.
