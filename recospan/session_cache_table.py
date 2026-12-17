"""
session_cache_table.py
-----------------------
T03: Naive KV reuse 훅 (RoPE shift 없는 exact fingerprint hit-only 경로).
"""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import os
import time

# --- O3-a: 캐시 텐서를 고정(pinned) 메모리에 둔다 -----------------------------
# 왜: replace_spans_ 가 hit 스팬마다·레이어마다 CPU→GPU 로 복사한다. hit rate 가
# 94.13% 라 run 당 약 97만 회다. 핀 안 된(pageable) 호스트 메모리와의 전송은 CUDA 가
# 동기로 처리하므로 매번 스트림이 멈춘다. 이것이 훅 비용 −8.9% 의 주범으로 지목됐다
# (docs/team_review_20260730.md §10.6 — 그래프 분할 가설은 op0 −0.89% 로 기각).
#
# 고정 메모리는 스왑이 안 되는 자원이라 무제한으로 잡으면 시스템이 위험하다.
# 예산을 두고 넘으면 그냥 일반 메모리에 둔다(성능만 손해, 동작은 동일).
PIN = os.environ.get("ASTKV_PIN", "1") == "1"
PIN_BUDGET_MB = int(os.environ.get("ASTKV_PIN_BUDGET_MB", "4096"))
_pinned_bytes = [0]
_pin_stat = [0, 0]          # [고정 성공, 예산 초과로 건너뜀]


def _tensor_bytes(t) -> int:
    return 0 if t is None else t.numel() * t.element_size()


def _maybe_pin(t):
    """예산 안이면 고정 메모리로 옮긴다. 실패해도 원본을 그대로 돌려준다."""
    if not PIN or t is None:
        return t
    # GPU 상주 모드(8.3)에서는 엔트리가 이미 GPU 텐서다. 고정할 대상이 아니고
    # pin_memory() 를 부르면 호스트로 되돌아와 상주의 의미가 사라진다.
    if t.is_cuda:
        return t
    try:
        if t.is_pinned():
            return t
        nb = _tensor_bytes(t)
        if _pinned_bytes[0] + nb > PIN_BUDGET_MB * 1024 * 1024:
            _pin_stat[1] += 1
            return t
        p = t.pin_memory()
        _pinned_bytes[0] += nb
        _pin_stat[0] += 1
        if _pin_stat[0] in (1, 100) or _pin_stat[0] % 2000 == 0:
            print(f'[ASTKV PIN] 고정 {_pin_stat[0]:,}개 '
                  f'{_pinned_bytes[0]/2**20:,.0f} MiB / 예산 {PIN_BUDGET_MB:,} MiB  '
                  f'예산초과 건너뜀 {_pin_stat[1]:,}', flush=True)
        return p
    except Exception as e:                    # 고정 실패는 치명적이지 않다
        print(f'[ASTKV PIN ERROR] {e}', flush=True)
        return t


# --- LRU eviction: 캐시 전체 크기 상한 (2026-08-04, team_review_20260730.md §12.3/§13) --
# 지금까지 테이블은 삽입만 되고 축출이 없었다 — §12 에서 168세션 근방 크래시로 실측
# 확인된 문제고, §13 이 제안한 GPU 상주 캐시(설계안 C)의 선행 조건이기도 하다.
# 예산을 넘으면 가장 오래 안 쓰인(LRU) 엔트리부터 축출한다.
#
# 예산은 **프로세스 전체**(SessionCacheTable 인스턴스 전부 합산) 기준이다. 실제
# 한계 자원(호스트 메모리)이 스코프(세션별/전역, cache_scope.py)를 안 가리기 때문에,
# 테이블마다 따로 예산을 두면 스코프에 따라 실질 상한이 배로 달라지는 문제가 생긴다.
#
# 0(기본값) = 축출 안 함 — 기존 동작 그대로, 켜지 않은 실험은 전혀 영향받지 않는다.
# 값을 바꿔가며 재기동하면 히트율 대 캐시크기 곡선도 겸해서 잴 수 있다.
# --- A(RoPE-oracle) TTFT 상한 측정 전용 (2026-08-12) --------------------------
# 위치가 달라도 지문·길이가 맞으면 재사용을 허용한다. RoPE Δ-rotation 이 완벽히
# 작동한다고 가정했을 때의 TTFT/skip 상한을 재는 치트 모드 — **출력 정합성 무효**.
# 리플레이는 턴별 프롬프트가 트레이스로 고정이라 다음 턴 입력은 오염되지 않는다.
ORACLE_POS = os.environ.get("ASTKV_ORACLE_POS", "0") == "1"
if ORACLE_POS:
    print("[ASTKV ORACLE] 위치 무시 재사용 활성 — TTFT 상한 측정 전용, 출력 무효",
          flush=True)

# --- A안: 승격 캐시 — 재등장이 확인된 span 만 적재한다 (2026-08-15) --------------
# 왜: 적재된 KV 는 vLLM 의 paged KV cache 와 **중복**이다. 같은 forward 에서 계산된
# 값이 attn 안에서 vLLM 블록에도 쓰이고 여기에 사본이 하나 더 생긴다. 그 사본의
# 값어치는 vLLM LRU 와 무관하게 살아남는다는 점 하나뿐이라, 한 번도 재사용되지 않고
# 축출되는 엔트리는 순수한 낭비다(ASTKV_HIT_HIST=1 이 그 비중을 잰다).
#
# 무엇을 바꾸나: 지문이 처음 나타나면 키만 남기고 적재를 건너뛴다. 같은 키가 다시
# miss 로 오면 그때 적재한다. 즉 "두 번 나타난 span 만 캐시에 들어간다".
#
# 대가: 적재가 한 등장 늦어지므로 hit 이 그만큼 뒤로 밀린다. skip 모드에서는 구멍
# 개수도 같이 준다. 절감(MiB)과 손실(hit/skip)을 같이 재야 판단이 된다.
#
# 0(기본값) = 기존 동작 — 켜지 않은 실험은 전혀 영향받지 않는다.
PROMOTE = os.environ.get("ASTKV_PROMOTE", "0") == "1"
if PROMOTE:
    print("[ASTKV PROMOTE] 승격 캐시 활성 — 재등장한 span 만 적재", flush=True)

CACHE_BUDGET_MB = int(os.environ.get("ASTKV_CACHE_BUDGET_MB", "0"))
_cache_bytes = [0]
_evict_stat = [0]
_lru: "OrderedDict[int, tuple]" = OrderedDict()   # id(entry) -> (table, fingerprint, entry, nbytes)


def _lru_touch(entry: "CacheEntry") -> None:
    """조회 hit 때 최신으로 올린다. 예산이 꺼져 있으면(등록 안 됨) 아무 일도 안 한다."""
    key = id(entry)
    if key in _lru:
        _lru.move_to_end(key)


def _lru_register(table: "SessionCacheTable", fingerprint: str, entry: "CacheEntry") -> None:
    if CACHE_BUDGET_MB <= 0:
        return
    nbytes = _tensor_bytes(entry.K) + _tensor_bytes(entry.V)
    _lru[id(entry)] = (table, fingerprint, entry, nbytes)
    _cache_bytes[0] += nbytes
    _evict_over_budget()


# --- hit_count 분포 진단 (2026-08-09) -----------------------------------------
# 왜 필요한가: prefix-ON 예산 스윕에서 건너뜀이 1024→3072 MiB 에 1.46%→13.80% 로
# **가속**했다. 선형이 아니라 가속하는 건 LRU 가 재사용되기 전에 버리는 스래싱
# 신호다. 즉 4 GiB 가 필요한 게 데이터량 때문인지 정책 때문인지 구분해야 한다.
# "한 번도 안 쓰인 엔트리가 몇 MiB 를 차지하나"를 알면 답이 나온다.
# 진단 전용 — 축출 동작은 건드리지 않는다.
HIT_HIST = os.environ.get("ASTKV_HIT_HIST", "0") == "1"
_evicted_hist: "dict[int, list]" = {}      # hit_count -> [엔트리 수, bytes]


def _hist_add(h: dict, hits: int, nbytes: int) -> None:
    slot = h.setdefault(hits, [0, 0])
    slot[0] += 1
    slot[1] += nbytes


def report_hit_hist() -> None:
    """축출된 엔트리 + 살아있는 엔트리의 hit_count 분포를 찍는다."""
    if not HIT_HIST:
        return
    h = {k: list(v) for k, v in _evicted_hist.items()}
    for _table, _fp, entry, nbytes in _lru.values():      # 아직 살아있는 것들
        _hist_add(h, entry.hit_count, nbytes)
    if not h:
        return
    tot_n = sum(v[0] for v in h.values())
    tot_b = sum(v[1] for v in h.values())
    if tot_n == 0:
        return
    lines = []
    for k in sorted(h):
        n, b = h[k]
        if k > 5 and k != max(h):
            continue
        lines.append(f'hit={k}: {n:,}개 {b/2**20:,.0f}MiB ({100*b/tot_b:.1f}%)')
    # 누적: hit_count >= k 인 엔트리가 차지하는 바이트
    cum = []
    for k in (1, 2, 3, 5):
        b = sum(v[1] for kk, v in h.items() if kk >= k)
        n = sum(v[0] for kk, v in h.items() if kk >= k)
        cum.append(f'>={k}: {n:,}개 {b/2**20:,.0f}MiB ({100*b/tot_b:.1f}%)')
    print(f'[ASTKV HIT HIST] 전체 {tot_n:,}개 {tot_b/2**20:,.0f}MiB  |  '
          + '  '.join(lines) + '  |  누적  ' + '  '.join(cum), flush=True)


def _evict_over_budget() -> None:
    budget = CACHE_BUDGET_MB * 1024 * 1024
    while _cache_bytes[0] > budget and _lru:
        _, (table, fingerprint, entry, nbytes) = _lru.popitem(last=False)

        lst = table.table.get(fingerprint)
        if lst is not None:
            for i, e in enumerate(lst):
                if e is entry:            # 값(field) 비교 아님 — 텐서 필드의 dataclass
                    lst.pop(i)             # __eq__ 는 elementwise 라 반드시 identity 로 찾는다
                    break
            if not lst:
                del table.table[fingerprint]

        _cache_bytes[0] -= nbytes
        # GPU 엔트리는 핀 회계 대상이 아니다. is_pinned() 를 CUDA 텐서에 부르는 것도
        # 피한다(버전에 따라 의미가 다르다). 참조를 끊으면 캐싱 할당자가 회수한다.
        if entry.K is not None and not entry.K.is_cuda and entry.K.is_pinned():
            _pinned_bytes[0] -= _tensor_bytes(entry.K)
        if entry.V is not None and not entry.V.is_cuda and entry.V.is_pinned():
            _pinned_bytes[0] -= _tensor_bytes(entry.V)
        # entry.K/V 를 None 으로 만들지 않는다. 축출은 forward 중 insert() 경로에서
        # 일어나는데, 같은 forward 의 _hit_decisions 가 이 엔트리를 이미 참조 중일 수
        # 있다 — 그때 None 을 넣으면 replace_spans_ 가 죽는다. 테이블과 _lru 에서
        # 빠졌으므로 그 참조가 사라지는 순간 파이썬 refcount 가 GPU 메모리를 놓아준다.

        if HIT_HIST:
            _hist_add(_evicted_hist, entry.hit_count, nbytes)

        _evict_stat[0] += 1
        n = _evict_stat[0]
        if n in (1, 100) or n % 2000 == 0:
            print(f'[ASTKV LRU] 축출 {n:,}개  현재 {_cache_bytes[0]/2**20:,.0f} MiB '
                  f'/ 예산 {CACHE_BUDGET_MB:,} MiB', flush=True)
            report_hit_hist()


@dataclass
class CacheEntry:
    pos_origin: int
    n_tokens: int
    K: Any
    V: Any
    last_used: float = field(default_factory=time.time)
    hit_count: int = 0
    # B안(ASTKV_ENTRY_DTYPE=fp8). None 이면 K/V 가 모델 dtype 그대로라는 뜻이고,
    # 소비 경로들은 그때 예전과 완전히 같은 코드를 탄다.
    # 값은 0-dim 텐서다 — .item() 을 부르면 적재 경로에 GPU 동기화가 생긴다.
    k_scale: Any = None
    v_scale: Any = None
    orig_dtype: Any = None      # 되돌릴 dtype. 스테이징 버퍼가 이 값으로 잡힌다.


class SessionCacheTable:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.table: Dict[str, List[CacheEntry]] = {}
        self.stats: Counter = Counter()
        # 진단 계수. **stats 에 넣으면 안 된다** — summary() 의 total_lookups 가
        # sum(self.stats.values()) 라 조회 총계가 오염된다.
        self.diag: Counter = Counter()
        # A안: 한 번 이상 나타난 span 의 키. 실측 규모는 지문 16,021 / 엔트리
        # 42,344 개(results/sweep 최대치) 라 int 하나씩 담아도 3 MiB 수준이고,
        # KV 사본(working set 4,059 MiB)에 비하면 무시할 수 있다 — 상한을 두지 않는다.
        self.seen: set = set()

    def lookup(self, fingerprint: str, position_start: int, n_tokens: int = None):
        # 토큰 가중 계수 — 조회 "횟수" 말고 조회가 덮는 "토큰 수"를 같이 센다.
        # 스팬 길이가 제각각이라(8토큰짜리와 200토큰짜리가 조회 1건으로 동일하게
        # 잡힘) miss_position 의 조회-비율만으로는 재계산량을 못 말한다. n_tokens 가
        # None 이면(호출부가 길이를 안 줌) 가중할 수 없으므로 더하지 않는다.
        tok = n_tokens or 0

        entries = self.table.get(fingerprint)

        if not entries:
            self.stats["miss_fp"] += 1
            self.diag["miss_fp_tokens"] += tok
            return None, "miss_fp"

        # 길이 가드: 같은 (fp, position)이어도 캐시 토큰 수와 현재 서브트리 토큰 수가
        # 다르면 reuse 불가 (fp 는 α-rename/리터럴 정규화 때문에 토큰 길이를 보장하지
        # 않는다). splice 크래시·오염 방지.
        #
        # 2026-08-02 수정: 위치가 맞는 **첫 항목에서 즉시 반환하면 안 된다.**
        # 같은 (fp, pos) 에 길이가 다른 변종이 여러 개 담길 수 있으므로(insert 도 같이
        # 고쳤다) 끝까지 훑어야 뒤에 있는 길이 일치 항목을 찾는다. 이걸 안 고치면
        # insert 만 고쳐봐야 새로 담긴 변종을 영영 못 본다.
        matched_pos = False
        for entry in entries:
            if entry.pos_origin != position_start:
                continue
            matched_pos = True
            if n_tokens is not None and entry.n_tokens != n_tokens:
                continue
            entry.last_used = time.time()
            entry.hit_count += 1
            _lru_touch(entry)
            self.stats["hit_exact"] += 1
            self.diag["hit_exact_tokens"] += tok
            return entry, "hit_exact"

        # oracle 모드: 위치 불일치여도 지문+길이가 맞으면 재사용 (TTFT 상한 측정 전용).
        # 길이 일치는 필수 — 아니면 splice/fill 의 shape 이 깨진다.
        if ORACLE_POS and n_tokens is not None:
            for entry in entries:
                if entry.n_tokens == n_tokens:
                    entry.last_used = time.time()
                    entry.hit_count += 1
                    _lru_touch(entry)
                    self.stats["hit_oracle"] += 1
                    self.diag["hit_oracle_tokens"] += tok
                    return entry, "hit_oracle"

        if matched_pos:            # 위치는 맞았는데 길이가 하나도 안 맞은 경우만
            self.stats["miss_length"] += 1
            self.diag["miss_length_tokens"] += tok
            return None, "miss_length"

        self.stats["miss_position"] += 1
        self.diag["miss_position_tokens"] += tok
        return None, "miss_position"

    def should_store(self, fingerprint: str, position_start: int,
                     n_tokens: int) -> bool:
        """A안: 이 miss span 의 KV 를 실제로 적재할지. 첫 등장이면 False.

        훅이 forward 당 한 번(레이어 루프 밖)만 부른다 — record 경로가 이 판정을
        보고 buf.add() 자체를 건너뛰어야 clone/D2H 비용까지 같이 사라진다.

        키는 lookup 의 hit 조건과 **같아야 한다.** 다르면 적재해도 영영 hit 이
        안 되는 엔트리가 생긴다. oracle 모드는 위치를 안 보므로 키에서도 뺀다.

        hash() 충돌은 정합성에 무해하다 — 충돌하면 그 span 이 한 등장 일찍 적재될
        뿐이고, 적재되는 값은 언제나 그 forward 의 실제 계산값이다.

        LRU 축출로 엔트리가 사라진 뒤 다시 miss 로 오면 seen 에 남아 있어 곧바로
        재적재된다. 재등장이 이미 증명된 span 이므로 의도한 동작이다.
        """
        if not PROMOTE:
            return True
        key = hash((fingerprint, n_tokens) if ORACLE_POS
                   else (fingerprint, position_start, n_tokens))
        if key in self.seen:
            return True
        self.seen.add(key)
        self.diag["promote_deferred"] += 1
        self.diag["promote_deferred_tokens"] += n_tokens
        return False

    def insert(self, fingerprint: str, position_start: int, n_tokens: int,
               K: Any, V: Any, k_scale: Any = None, v_scale: Any = None,
               orig_dtype: Any = None) -> None:
        entries = self.table.setdefault(fingerprint, [])

        # 2026-08-02 수정: 중복 판정 키에 n_tokens 를 넣는다. 전에는 (fp, pos) 만 봐서
        # 길이가 다른 변종의 적재가 통째로 막혔고(전역 스코프에서 세션 A 가 먼저
        # 넣으면 세션 B 는 못 들어간다), 그 뒤 B 의 조회는 영원히 miss_length 였다.
        # 진짜 중복(pos + len 동일)은 여전히 차단한다.
        pos_seen = False
        for entry in entries:
            if entry.pos_origin != position_start:
                continue
            pos_seen = True
            if entry.n_tokens == n_tokens:
                return
        if pos_seen:
            # 예전 코드였다면 여기서 버려졌을 적재. 0 이 아니면 그 버그가 실재했다는 증거.
            self.diag["len_variant_insert"] += 1

        # O3-a: 적재 시점에 한 번만 고정한다. 적재는 miss 스팬(5.87%)에서만 일어나고
        # 조회(hit 94.13%)는 그 몇십 배라, 여기서 한 번 내는 비용이 훨씬 싸다.
        entry = CacheEntry(
            pos_origin=position_start,
            n_tokens=n_tokens,
            K=_maybe_pin(K),
            V=_maybe_pin(V),
            k_scale=k_scale,
            v_scale=v_scale,
            orig_dtype=orig_dtype,
        )
        entries.append(entry)
        _lru_register(self, fingerprint, entry)

    def hit_rate(self) -> float:
        total = sum(self.stats.values())
        if total == 0:
            return 0.0
        return self.stats["hit_exact"] / total * 100

    def summary(self) -> Dict[str, Any]:
        total = sum(self.stats.values())
        return {
            "session_id": self.session_id,
            "total_lookups": total,
            "hit_exact": self.stats["hit_exact"],
            "hit_oracle": self.stats["hit_oracle"],
            "hit_oracle_tokens": self.diag["hit_oracle_tokens"],
            "miss_position": self.stats["miss_position"],
            "miss_length": self.stats["miss_length"],
            "miss_fp": self.stats["miss_fp"],
            "hit_rate_pct": self.hit_rate(),
            "num_fingerprints": len(self.table),
            "num_entries_total": sum(len(v) for v in self.table.values()),
            # 적재 진단값. 조회 카운터가 아니라서 total_lookups 에 안 들어간다.
            "len_variant_insert": self.diag["len_variant_insert"],
            # A안 승격 캐시. deferred 는 "첫 등장이라 적재를 미룬" 횟수 —
            # 이 값이 0 이면 PROMOTE 가 안 켜진 것이다(조건 확인용).
            "promote_deferred": self.diag["promote_deferred"],
            "promote_deferred_tokens": self.diag["promote_deferred_tokens"],
            "promote_seen_keys": len(self.seen),
            # 토큰 가중 계수 — 조회 건수(위 4개)와 별개로 토큰 수 기준 합계.
            # "조회의 X%" 가 아니라 "프롬프트 토큰의 X%"를 말하기 위한 값.
            "hit_exact_tokens": self.diag["hit_exact_tokens"],
            "miss_position_tokens": self.diag["miss_position_tokens"],
            "miss_length_tokens": self.diag["miss_length_tokens"],
            "miss_fp_tokens": self.diag["miss_fp_tokens"],
        }

    def clear(self) -> None:
        # 미사용 유틸리티. 쓰게 되면 _lru/_cache_bytes 도 이 테이블 몫만큼 정리해야 한다
        # (지금은 안 함 — 아무 데서도 안 부르므로 방치된 계정 불일치가 생길 일이 없다).
        self.table.clear()
        self.stats.clear()
        self.diag.clear()
        self.seen.clear()
