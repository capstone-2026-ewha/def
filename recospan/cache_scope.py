"""cache_scope.py — 캐시 테이블의 범위(세션별 / 전역)를 한 곳에서 정한다.

왜 필요한가
  AST 의 고유 기여는 **세션 간**에만 있다(docs/team_review_20260730.md §3.4).
  단일 세션 안에서는 접두 일치가 95.43% 를 덮어 AST(14.07%)가 끼어들 자리가 없고,
  "다른 트레이스에 있으면서 위치도 다른" 토큰만이 AST 고유 몫이다(프롬프트의 2.016%,
  세션 21개로 늘리면 2.433%).

  그런데 현재 캐시는 세션마다 따로 만들어져 세션 간 재사용이 구조적으로 불가능하다.
  이 모듈이 그 키를 바꾼다.

왜 헬퍼로 빼나
  테이블 생성 지점이 두 곳이다.
    gpu_model_runner.py  일반 경로
    skip_runtime.py      compute-skip 경로 (_prepare_inputs 가 구멍을 정하려고 먼저 만든다)
  한 곳만 고치면 skip arm 에서만 세션별로 남아 arm 간 비교가 깨진다.

무엇이 바뀌고 무엇이 안 바뀌나
  바뀜   : 어느 테이블을 보는가
  안 바뀜: 조회 규칙. lookup 은 그대로 (지문, 시작위치, 길이) 가 전부 맞아야 hit_exact 다.
           따라서 전역으로 켜도 **엉뚱한 KV 를 갖다 쓰지 않는다** — 위치가 다르면
           miss_position 으로 떨어져 재계산한다.

기대 효과
  miss_fp(지문 자체가 없음) → miss_position(지문은 있는데 위치가 다름) 으로 이동한다.
  miss_position 은 T09 RoPE Δ-rotation 이 회수할 후보군이다. 세션 내 기준 2.21% 인
  이 값이 전역에서 얼마나 커지는지가 T09 에 들일 노력의 근거가 된다.

주의 (T10 서술에 반영할 것)
  전역에서도 (지문, 위치, 길이)가 전부 같으면 hit_exact 로 걸린다. 그런데 세션이
  다르면 앞 문맥이 다르므로 KV 가 비트 동일하지 않다. 즉 **전역 스코프의 hit_exact 는
  엄밀히 무손실이 아니다.** 적중 구성을 세는 이번 측정에서는 무관하지만, 품질을
  주장하는 실험에서는 명시해야 한다.
"""
import os

from recospan.session_cache_table import SessionCacheTable

# session | global
SCOPE = os.environ.get("ASTKV_CACHE_SCOPE", "session")
GLOBAL_KEY = "__global__"

_announced = [False]

# 설계안 D(claim_connector): 워커 커넥터는 runner 객체 없이 테이블을 찾아야 한다.
# runner 는 프로세스당 1개이므로 모듈 전역 레지스트리가 runner._astkv_sessions 와
# 동일 인스턴스를 가리키게만 하면 된다 — get_table 이 생성 시 함께 등록한다.
_BY_KEY: dict = {}


def table_key(session_id: str) -> str:
    return GLOBAL_KEY if SCOPE == "global" else session_id


def peek_table(key: str):
    """이미 만들어진 테이블 조회(없으면 None). key 는 table_key() 결과."""
    return _BY_KEY.get(key)


def get_table(runner, session_id: str) -> SessionCacheTable:
    """runner 에 붙은 테이블 딕셔너리에서 이 요청이 쓸 테이블을 꺼낸다(없으면 생성).

    runner 는 gpu_model_runner 인스턴스. 두 생성 지점이 같은 규칙을 쓰게 하는 것이
    이 함수의 전부다.
    """
    if not hasattr(runner, "_astkv_sessions"):
        runner._astkv_sessions = {}
    key = table_key(session_id)
    t = runner._astkv_sessions.get(key)
    if t is None:
        t = SessionCacheTable(key)
        runner._astkv_sessions[key] = t
        _BY_KEY[key] = t
        if not _announced[0]:
            _announced[0] = True
            print(f"[ASTKV SCOPE] {SCOPE} (첫 테이블 key={key})", flush=True)
    return t
