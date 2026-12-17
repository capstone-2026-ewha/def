# recospan/fingerprint_map_encode.py
# vllm_xargs 타입 제한(flat list만 허용)에 맞춰
# fingerprint_map을 세 개의 flat list로 인코딩/디코딩
# session_id: 멀티턴 세션 내 KV cache 공유를 위해 turn 간 동일 session_id를 부여
#   trace replay 스크립트에서 trace 파일 단위로 session_id를 생성해서 넘겨야 함
#   (OpenAI API request_id는 매 요청마다 달라지므로 session 연속성을 보장 못함)

_KEY_STARTS     = "astkv_fp_starts"
_KEY_ENDS       = "astkv_fp_ends"
_KEY_FPS        = "astkv_fp_hashes"
_KEY_SESSION_ID = "astkv_session_id"
# T30 선별 재계산: 주입을 금지하고 모델이 직접 계산할 구간 [(a,b), ...].
# 신호(uniform/ast/oracle) 계산은 클라이언트에서 하고 결과 구간만 넘긴다 —
# 스케줄러 핫패스에서 AST 파싱을 하지 않기 위함이고, 신호 교체 시 서버를
# 건드리지 않기 위함이다 (T32 는 클라이언트 플래그만 바뀐다).
_KEY_RECOMP_S   = "astkv_recomp_starts"
_KEY_RECOMP_E   = "astkv_recomp_ends"


def encode_fingerprint_map(fingerprint_map: list, session_id: str | None = None,
                           recomp: list | None = None) -> dict:
    """[(start, end, fp), ...] → vllm_xargs에 넣을 flat dict.

    session_id: 같은 trace(멀티턴 세션)에 속하는 turn들은 동일한 session_id를 넘겨야
                SessionCacheTable이 turn 간에 유지되어 hit이 발생함.
                None이면 vLLM 쪽에서 request_id를 fallback으로 사용 (세션 간 공유 안 됨).
    """
    result = {
        _KEY_STARTS: [int(s)  for s, e, fp in fingerprint_map],
        _KEY_ENDS:   [int(e)  for s, e, fp in fingerprint_map],
        _KEY_FPS:    [str(fp) for s, e, fp in fingerprint_map],
    }
    if session_id is not None:
        result[_KEY_SESSION_ID] = str(session_id)
    if recomp:
        result[_KEY_RECOMP_S] = [int(a) for a, b in recomp]
        result[_KEY_RECOMP_E] = [int(b) for a, b in recomp]
    return result


def decode_recomp(xargs: dict) -> list:
    """vllm_xargs → 재계산 구간 [(a, b), ...] (프롬프트 토큰 좌표, 정렬됨)."""
    a = xargs.get(_KEY_RECOMP_S)
    b = xargs.get(_KEY_RECOMP_E)
    if not a or not b or len(a) != len(b):
        return []
    return sorted(zip(a, b))


def decode_fingerprint_map(xargs: dict) -> list:
    """vllm_xargs → [(start, end, fp), ...]. astkv 키 없으면 [] 반환"""
    starts = xargs.get(_KEY_STARTS)
    ends   = xargs.get(_KEY_ENDS)
    fps    = xargs.get(_KEY_FPS)
    if starts is None or ends is None or fps is None:
        return []
    return list(zip(starts, ends, fps))


def decode_session_id(xargs: dict) -> str | None:
    """vllm_xargs → session_id. 없으면 None 반환"""
    return xargs.get(_KEY_SESSION_ID)
