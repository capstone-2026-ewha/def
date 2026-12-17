"""model_select.py — 모델 선택의 단일 출처 (2026-09-03, 일반화 실험).

`ASTKV_MODEL` 환경변수로 고른다: 별칭(qwen|mistral|llama) 또는 모델 디렉터리 경로.
기본은 qwen (기존 실험 조건 그대로). serve.sh(서버), rag_serve_probe.py(요청 model 필드),
채점·워크로드 스크립트(토크나이저)가 전부 이 함수를 거치므로 서버와 클라이언트가
다른 모델을 보는 사고가 안 난다.

별칭 표는 여기 한 곳에만 둔다 — 스크립트마다 표를 두면 그 표가 다음 하드코딩이 된다.

사용 (파이썬):
    sys.path.insert(0, f'{ROOT}/scripts'); from model_select import resolve_model
    MODEL = resolve_model(ROOT)
사용 (셸):
    MODEL_PATH=$("$PY" "$ROOT/scripts/model_select.py")           # 경로
    "$PY" "$ROOT/scripts/model_select.py" tag                     # 짧은 태그 (결과 파일명용)
"""
import os
import sys

ALIASES = {
    'qwen':    'Qwen3-Coder-30B-A3B-FP8',
    'mistral': 'Mistral-7B-Instruct-v0.3',
    'llama':   'Llama-3.1-8B-Instruct',
}
DEFAULT = 'qwen'


def resolve_model(root, sel=None):
    """별칭/경로 → 모델 디렉터리 절대경로. config.json 이 없으면 예외 (조용한 기본값 금지)."""
    sel = sel if sel is not None else os.environ.get('ASTKV_MODEL', DEFAULT)
    sel = sel.strip()
    if '/' in sel:
        path = os.path.abspath(os.path.expanduser(sel))
    elif sel in ALIASES:
        path = os.path.join(root, 'models', ALIASES[sel])
    else:
        raise SystemExit(f'❌ ASTKV_MODEL={sel!r} — {"|".join(ALIASES)} 또는 모델 경로')
    if not os.path.isfile(os.path.join(path, 'config.json')):
        raise SystemExit(f'❌ {path}/config.json 없음')
    return path


def model_tag(path):
    """결과 파일명에 붙일 짧은 태그: 별칭이면 별칭, 아니면 디렉터리명 소문자."""
    base = os.path.basename(path.rstrip('/'))
    for k, v in ALIASES.items():
        if v == base:
            return k
    return base.lower()


def closedbook_path(root, model=None):
    """closed-book(암기 대조군) 응답 파일 경로.

    **모델마다 외우는 것이 다르므로 모델별로 따로 만들어야 한다.** 이 파일은 "어느 문항을
    시험 대상에서 뺄지"(외워서 맞히는 문항 제외)를 정하므로, 다른 모델의 것을 쓰면 시험
    부분집합 자체가 틀린다.

    qwen 은 기존 파일명(`rag_text_fclosedoff.json`)을 그대로 쓴다 — 08-30·09-01 표가 이
    파일로 계산됐고 이름을 바꾸면 그 결과가 재현되지 않는다. 다른 모델은 태그를 붙인다.
    `ASTKV_CLOSEDBOOK` 로 직접 지정할 수도 있다(루트 기준 상대 또는 절대).
    """
    env = os.environ.get('ASTKV_CLOSEDBOOK')
    if env:
        return env if os.path.isabs(env) else os.path.join(root, env)
    tag = model_tag(model or resolve_model(root))
    name = ('rag_text_fclosedoff.json' if tag == 'qwen'
            else f'rag_text_{tag}_fclosedoff.json')
    return os.path.join(root, 'results', name)


def load_closedbook(root, model=None):
    """closed-book 응답을 읽는다. 없으면 만드는 방법을 알려주고 멈춘다.

    조용히 다른 모델 파일로 넘어가면 시험 부분집합이 틀린 채 표가 나온다 — 그 사고를
    막으려고 여기서 끊고, 쓰는 파일을 항상 출력한다.
    """
    import json
    p = closedbook_path(root, model)
    tag = model_tag(model or resolve_model(root))
    if not os.path.isfile(p):
        raise SystemExit(
            f'❌ closed-book 응답이 없다: {p}\n'
            f'   모델 {tag} 용으로 먼저 만들 것:\n'
            f'     ASTKV_MODEL={tag} bash scripts/run_closedbook.sh')
    d = json.load(open(p))
    print(f'[closed-book] {os.path.basename(p)} ({len(d)}문항, 모델 {tag})')
    return d


if __name__ == '__main__':
    root = os.environ.get('ASTKV_ROOT') or os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    p = resolve_model(root)
    print(model_tag(p) if (len(sys.argv) > 1 and sys.argv[1] == 'tag') else p)
