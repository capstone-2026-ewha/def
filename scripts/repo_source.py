"""repo_source.py — 워크로드 생성기가 저장소 파일을 읽는 공용 경로 (09-22).

왜: 생성기들이 `data/repos/<inst>/` 를 glob 으로 직접 읽었다. 그래서 1단계 에이전트 실행이
남긴 추적 밖 스크립트(`final_validation.py`, `test_fix.py` 등)와 **이미 고쳐진 정답 파일**이
워크로드에 섞였다(대표 클론 12개 중 7개 오염). 파일시스템 대신 `base_commit` 에서 읽으면
추적 밖·수정분이 구조적으로 못 들어오고, 워크로드가 커밋 해시로 재현된다.

테스트 제외 규칙도 여기로 모았다. 옛 규칙은 최상위 `tests/` 를 못 걸렀고(09-17 수정),
수정 규칙도 pytest 의 최상위 `testing/`·각 저장소의 `conftest.py` 를 남겼다(09-22 확인).

모드 (기본값 'old' 라 기존 판이 그대로 재현된다 — 단 재현은 현재 디스크 상태에 의존하므로
`data/repos/` 를 checkout·clean 하지 말 것):
  old   문자열 포함 제외 (`'/tests/' in rel`), 파일시스템에서 읽기 — 09-17 이전
  fix   경로 구성요소 제외, 파일시스템에서 읽기 — 09-17 판
  fix2  아래 통일 규칙 + **git 커밋에서 읽기** — 09-22 판

통일 규칙(fix2): `tests` 폴더는 어느 깊이든 제외 / `test`·`testing` 폴더는 저장소 맨 위일 때만
제외(`django/test/`, `sphinx/testing/`, `matplotlib/testing/`, `pylint/testutils/` 는 라이브러리가
제공하는 소스라 남긴다 — 정답 파일 300개 중 이런 폴더에 있는 것 0개) / 파일명 `test_*.py`,
`*_test.py`, `conftest.py` 제외 / `migrations`, `locale` 제외.
"""
import os
import subprocess


# ---------------------------------------------------------------- 제외 규칙
def excluded(rel, mode='old'):
    if mode == 'old':
        return any(x in rel for x in ('/tests/', 'test_', '/migrations/', '/locale/'))
    parts = rel.split('/')
    if mode == 'fix':
        return any(x in ('tests', 'migrations', 'locale') or x.startswith('test_') for x in parts)
    dirs, name = parts[:-1], parts[-1]
    if mode == 'fix3':
        # 10-01: fix2 와 같되 migrations 는 번호 붙은 마이그레이션 파일만 뺀다.
        # (fix2 는 폴더째 빼서 django 마이그레이션 엔진 소스 autodetector.py 등이 빠졌다)
        if any(d in ('tests', 'locale') for d in dirs):
            return True
        if dirs and dirs[-1] == 'migrations' and name[:1].isdigit():
            return True
    # fix2
    elif any(d in ('tests', 'migrations', 'locale') for d in dirs):
        return True
    if dirs and dirs[0] in ('test', 'testing'):          # 저장소 맨 위만
        return True
    if name == 'conftest.py' or name.startswith('test_') or name.endswith('_test.py'):
        return True
    return False


# ---------------------------------------------------------------- 읽기
def _git(repo_dir, *args):
    return subprocess.run(('git', '-C', repo_dir) + args,
                          capture_output=True, text=True, errors='ignore')


def head_matches(repo_dir, commit):
    """HEAD 가 base_commit 과 같은가 (다르면 경고용; 읽기 자체는 commit 으로 하므로 영향 없음)."""
    r = _git(repo_dir, 'rev-parse', 'HEAD')
    return r.returncode == 0 and r.stdout.strip() == commit


def _load_git(repo_dir, commit, mode):
    """커밋에서 .py 파일 전부를 {rel: text} 로. git cat-file --batch 한 번으로 내용을 받는다."""
    r = _git(repo_dir, 'ls-tree', '-r', commit)
    if r.returncode != 0:
        raise RuntimeError(f'git ls-tree 실패 {repo_dir} {commit[:8]}: {r.stderr.strip()[:200]}')
    want = []
    for line in r.stdout.splitlines():
        meta, _, path = line.partition('\t')
        bits = meta.split()
        if len(bits) < 3 or bits[1] != 'blob' or not path.endswith('.py'):
            continue
        if excluded(path, mode):
            continue
        want.append((bits[2], path))
    if not want:
        return {}
    p = subprocess.Popen(('git', '-C', repo_dir, 'cat-file', '--batch'),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out, _ = p.communicate(('\n'.join(sha for sha, _ in want) + '\n').encode())
    res, off = {}, 0
    for _, path in want:
        nl = out.index(b'\n', off)
        size = int(out[off:nl].split()[2])
        res[path] = out[nl + 1:nl + 1 + size].decode('utf-8', 'ignore')
        off = nl + 1 + size + 1          # 내용 뒤 개행 하나
    return res


def _load_fs(repo_dir, mode):
    import glob
    res = {}
    for p in glob.glob(f'{repo_dir}/**/*.py', recursive=True):
        rel = os.path.relpath(p, repo_dir)
        if excluded(rel, mode):
            continue
        try:
            res[rel] = open(p, errors='ignore').read()
        except Exception:
            continue
    return res


def load_repo(repo_dir, commit=None, mode='old'):
    """{상대경로: 내용}. mode='fix2' 면 commit 필수 (git 에서 읽음)."""
    if mode in ('fix2', 'fix3'):
        if not commit:
            raise ValueError('fix2/fix3 는 base_commit 이 필요하다')
        return _load_git(repo_dir, commit, mode)
    return _load_fs(repo_dir, mode)


def mode_from_env(var, default='old'):
    """기존 생성기와 같은 방식: <VAR>=fix / fix2, 없으면 옛 동작."""
    v = os.environ.get(var, '')
    return v if v in ('fix', 'fix2', 'fix3') else default


# ---------------------------------------------------------------- 점검표
def _commit_blobs(repo_dir, commit):
    """커밋의 .py 전부 {경로: 내용} (필터 없음)."""
    save = excluded
    try:
        globals()['excluded'] = lambda rel, mode: False
        return _load_git(repo_dir, commit, 'none')
    finally:
        globals()['excluded'] = save


def audit(repo_dir, commit, files, mode='fix2'):
    """조립에 **실제로 들어간** 파일을 커밋과 대조.

    files = {경로: 내용} (또는 경로만 담은 목록 — 그때는 내용 검사를 건너뛴다).
    반환 (테스트류, 추적 밖, 커밋과 내용 다름, 참고용 디스크 오염 수).
    앞의 셋이 0 이어야 조립이 깨끗하다. 넷째는 디스크가 더럽다는 표시일 뿐 워크로드와 무관하다.
    """
    has_text = isinstance(files, dict)
    rels = list(files)
    tests = sum(1 for rel in rels if excluded(rel, mode))
    blobs = _commit_blobs(repo_dir, commit)
    untracked = sum(1 for rel in rels if rel not in blobs)
    changed = sum(1 for rel in rels
                  if has_text and rel in blobs and blobs[rel] != files[rel]) if has_text else 0
    disk_dirty = 0
    for rel in rels:
        if rel not in blobs:
            continue
        try:
            if open(os.path.join(repo_dir, rel), errors='ignore').read() != blobs[rel]:
                disk_dirty += 1
        except Exception:
            pass
    return tests, untracked, changed, disk_dirty
