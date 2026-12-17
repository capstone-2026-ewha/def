# lib_serverkill.sh — vLLM 서버만 골라 죽인다. source 해서 쓴다.
#
# 왜 필요한가: `pkill -f 'vllm.entrypoints.openai.api_server'` 는 명령줄에 그
# 문자열이 들어 있기만 하면 전부 잡는다. 그래서 서버가 아니라 그 문자열을 인자로
# 들고 도는 남의 프로세스까지 죽였다 — 2026-08-25 두 번 발생:
#   · run_tpot.sh 를 백그라운드로 돌리자 pkill 이 자기 부모 셸을 죽여 실험이 중단.
#   · 정리 명령을 셸에서 직접 돌리자 그 셸 자신이 죽었다(exit 144).
# 대기 루프 `while pgrep -f ...` 도 같은 이유로 남의 셸을 서버로 착각해 영원히
# 안 끝날 수 있었다.
#
# 좁히는 기준 두 가지 (명령줄 문자열만으로는 부족하다):
#   1. /proc/PID/exe 가 이 트리의 vllm 파이썬일 것 — 셸·grep·에이전트는 탈락한다.
#      (EngineCore 는 명령줄을 VLLM::EngineCore 로 바꾸지만 exe 는 그대로다.)
#   2. 자기 자신과 조상 프로세스는 후보에 아예 넣지 않는다 — 자기 부모를 죽이는
#      사고를 구조적으로 막는다.
#
# 쓰는 쪽에서 ASTKV_PY 를 지정하면 그 파이썬 기준, 없으면 이 파일 위치에서 유도.

_astkv_py_real() {
  local py=${ASTKV_PY:-}
  if [ -z "$py" ]; then
    py=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs/vllm/bin/python
  fi
  readlink -f "$py" 2>/dev/null || echo "$py"
}

# 죽여야 할 서버 PID 들을 공백으로 구분해 출력. 없으면 아무것도 출력 안 함.
astkv_server_pids() {
  local py_real chain=" " p=$$ pid exe
  py_real=$(_astkv_py_real)
  while [ "${p:-0}" -gt 1 ]; do
    chain="$chain$p "
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  done
  for pid in $(pgrep -f 'vllm\.entrypoints\.openai\.api_server|VLLM::EngineCore' 2>/dev/null); do
    case "$chain" in *" $pid "*) continue ;; esac
    exe=$(readlink -f "/proc/$pid/exe" 2>/dev/null)
    [ "$exe" = "$py_real" ] && printf '%s ' "$pid"
  done
}

# TERM → (최대 60초 대기) → KILL. 남의 프로세스는 건드리지 않는다.
astkv_kill_servers() {
  local victims left i
  victims=$(astkv_server_pids)
  if [ -z "${victims// /}" ]; then
    echo "   실행 중인 서버 없음"
    return 0
  fi
  echo "   대상 PID: $victims"
  kill $victims 2>/dev/null
  for i in $(seq 30); do
    [ -z "$(astkv_server_pids | tr -d ' ')" ] && break
    sleep 2
  done
  left=$(astkv_server_pids)
  if [ -n "${left// /}" ]; then
    echo "   TERM 후에도 남아 KILL: $left"
    kill -9 $left 2>/dev/null
    sleep 2
  fi
  return 0
}

# 서버가 살아있나. `pgrep -f 'vllm...api_server'` 로 확인하면 그 문자열을 들고 있는
# 남의 셸을 서버로 착각해서, 서버가 죽었는데도 "살아있음" 으로 읽는다.
astkv_server_alive() {
  [ -n "$(astkv_server_pids | tr -d ' ')" ]
}
