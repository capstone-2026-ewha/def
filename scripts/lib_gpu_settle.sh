# lib_gpu_settle.sh — 팔 사이에 서버를 끄고 GPU 가 실제로 빌 때까지 기다린다 (10-17).
# 왜: accuracy-server 에서 x0 팔(미러 80만 토큰 ≈ CPU 100GB) 다음 기동 때 앞 서버의 워커 2개(Worker_TP0/TP1)가 GPU 를
#   쥔 채 남아(10.5GB·31.4GB) 새 서버가 초기화에 실패했다(10-17 01:39, xver_carry_q_1016_dedup0 sympy off).
#   serve.sh 의 종료는 API 서버·엔진 PID 만 끈다. 그래서 여기서 GPU 메모리를 직접 확인한다.
# 정리 대상: nvidia-smi 의 GPU 프로세스 중 명령줄에 이 프로젝트 경로(ast-kv/envs/vllm)가 있는 것만. 다른 사용자·다른 프로그램은 건드리지 않는다.
# 사용: . scripts/lib_gpu_settle.sh ; gpu_settle || exit 1
gpu_settle() {
  local lim=${GPU_SETTLE_MIB:-1000} used i pid
  astkv_kill_servers > /dev/null 2>&1
  for i in $(seq 1 36); do                     # 최대 3분 기다림
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-0}" -le "$lim" ] && return 0
    sleep 5
  done
  echo "   [gpu_settle] 3분 뒤에도 GPU ${used} MiB — 남은 이 프로젝트 vLLM 프로세스 정리"
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    # 10-17 오후: vLLM 워커는 명령줄을 "VLLM::Worker_TP0" 로 바꾼다 → 명령줄만 보면 못 잡음(accuracy-server 실제 사례).
    #   실행 파일(/proc/<pid>/exe)이 이 프로젝트 env 의 python 인지도 본다. 다른 사용자 프로세스는 /proc 접근이 막혀 빈 값 → 건드리지 않음.
    if tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | grep -q "ast-kv/envs/vllm" || \
       readlink -f /proc/$pid/exe 2>/dev/null | grep -q "^${RECOSPAN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/envs/vllm/"; then
      echo "   [gpu_settle] kill -9 $pid ($(tr '\0' ' ' < /proc/$pid/cmdline | cut -c1-80))"; kill -9 "$pid" 2>/dev/null
    fi
  done
  for i in $(seq 1 12); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-0}" -le "$lim" ] && { echo "   [gpu_settle] GPU 비움 확인"; return 0; }
    sleep 5
  done
  echo "   ❌ [gpu_settle] GPU 가 비지 않는다 (${used} MiB) — 다른 프로그램이 쓰는지 확인"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  return 1
}
