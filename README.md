# ReCoSpan: Reusing KV Cache Spans Across Requests and Revisions for Code RAG Serving

코드 RAG 서빙에서 요청 사이에 반복되는 소스 코드 구간의 KV 캐시를 재사용해 첫 토큰 지연(TTFT)을 줄이는 시스템입니다.
졸업프로젝트 결과물이며, DAC 2027에 제출한 논문
"ReCoSpan: Reusing KV Cache Spans Across Requests and Revisions for Code RAG Serving"의 구현, 워크로드 생성기, 실험 스크립트, 결과 요약을 담고 있습니다.

| 항목 | 내용 |
|---|---|
| 수업 | 캡스톤디자인과 창업프로젝트A(02) |
| 팀원 | 신은서(2376142), 이재린(2371046), 서혜원(2466071) |
| 지도교수 | 심재형 교수님 |

## 개요

vLLM의 접두사 캐시(prefix caching)는 프롬프트 앞부분이 같을 때만 KV를 재사용합니다.
코드 RAG에서는 같은 파일이 요청마다 다른 위치에 들어가고, 수정된 파일에도 바뀌지 않은 부분이 대부분 남아 있습니다.
그래서 우리 워크로드에서 접두사 캐시로 재사용할 수 있는 토큰은 10% 미만이지만, 다른 위치에서 256토큰 이상 연속 구간으로 반복되는 토큰은 43~71%입니다.

ReCoSpan은 다음 순서로 동작합니다.

1. **기록.** 각 요청이 prefill 중 계산한 KV를 호스트 메모리의 미러(mirror)에 저장합니다.
2. **조회.** 새 요청의 프롬프트를 16토큰 창 해시로 미러와 대조해, 이전 요청의 임의 위치에서 시작하는 256토큰 이상 연속 구간을 찾습니다.
3. **회전·주입.** 찾은 구간의 키(K)는 새 위치에 맞게 RoPE 회전을 한 번 더 적용하고, 값(V)은 그대로 GPU KV 블록에 넣습니다. 재계산이나 보정은 하지 않습니다.
4. **나머지 prefill.** 스케줄러 패치가 주입한 구간을 건너뛰게 해서, 나머지 토큰만 계산합니다.
5. **순서 고정.** 프롬프트를 만들 때 검색된 파일을 경로 해시 순으로 정렬합니다. 두 요청이 공유하는 파일이 같은 상대 순서에 놓이므로, 재사용 구간의 앞 문맥이 기록 당시와 비슷하게 유지됩니다.

논문의 주요 결과는 다음과 같습니다.

- 3개 모델, 21개 조건에서 정상 상태 TTFT가 vLLM 접두사 캐시 대비 최대 47% 줄었고, 정답률 변화는 −4.5~+0.7%p였습니다.
- 통파일 m 조건에서 ReCoSpan의 정답률 손실은 0.5~2.8%p였고, 같은 서빙 환경에 다시 구현한 EPIC·CacheBlend는 6.8~32.0%p였습니다.
- 코드 버전이 바뀌는 동안 캐시를 유지하면 TTFT 감소가 유지되거나 커졌습니다(Llama 25.2% → 31.4%).

## 폴더 구성

```
recospan/            KV 커넥터 (vLLM KVConnectorBase_V1 구현)와 보조 모듈
patches/             vLLM 스케줄러 패치 (vLLM 커밋 050611a3d 기준, 66줄 추가)
scripts/             데이터 준비, 워크로드 생성, 서버 기동, 실험 체인, 집계
figures/             논문 그림·표 생성 스크립트와 산출물 (figures/out)
results/             논문 숫자의 근거가 되는 셀별 결과 요약
envs/                파이썬 환경별 패키지 목록
```

## 1. 설치

논문 실험 환경은 NVIDIA RTX 5090 2장(각 32 GiB, PCIe 5.0 x16), 호스트 메모리 128 GiB, 텐서 병렬 2입니다.
미러를 80만 토큰으로 두면 서빙 프로세스가 호스트 메모리를 Qwen3 기준 최대 83 GiB, Llama 기준 최대 102 GiB 사용했습니다.

모든 스크립트는 자기 위치에서 저장소 루트를 찾습니다(`RECOSPAN_ROOT`로 바꿀 수 있습니다).
루트 아래에 다음 폴더가 있어야 합니다.

| 경로 | 내용 |
|---|---|
| `deps/vllm/` | 커밋 `050611a3d`의 vLLM 소스에 `patches/vllm_scheduler.patch`를 적용한 것 |
| `envs/vllm/` | 서빙·클라이언트용 Python 3.12 환경 (vLLM editable 설치) |
| `envs/analysis/` | 워크로드 생성·채점·그림용 Python 3.12 환경 (pandas, matplotlib) |
| `envs/llamaindex/` | LlamaIndex 프롬프트 조립 전용 Python 3.13 환경 |
| `models/` | `Qwen3-Coder-30B-A3B-FP8`, `Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3` |
| `data/` | SWE-bench 입력, 저장소 클론, 생성된 워크로드 |

```bash
# vLLM + 스케줄러 패치
git clone https://github.com/vllm-project/vllm.git deps/vllm
git -C deps/vllm checkout 050611a3dd19271a3c729788ff69b3470ccfb238
git -C deps/vllm apply ../../patches/vllm_scheduler.patch

conda create -y -p envs/vllm python=3.12
envs/vllm/bin/pip install -e deps/vllm          # vLLM 빌드 (논문 실험은 torch 2.11)
envs/vllm/bin/pip install -r envs/requirements-vllm.txt

conda create -y -p envs/analysis python=3.12
envs/analysis/bin/pip install -r envs/requirements-analysis.txt

conda create -y -p envs/llamaindex python=3.13
envs/llamaindex/bin/pip install -r envs/requirements-llamaindex.txt

# 모델 (Hugging Face)
huggingface-cli download Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 --local-dir models/Qwen3-Coder-30B-A3B-FP8
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct      --local-dir models/Llama-3.1-8B-Instruct
huggingface-cli download mistralai/Mistral-7B-Instruct-v0.3    --local-dir models/Mistral-7B-Instruct-v0.3
```

RTX 5090에서는 FlashInfer JIT 컴파일에 최신 `nvcc`가 필요합니다(논문 실험은 CUDA 13.0).
vLLM 기동 중 FlashInfer가 "sm75" 관련 오류를 내면 `CUDA_HOME`을 해당 CUDA 경로로 지정하세요.

패치는 `vllm/v1/core/sched/scheduler.py` 한 파일만 고치고, `ASTKV_CLAIM=1`일 때만 동작합니다.
스케줄러에 커넥터 호출 두 개를 추가합니다.
`astkv_running_claim`은 prefill 중인 요청의 현재 위치에서 시작하는 구간을 계산 없이 건너뛰게 하고, `astkv_next_claim_start`는 다음 구간이 시작하는 곳에서 계산 청크를 끊습니다.

## 2. 실행

```bash
# 기준선 (vLLM + 접두사 캐시)
bash scripts/serve.sh off

# ReCoSpan (논문 기본 설정)
ASTKV_TIER=mirror ASTKV_MIRROR_CKEY=rot ASTKV_CKEY_MIN=256 ASTKV_MIRROR_DEDUP=1 \
ASTKV_MIRROR_TOK=800000 ASTKV_CLAIM=1 bash scripts/serve.sh off

ASTKV_MODEL=llama bash scripts/serve.sh off      # qwen(기본) | llama | mistral | 모델 경로
```

서버는 18000번 포트를 쓰고, 로그는 `$HOME/vllm_serve_check.log`에 남습니다.
커넥터는 `--kv-transfer-config '{"kv_connector":"AstkvClaimConnector","kv_connector_module_path":"recospan.claim_connector","kv_role":"kv_both"}'`로 등록됩니다.
클라이언트(`scripts/rag_serve_probe.py`)는 요청마다 새 세션 id를 `vllm_xargs`로 보냅니다. 미러는 세션이 아니라 내용으로 매칭합니다.

커넥터 설정은 환경변수로 합니다. 변수 이름의 `ASTKV_` 접두어는 프로젝트 초기 이름(AST-KV)에서 왔고, 기존 실험 스크립트·로그와 맞추기 위해 그대로 두었습니다.
커넥터에는 초기 설계 단계의 스위치(`ASTKV_TIER=ast`, `ASTKV_STREAM_GATE`, `ASTKV_NO_CUT` 등)도 남아 있습니다. 논문 실험에서는 쓰지 않았고, 기본값은 모두 꺼져 있습니다.

| 변수 | 논문 설정 | 의미 |
|---|---|---|
| `ASTKV_TIER=mirror` | 켬 | 요청 KV를 호스트 메모리 미러에 기록 (III-B절) |
| `ASTKV_MIRROR_CKEY=rot` | 켬 | 내용 해시 구간 조회 + 키 회전 (III-C절) |
| `ASTKV_CKEY_MIN` | 256 | 최소 구간 길이(토큰) |
| `ASTKV_CKEY_CAND` | 4 | 창 해시 하나당 후보 수 |
| `ASTKV_MIRROR_TOK` | 800000 | 미러 용량(토큰). 넘치면 가장 먼저 기록된 요청부터 요청 단위로 축출 |
| `ASTKV_MIRROR_DEDUP` | 1 (표 II는 0) | 이미 색인된 내용의 블록은 다시 기록하지 않음 (`DEDUP`) |
| `ASTKV_CLAIM=1` | 켬 | 스케줄러 패치를 통한 prefill 중간 주입 |
| `ASTKV_MIRROR_RECORD_ONLY=1` | — | 기록만 하고 주입은 하지 않음 (기록 비용 분석용) |
| `ASTKV_CKEY_TRIM` | 0 (표 III는 32/128) | 각 구간 끝에서 이만큼 재계산 (경계 재계산 비교용) |
| `ASTKV_CHUNK=1`, `ASTKV_RECOMP=1` | — | EPIC·CacheBlend 재구현용 청크 저장소와 재계산 구간 (IV-C절) |
| `ASTKV_SPANLOG=1`, `ASTKV_TIMING=1` | — | 조회·주입 계측. TTFT 측정 때는 켜지 말 것 |

결과 파일의 팔(arm) 이름은 다음과 같습니다.
`off`는 기준선이고 `x0`는 ReCoSpan입니다.
`lego0/16/32`는 EPIC LegoLink-k, `cb1k`는 1층 키 편차로 재계산 토큰을 고르는 CacheBlend, `cbdev`는 전체 층 평균 편차 변형입니다.
워크로드 이름의 `sortfin`은 순서 고정 판이고, `fin`은 순서 고정을 끈 비교 판입니다. `fin`에서 통파일은 무작위 순서, 스니펫은 BM25 점수 순서입니다.

## 3. 워크로드 (28개 시점, 1,019문항)

SWE-bench 이슈를 그 이슈가 올라온 해의 저장소 시점에 배정하고, 단일 파일 정답 패치가 그 시점에 적용되는 이슈만 남겼습니다.
그 결과 8개 Python 저장소의 28개 시점에서 파일 단위 버그 위치 찾기 문항 1,019개가 나옵니다.

```bash
bash scripts/prepare_data.sh                                   # SWE-bench parquet, Lite id, 저장소 8개 클론
envs/analysis/bin/python scripts/gen_yearsnap_workload.py      # 통파일 s/m/l, sortfin + fin
envs/analysis/bin/python scripts/gen_yearsnap_snippet.py       # BM25 함수·클래스 스니펫
envs/llamaindex/bin/python scripts/gen_yearsnap_li.py          # LlamaIndex 1,024토큰 청크
envs/analysis/bin/python scripts/gen_yearsnap_closed.py        # 문맥 없는 판 (외움 확인용)
```

28개 시점과 시점별 이슈 목록은 `results/yearsnap/best.json`에 고정되어 있습니다.
처음부터 다시 고르려면 `scripts/count_yearsnap.py`와 `scripts/yearsnap_month.py`를 실행합니다.
생성된 프롬프트는 `data/traces/`(약 2.5 GB)에, 정답 키는 `results/judge/`에 저장됩니다.
`results/judge/vercls_ys.json`은 이슈마다 정답 패치가 그 시점에 그대로 적용되는지를 기록한 파일이며, `scripts/score_git.py`가 읽습니다.
`scripts/check_yearsnap_workload.py`는 생성된 워크로드의 오염 여부를 점검합니다.

## 4. 논문 결과 재현

GPU 실험 체인은 팔마다 서버를 새로 띄우고 결과를 `results/`에 씁니다.
TTFT는 동시 요청 4개, 출력 1토큰, 3회 반복으로 잽니다.
정답률은 순차 실행, greedy 디코딩, 출력 최대 1,536토큰으로 잽니다.
이 조건은 `scripts/lib_ys_chain.sh`에 고정되어 있고, 셀이 끝날 때마다 결과 파일에서 다시 확인합니다.
논문 실험에서는 TTFT와 정답률을 서로 다른 서버에서 쟀습니다. 서로 비교할 TTFT 팔은 모두 같은 서버에서 재야 합니다.

| 논문 항목 | 실행 (GPU) | 집계·그림 (CPU) |
|---|---|---|
| 그림 1(a) 접두사 몫 vs 구간 몫 | — | `bash figures/run_pfx_share_1024.sh` (커넥터 매칭 로직을 오프라인으로 재현) |
| 그림 1(b) 코드 변경 시 재사용 단위 | — | `envs/vllm/bin/python scripts/xver_reuse.py m` |
| 표 I, IV-B절 | `scripts/chain_ys_m_1002.sh`, `chain_ys_sl_1006.sh`, `chain_ys_var_1006.sh`, `chain_ys_mistral_1006.sh` | `scripts/score_git.py`(체인이 셀마다 호출), `figures/table1_main.py` |
| 외움 확인 | `scripts/chain_ys_closed_1002.sh` | — |
| 그림 3 재시작 직후 | 표 I 실행의 요청별 TTFT (`results/rag_ttft_tt*`) | `figures/fig3_fresh_start.py` |
| 그림 4, IV-C절 | `XP_MEASURE=speed\|quality XP_MODEL=... bash scripts/chain_prior_ys_1019.sh` | `scripts/build_cb_recomp.py`(CacheBlend 오프라인 선택), `scripts/agg_prior_ys.py`, `figures/fig4_prior.py` |
| 표 II, IV-D절 | `XC_DEDUP=0 XC_TAG=_prior XC_ARMS="off x0 lego0 lego16 lego32 cb1k cbdev" bash scripts/chain_xver_carry_1016.sh`, 정답률은 `chain_xver_carry_quality_1016.sh`(`XQ_*`), 재시작 `DEDUP=0` 기준은 `FD_MEASURE=... chain_fresh_dd0_1024.sh` | `scripts/agg_xver_carry_arms.py`, `agg_xver_carry_quality_arms.py`, `figures/table2_carry.py` |
| 기록 비용 (IV-E절) | `scripts/chain_qwen_s_costsplit_1014.sh`, `chain_costsplit_all_1014.sh` | `scripts/agg_qwen_s_costsplit.py` |
| 조회·주입 시간 (IV-E절) | `scripts/chain_spanlog_1112.sh` | `scripts/agg_spanlog_1112.py`, `agg_dedup_spans_1115.py` |
| 구간 일치·후보 수 (III-C절) | — | `bash figures/run_span_stats_1112.sh` |
| 표 III, 순서 고정 (IV-E절) | `TR_MEASURE=speed\|quality bash scripts/chain_trim2x2_1104.sh`, 순서 고정 끈 판은 `chain_ys_llama_off_srv2_1008.sh`, `chain_ys_qwen_off_srv2_1025.sh` | `scripts/agg_trim2x2_acc_1105.py` |
| 그림·표 전체 | — | `bash figures/make_all.sh` → `figures/out/` |

집계 스크립트가 쓰는 정의는 다음과 같습니다.

- **정상 상태 TTFT 변화.** 시점마다 요청 후반 절반의 평균 TTFT를 off와 비교하고(`run_ttft_ab.sh`), 3회 반복의 평균을 냅니다. 표의 값은 시점별 값의 단순 평균입니다. 전체 요청 평균도 함께 보고합니다.
- **정답률.** 응답의 마지막 `FINAL:` 줄의 경로가 정답 파일 경로와 같으면 정답입니다. 문항마다 같은 실행의 off 결과와 짝지어 양측 부호 검정(유의수준 0.05)을 합니다(`figures/common.py`, `scripts/score_git.py`).
- **재사용률(표 II).** 캐시에서 주입된 토큰을 프롬프트 토큰으로 나눈 값이며, 14개 셀을 토큰 가중으로 합칩니다. ReCoSpan 주입 카운터는 기본적으로 50건마다 로그에 남기 때문에, 셀마다 최대 49건이 덜 세어질 수 있습니다. 선행 방법 체인은 `ASTKV_FILL_LOG_EVERY=1`로 정확히 셉니다.

## 5. 포함된 결과

`results/`에는 논문 표·그림을 계산한 요약 파일이 들어 있습니다.

- `results/ttft_<모델>_ys_<시점>_<조립><크기>[sort]_c<동시수>/summary.json`: 셀별 TTFT(off와 ReCoSpan, 반복별), 주입 토큰, 재사용률
- `results/score_git/<모델>_ys_*.json`: 정답률 셀별 문항 단위 채점 결과
- `results/yearsnap/`: 시점 정의(`best.json`), 생성 요약, `figures/`가 읽는 파생 JSON(`warmup_curve_1024.json`, `acc_allq_*.json`, `ttft_abs_1027.json`, `xver_reuse_m*.json` 등)
- `results/trim2x2_1104/`, `fresh_dd0_1024/`, `spanlog_1112/`, `costsplit_1014/`: 표 III, 재시작 `DEDUP=0` 기준, 조회·주입 시간, 기록 비용 요약
- `figures/out/`: 논문에 들어간 CSV, LaTeX, PDF

요청별 원시 출력(`results/rag_ttft_*`, `results/rag_text_*`, 서버 로그)과 생성된 프롬프트는 용량 때문에 넣지 않았습니다. 실험 체인을 다시 실행하면 만들어집니다.
`results/yearsnap/`의 파생 JSON 일부는 이 저장소에 없는 일회성 스크립트로 만들었기 때문에 데이터로만 넣었습니다.
해당 파일은 `warmup_curve_1024.json`, `ttft_half_vs_full_1024.json`, `acc_allq_1024.json`, `xver_reuse_m_thr.json`, `reuse_vs_ttft_points_1024.json`, 그리고 `*_1106.json`, `*_1113.json`, `summary_speed_1025.json` 요약입니다.

## 6. 참고

- 코드 주석과 로그 메시지는 대부분 한국어입니다.
- 스크립트 이름 끝의 `_MMDD`는 실험 날짜이고, 주석의 날짜는 내부 기록을 가리킵니다. 동작에는 영향이 없습니다.
- `scripts/rag_serve_probe.py`에는 초기 실험의 재계산 신호(`RECOMP_SIG`) 기능이 남아 있습니다. 이 기능에는 이 저장소에 없는 모듈이 필요하지만, 논문 실험에서는 쓰지 않았고 기본값(`off`)에서는 불러오지 않습니다.
- 원래 실험은 비활성화된 초기 계측 코드가 함께 들어 있는 vLLM 소스에서 돌렸습니다. 이 저장소에는 논문 설정이 실제로 쓰는 스케줄러 패치만 넣었습니다.

## 라이선스

Apache License 2.0 (`LICENSE` 참고). `patches/vllm_scheduler.patch`는 Apache 2.0 라이선스인 vLLM을 수정한 것입니다.
SWE-bench와 모델 가중치는 각각의 라이선스를 따릅니다.
