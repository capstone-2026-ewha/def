"""rag_serve_probe.py — P4: 코드-RAG 워크로드 서빙 측정 (요청 순차, max_tokens=1).

각 요청 = 콜드(새 session_id). 소스는 이전 요청들의 미러 — ck-rot arm 만
위치-이동 겹침(39.8%)을 잡는다. 앞 요청들은 소스가 없어 이득 0 이므로
후반 절반 평균을 주지표로 본다.

사용: envs/vllm/bin/python scripts/rag_serve_probe.py <라벨> <workload.jsonl>
"""
import os, sys, json, time
ROOT = os.environ.get('ASTKV_ROOT') or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import openai
from recospan.fingerprint_map_encode import encode_fingerprint_map

LABEL, WL = sys.argv[1], sys.argv[2]
CONC = int(sys.argv[3]) if len(sys.argv) > 3 else 1

# T30 선별 재계산 신호 (기본 off = 기존 동작). 서버는 ASTKV_RECOMP=1 이어야 한다.
#   RECOMP_SIG = off | uniform | ast | oracle,  RECOMP_X = 목표 재계산 비율
SIG = os.environ.get('RECOMP_SIG', 'off')
SIG_X = float(os.environ.get('RECOMP_X', '0'))
SIG_W = int(os.environ.get('RECOMP_W', '16'))
ORACLE_PATH = os.environ.get('RECOMP_ORACLE',
                             os.path.join(ROOT, 'results/t29_devmap/deviation.json'))
# 마스킹 신호(front_m/unif_m)가 쓸 주입 구간. 실서빙에서는 커넥터가 자기 claim 을
# 알고 있으므로 이 파일은 그 정보의 오프라인 대체물이다.
SPANS_PATH = os.environ.get('RECOMP_SPANS',
                            os.path.join(ROOT, 'results/t29_devmap/matches.json'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from model_select import resolve_model
MODEL = resolve_model(ROOT)        # ASTKV_MODEL (qwen|mistral|llama|경로). serve.sh 와 같은 출처
cli = openai.OpenAI(api_key='dummy', base_url='http://localhost:18000/v1', timeout=600)
# 서버가 다른 모델을 서빙 중이면 여기서 멈춘다 — 요청마다 404 를 삼키며 "결과 없음" 으로
# 끝나는 것보다 낫다.
_served = [m.id for m in cli.models.list().data]
if MODEL not in _served:
    sys.exit(f'❌ 서버 모델 불일치: 요청 {MODEL} / 서빙 {_served}')
print(f'모델 {MODEL}')

reqs = [json.loads(l) for l in open(WL)]

# ---- 재계산 구간 사전 계산 (요청당 1회, 서빙 루프 밖) ----------------------
RECOMP_IV = {}
if SIG != 'off' and SIG_X > 0:
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import recomp_signal as RS
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    _parser = _af = None
    if SIG == 'ast':
        import astkv_fingerprint as _af
        _af.init_tokenizer(MODEL)
        import tree_sitter_python as _tsp
        from tree_sitter import Language, Parser
        _parser = Parser(Language(_tsp.language()))
    _oracle = RS.load_oracle(ORACLE_PATH) if SIG == 'oracle' else {}
    _spans = {}
    if SIG in ('front_m', 'unif_m'):
        for _sp in json.load(open(SPANS_PATH))['spans']:
            _spans.setdefault(_sp['dst_sess'], []).append(
                (_sp['dst_pos'], _sp['dst_pos'] + _sp['n']))
    _cov, _warn = [], 0
    for r in reqs:
        ids = _tok.apply_chat_template(r['msgs'], tokenize=True,
                                       add_generation_prompt=True,
                                       return_dict=False)
        text = (_tok.apply_chat_template(r['msgs'], tokenize=False,
                                         add_generation_prompt=True)
                if SIG == 'ast' else None)
        iv, cv, warn = RS.build_checked(
            SIG, SIG_X, n_tok=len(ids), text=text, tok=_tok,
            parser=_parser, af=_af, w=SIG_W,
            dev_by_pos=_oracle.get(f'rag{r["i"]}', {}),
            spans=sorted(_spans.get(f'rag{r["i"]}', [])))
        RECOMP_IV[r['i']] = iv
        _cov.append(cv)
        _warn += bool(warn)
    print(f'[신호 {SIG}] 목표 x={SIG_X:.3f}  실제 커버리지 평균 '
          f'{sum(_cov)/len(_cov):.3f}  구간/요청 '
          f'{sum(len(v) for v in RECOMP_IV.values())/len(RECOMP_IV):.1f}  '
          f'목표이탈 {_warn}/{len(reqs)}건', flush=True)

MT = int(os.environ.get('PROBE_MAX_TOKENS', '1'))
texts = {}
tpot = {}   # i -> (ttft, e2e, n_gen)  — MT>1 스트리밍 모드에서만
# 09-10 로짓 여유. PROBE_LOGPROBS=k (k≥2) 면 스트리밍 경로에서 생성 토큰마다 상위 k 로그확률을 받아
# [토큰, 1위 lp, 2위 lp] 를 남긴다 (results/rag_lp_<LABEL>.json). 샘플링에는 영향 없음(temperature 0 그대로).
LP = int(os.environ.get('PROBE_LOGPROBS', '0'))
lps = {}

# 09-09 처방 검증 — 길이 게이트. POLICY_LMIN 이 있으면 프롬프트 토큰 수 < LMIN 인 요청은 astkv_reuse=0 을 보낸다.
# 커넥터(_mir_claimable)가 그 요청의 claim 을 0 으로 막는다. 기록은 그대로라 뒤 요청의 소스로는 쓰인다.
_POL_LMIN = int(os.environ.get('POLICY_LMIN', '0'))
POLICY_FLAG = {}
if _POL_LMIN:
    # 스레드 풀 시작 전에 모듈 수준에서 한 번 계산 (스레드 안 lazy import 는 transformers 부분 초기화로 죽는다 — 09-09 실제 발생)
    from transformers import AutoTokenizer as _PolTok
    _ptok = _PolTok.from_pretrained(MODEL, trust_remote_code=True)
    for _r in reqs:
        _n = len(_ptok.apply_chat_template(_r['msgs'], tokenize=True, add_generation_prompt=True, return_dict=False))
        POLICY_FLAG[_r['i']] = 1 if _n >= _POL_LMIN else 0
    print(f'[정책 길이 게이트] L>={_POL_LMIN}: 켬 {sum(POLICY_FLAG.values())}/{len(POLICY_FLAG)} 요청', flush=True)

# ---- 10-17 청크 저장소 클라이언트 (선행 방법 EPIC·CacheBlend 팔) ---------------------------
#   PROBE_CHUNK=1 이면 서버는 ASTKV_CHUNK=1 이어야 한다. 프롬프트의 파일 블록(### FILE: ... ```)을
#   **최종 프롬프트 토큰 그대로** 잘라 청크로 삼는다(따로 토큰화하지 않으므로 경계 불일치 없음).
#   청크 번호 = 토큰열 해시 → 같은 파일·같은 버전이면 같은 청크(재사용), 한 글자라도 바뀌면 새 청크.
#   처음 보는 청크는 링크 요청 직전에 compile 요청(/v1/completions, 토큰 입력, max_tokens=1)으로
#   따로 계산해 저장한다(지연 방식). compile 프롬프트 = [시작토큰] (+ PROBE_CHUNK_DUMMY 개 더) + 청크.
#     PROBE_CHUNK_DUMMY=3 → LegoLink-0 (BOS 3개를 더 붙여 계산하고 앞 4개의 KV 는 저장하지 않음).
#   PROBE_FRONT_K=k → 각 청크 앞 k 토큰을 재계산 구간으로(LegoLink-k). 서버 ASTKV_RECOMP=1 필요.
#   compile 시간은 그 요청의 TTFT 에 더해 기록하고(지연 방식이라 첫 요청의 임계 경로), 따로도 저장한다.
CHUNK = os.environ.get('PROBE_CHUNK', '0') == '1'
CHUNK_DUMMY = int(os.environ.get('PROBE_CHUNK_DUMMY', '0'))
FRONT_K = int(os.environ.get('PROBE_FRONT_K', '0'))
# CacheBlend 오프라인: (1) PROBE_CHUNK_DEV=1 → get 대신 dev 를 보내 주입 없이 계산하고 서버가 층별 K 편차를 저장
#   (서버 ASTKV_CHUNK_DEV_DIR 필요). (2) 측정 때는 PROBE_RECOMP_FILE=<json {요청번호: [[a,b],...]}> 로
#   scripts/build_cb_recomp.py 가 만든 재계산 구간을 그대로 쓴다(서버 ASTKV_RECOMP=1).
CHUNK_DEV = os.environ.get('PROBE_CHUNK_DEV', '0') == '1'
# 10-17 시점 이어 재기(②-b): 서버의 청크 저장소는 시점을 넘어 유지되는데 프로브는 시점마다 새 프로세스다.
#   PROBE_CHUNK_STATE=<파일> 이면 이미 compile 한 청크 번호를 이 파일에서 읽고, 새로 compile 하면 덧붙인다.
#   없으면 앞 시점에서 저장한 청크를 다시 compile 해 선행 방법에 계산 비용을 부당하게 물린다.
CHUNK_STATE = os.environ.get('PROBE_CHUNK_STATE', '')
# 10-18 검증 팔: PROBE_CHUNK_CTX=1 이면 청크를 따로 계산하지 않고 **그 요청의 실제 앞부분 전체 + 청크**로 compile 한다.
#   주입 KV 가 off 가 계산하는 KV 와 같아야 하므로(위치 차 0) 정답률이 off 와 거의 같아야 정상 →
#   청크 저장소의 저장·주입·여러 구간 잇기가 맞다는 검증. 청크 번호 = 앞부분 포함 토큰열 해시(요청마다 다름).
CHUNK_CTX = os.environ.get('PROBE_CHUNK_CTX', '0') == '1'
RECOMP_FILE = os.environ.get('PROBE_RECOMP_FILE', '')
CHUNK_GET = {}          # i -> "cid:dst:n;..."
CHUNK_OF = {}           # i -> [(cid, ids)]
_chk_done = {}          # cid -> threading.Event (compile 끝)
compile_s = {}          # i -> 이 요청이 기다린 compile 시간(초)
if CHUNK:
    import re as _re, hashlib as _hl, threading as _th
    from transformers import AutoTokenizer as _CTok
    _ctok = _CTok.from_pretrained(MODEL, trust_remote_code=True)
    _BLK = _re.compile(r'### FILE: \S+\n```python\n.*?\n```\n\n', _re.S)
    _bos = [] if _ctok.bos_token_id is None else [_ctok.bos_token_id]
    _dummy_id = _ctok.bos_token_id if _ctok.bos_token_id is not None else _ctok.eos_token_id
    _CPREF = _bos + [_dummy_id] * CHUNK_DUMMY
    _clock = _th.Lock()
    _bad = 0
    for r in reqs:
        text = _ctok.apply_chat_template(r['msgs'], tokenize=False, add_generation_prompt=True)
        ids = _ctok.apply_chat_template(r['msgs'], tokenize=True, add_generation_prompt=True, return_dict=False)
        enc = _ctok(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(enc['input_ids']) != list(ids):
            _bad += 1                       # 글자→토큰 대응을 못 믿는 요청은 청크를 안 쓴다(그냥 계산)
            CHUNK_GET[r['i']] = ''; CHUNK_OF[r['i']] = []; continue
        offs = enc['offset_mapping']
        gets, chs, iv = [], [], []
        for mt in _BLK.finditer(text):
            c0, c1 = mt.start(), mt.end()
            ta = next((t for t, (a, b) in enumerate(offs) if a >= c0), None)
            if ta is None:
                continue
            tb = ta
            while tb < len(offs) and offs[tb][1] <= c1:
                tb += 1
            if tb - ta < 16:
                continue
            cids = ids[ta:tb]
            if CHUNK_CTX:
                cid = _hl.sha1(str(ids[:tb]).encode()).hexdigest()[:20]
                gets.append(f'{cid}:{ta}:{tb - ta}'); chs.append((cid, (ta, ids[:tb])))
            else:
                cid = _hl.sha1(str(cids).encode()).hexdigest()[:20]
                gets.append(f'{cid}:{ta}:{tb - ta}'); chs.append((cid, cids))
            if FRONT_K:
                iv.append((ta, min(tb, ta + FRONT_K)))
        CHUNK_GET[r['i']] = ';'.join(gets); CHUNK_OF[r['i']] = chs
        if FRONT_K:
            RECOMP_IV[r['i']] = sorted(iv)
    if RECOMP_FILE:
        _rf = json.load(open(RECOMP_FILE))
        for r in reqs:
            if str(r['i']) in _rf:
                RECOMP_IV[r['i']] = sorted((int(a), int(b)) for a, b in _rf[str(r['i'])])
        print(f'[청크] 재계산 구간 파일 {os.path.basename(RECOMP_FILE)}: {sum(1 for r in reqs if r["i"] in RECOMP_IV)}/{len(reqs)} 요청', flush=True)
    _nch = sum(len(v) for v in CHUNK_OF.values())
    print(f'[청크] 요청 {len(reqs)}  파일 청크 {_nch} (서로 다른 {len({c for v in CHUNK_OF.values() for c, _ in v})})  '
          f'접두 {len(_CPREF)}토큰  앞k재계산 {FRONT_K}  토큰대응 실패 {_bad}', flush=True)

    _state_lock = _th.Lock()
    if CHUNK_STATE and os.path.exists(CHUNK_STATE):
        for _l in open(CHUNK_STATE):
            _c = _l.strip()
            if _c:
                _e = _th.Event(); _e.set(); _chk_done[_c] = _e
    print(f'[청크] 이어 받은 compile 기록 {len(_chk_done)}개' + (f' ({os.path.basename(CHUNK_STATE)})' if CHUNK_STATE else ''), flush=True)

    def _compile(cid, cids):
        """청크 하나를 따로 계산해 서버 청크 저장소에 넣는다. 반환 걸린 시간."""
        t0 = time.time()
        if CHUNK_CTX:                      # (ta, 앞부분 포함 토큰열): 위치 그대로 [ta, len) 를 저장
            ta, full = cids
            cli.completions.create(model=MODEL, prompt=list(full), max_tokens=1, temperature=0,
                                   extra_body={"vllm_xargs": {"astkv_chunk_put": f'{cid}:{ta}:{len(full)}'}})
            return time.time() - t0
        a = len(_CPREF)
        cli.completions.create(model=MODEL, prompt=_CPREF + list(cids), max_tokens=1, temperature=0,
                               extra_body={"vllm_xargs": {"astkv_chunk_put": f'{cid}:{a}:{a + len(cids)}'}})
        return time.time() - t0

    def _ensure_chunks(i):
        """링크 요청 i 가 쓰는 청크 중 아직 없는 것을 compile. 다른 스레드가 compile 중이면 기다린다."""
        t0 = time.time()
        for cid, cids in CHUNK_OF.get(i, ()):
            with _clock:
                ev = _chk_done.get(cid)
                mine = ev is None
                if mine:
                    ev = _chk_done[cid] = _th.Event()
            if mine:
                try:
                    _compile(cid, cids)
                    if CHUNK_STATE:
                        with _state_lock:
                            with open(CHUNK_STATE, 'a') as _f:
                                _f.write(cid + '\n')
                finally:
                    ev.set()
            else:
                ev.wait()
        compile_s[i] = time.time() - t0


def one(r):
    x = encode_fingerprint_map([], session_id=f'rag{r["i"]}_{LABEL}',
                               recomp=RECOMP_IV.get(r['i']))
    tc = 0.0
    if CHUNK:
        _ensure_chunks(r['i'])
        tc = compile_s.get(r['i'], 0.0)
        if CHUNK_GET.get(r['i']):
            x['astkv_chunk_dev' if CHUNK_DEV else 'astkv_chunk_get'] = CHUNK_GET[r['i']]
    if _POL_LMIN:
        x['astkv_reuse'] = POLICY_FLAG.get(r['i'], 1)
    t0 = time.time()
    if MT > 1:
        # 스트리밍: 첫 토큰 시각(TTFT)과 생성 토큰 수를 직접 잰다 → TPOT.
        _lpkw = dict(logprobs=True, top_logprobs=LP) if LP >= 2 else {}
        stream = cli.chat.completions.create(
            model=MODEL, messages=r['msgs'], max_tokens=MT, temperature=0,
            stream=True, extra_body={"vllm_xargs": x}, **_lpkw)
        ttft = None; ntok = 0; buf = []; lpbuf = []
        for ch in stream:
            if not ch.choices:
                continue
            if LP >= 2 and ch.choices[0].logprobs and ch.choices[0].logprobs.content:
                for it in ch.choices[0].logprobs.content:
                    tops = sorted((t.logprob for t in (it.top_logprobs or [])), reverse=True)
                    lpbuf.append([it.token, it.logprob, tops[1] if len(tops) > 1 else None])
            d = ch.choices[0].delta
            piece = getattr(d, 'content', None)
            if piece:
                if ttft is None:
                    ttft = time.time() - t0
                ntok += 1
                buf.append(piece)
        e2e = time.time() - t0
        texts[r['i']] = ''.join(buf)
        tpot[r['i']] = (ttft if ttft is not None else e2e, e2e, ntok)
        if LP >= 2:
            lps[r['i']] = lpbuf
        return r['i'], e2e + tc
    resp = cli.chat.completions.create(model=MODEL, messages=r['msgs'],
                                       max_tokens=MT, temperature=0,
                                       extra_body={"vllm_xargs": x})
    return r['i'], time.time() - t0 + tc

out = [0.0] * len(reqs)
if CONC <= 1:
    for r in reqs:
        i, dt = one(r)
        out[i] = dt
        if (i + 1) % 20 == 0:
            print(f'  {i+1}/{len(reqs)}  누적 {sum(out):.1f}s', flush=True)
else:
    # 동시 CONC — 실제 RAG 서버 조건. 라운드 비용이 배칭에 흡수되는지 본다.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(CONC) as ex:
        for i, dt in ex.map(one, reqs):
            out[i] = dt

n = len(out)
h = n // 2
print(f'\n[{LABEL}] 전체 합 {sum(out):7.2f}s  평균 {sum(out)/n:5.3f}s')
print(f'[{LABEL}] 후반 {n-h}개 합 {sum(out[h:]):7.2f}s  평균 {sum(out[h:])/(n-h):5.3f}s  ← 주지표')
json.dump(out, open(os.path.join(ROOT, f'results/rag_ttft_{LABEL}.json'), 'w'))
if CHUNK:   # compile 시간 (TTFT 에 이미 포함). 준비 비용 표용으로 따로 남긴다
    json.dump(compile_s, open(os.path.join(ROOT, f'results/rag_compile_{LABEL}.json'), 'w'))
    _cs = [compile_s.get(i, 0.0) for i in range(n)]
    print(f'[{LABEL}] compile 합 {sum(_cs):7.2f}s  (TTFT 에 포함)  후반 compile 합 {sum(_cs[h:]):7.2f}s')
if texts:
    json.dump(texts, open(os.path.join(ROOT, f'results/rag_text_{LABEL}.json'), 'w'),
              ensure_ascii=False)
if lps:
    json.dump(lps, open(os.path.join(ROOT, f'results/rag_lp_{LABEL}.json'), 'w'), ensure_ascii=False)
    _m = [a - b for v in lps.values() for _, a, b in v if b is not None]
    if _m:
        _m.sort()
        print(f'[{LABEL}] 로짓 여유(1위−2위 logprob) 토큰 {len(_m)}개  중앙값 {_m[len(_m)//2]:.3f}  '
              f'<0.5 비율 {sum(1 for z in _m if z < 0.5)/len(_m)*100:.1f}%')
if tpot:
    json.dump(tpot, open(os.path.join(ROOT, f'results/rag_tpot_{LABEL}.json'), 'w'))
    # TPOT = (e2e-ttft)/(n_gen-1), n_gen>=2 인 요청만
    vals = [(e-t)/(k-1) for (t, e, k) in tpot.values() if k >= 2]
    if vals:
        vals.sort(); import statistics as _st
        print(f'[{LABEL}] TPOT 중앙값 {_st.median(vals)*1000:.1f} ms/tok '
              f'(n={len(vals)}, 생성토큰 평균 {sum(k for _,_,k in tpot.values())/len(tpot):.0f})')
