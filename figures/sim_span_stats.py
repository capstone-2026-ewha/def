"""sim_span_stats.py (11-12) — claim_sim_c.py 에 구간 길이·라운드·해시 충돌 계측을 더한 사본.
원본: claim_sim.py — 커넥터 스케줄러 로직의 오프라인 시뮬레이터 (GPU 불필요).

rag 워크로드를 순차로 흘리며 각 요청에서 [claim run | 컷 | 계산] 루프를 재현해
claim 가능 총량을 잰다. 서빙 실측(7.7%)과 진단 상한(40.9%)의 격차를 귀속한다.

사용: envs/vllm/bin/python scripts/claim_sim.py <workload.jsonl> [CKEY_MIN=256]
"""
import os, sys, json, time
ROOT = os.environ.get('ASTKV_ROOT') or os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'deps/vllm'))
os.environ['ASTKV_TIER'] = 'mirror'
os.environ['ASTKV_MIRROR_CKEY'] = 'rot'
os.environ.setdefault('ASTKV_CKEY_MIN', sys.argv[2] if len(sys.argv) > 2 else '256')
os.environ['ASTKV_MIRROR_TOK'] = os.environ.get('SIM_MIRROR_TOK','800000'); os.environ.setdefault('ASTKV_MIRROR_DEDUP','1')

from transformers import AutoTokenizer
from recospan.claim_connector import AstkvClaimConnector, CKEY_MIN
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

WL = sys.argv[1]
MODEL = os.path.join(ROOT, os.environ.get('SIM_MODEL','models/Qwen3-Coder-30B-A3B-FP8'))
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

class VC:
    class cache_config: block_size = 16
    class kv_transfer_config: pass

class Req:
    def __init__(self, rid, ids, sid):
        self.request_id = rid
        self.all_token_ids = list(ids)
        self.num_prompt_tokens = len(ids)
        class SP: extra_args = {"astkv_session_id": sid}
        self.sampling_params = SP()

class NewR:
    def __init__(self, rid, off, nb):
        self.req_id, self.num_computed_tokens, self.block_ids = rid, off, (nb,)

class CR:
    req_ids = []; num_computed_tokens = []; new_block_ids = []; resumed_req_ids = set()

class Out:
    def __init__(self, new, nst):
        self.scheduled_new_reqs = new
        self.scheduled_cached_reqs = CR()
        self.num_scheduled_tokens = nst

c = AstkvClaimConnector(VC(), KVConnectorRole.SCHEDULER, None)
reqs = [json.loads(l) for l in open(WL)]
prev_ids = []
sess_ids = {}
STAT = dict(span_lens=[], per_req=[], collision_spans=0, collision_tokens=0, src_unaligned=0)
t0 = time.time()
tot_claim = tot_tok = tot_pfx = 0
rounds_all = fail_ext = 0
for r in reqs:
    ids = tok.apply_chat_template(r['msgs'], tokenize=True,
                                  add_generation_prompt=True, return_dict=False)
    req = Req(f'r{r["i"]}', ids, f'rag{r["i"]}')
    c._sess_of[req.request_id] = c._sess_key(req)
    c._req[req.request_id] = req
    n_tok = len(ids)
    # vLLM prefix cache 모사: 이전 요청과의 최장 공통 접두(16-블록 단위)
    pfx = 0
    if os.environ.get('SIM_PREFIX'):
        best = 0
        cand = prev_ids
        W = int(os.environ.get('SIM_PREFIX_WIN', '0'))
        if W: cand = prev_ids[-W:]
        BUD = int(os.environ.get('SIM_PREFIX_BUDGET', '0'))
        if BUD:
            acc, cand = 0, []
            for prev in reversed(prev_ids):
                acc += len(prev)
                if acc > BUD: break
                cand.append(prev)
        for prev in cand:
            m = 0
            L = min(len(prev), n_tok)
            while m < L and prev[m] == ids[m]:
                m += 1
            best = max(best, m)
        pfx = (best // 16) * 16
    prev_ids.append(ids)
    pos, claimed, rounds = pfx, 0, 0
    spans_req, chunks_req = [], 0          # 11-12 계측: 구간 길이, 계산 청크 수
    sess_ids[c._sess_of[req.request_id]] = ids
    while pos < n_tok - 1:
        rounds += 1
        n = c._mir_claimable(req, pos, stage=True)
        if n > 0:
            p0, n0, sp = c._staged[req.request_id]
            kind, sk, spos, sn = sp[0]
            assert p0 == pos and n0 == n and sn == n
            src_ids = sess_ids[sk]
            bad = sum(1 for i in range(n) if src_ids[spos + i] != ids[pos + i])   # 해시만 같고 토큰이 다른 수
            if bad:
                STAT['collision_spans'] += 1; STAT['collision_tokens'] += bad
            spans_req.append(n); STAT['span_lens'].append(n)
            STAT['src_unaligned'] += (spos % 16 != 0)
            claimed += n
            pos += n
            continue
        limit = min(8192, n_tok - 1 - pos)
        cut = c.astkv_next_claim_start(req, pos, limit)
        pos += cut if cut else limit
        chunks_req += 1
        if rounds > 4000:
            break
    STAT['per_req'].append(dict(n_tok=n_tok, pfx=pfx, claimed=claimed, spans=len(spans_req), chunks=chunks_req,
                                rounds=rounds, off_chunks=-(-(n_tok - pfx) // 8192)))
    tot_claim += claimed
    tot_tok += n_tok
    tot_pfx += pfx
    rounds_all += rounds
    if os.environ.get('SIM_VERBOSE'):
        print(f'  req{r["i"]}: claim {claimed:,}/{n_tok:,} 라운드 {rounds}', flush=True)
    # 기록: 청크 전체를 한 번에 흘림 (미러/인덱스 갱신)
    meta = c.build_connector_meta(
        Out([NewR(req.request_id, 0, list(range((n_tok // 16) + 2)))],
            {req.request_id: n_tok}))
    if (r['i'] + 1) % 20 == 0:
        print(f'  {r["i"]+1}/{len(reqs)}  claim 누적 {tot_claim:,}/{tot_tok:,} '
              f'({tot_claim/tot_tok*100:.1f}%)  라운드 {rounds_all}', flush=True)

print(f'\n[SIM CKEY_MIN={CKEY_MIN}] pfx {tot_pfx:,} claim {tot_claim:,}/{tot_tok:,} tok '
      f'= {tot_claim/tot_tok*100:.1f}%   요청당 라운드 {rounds_all/len(reqs):.1f}')
print(f'소요 {time.time()-t0:.0f}s')

out = os.environ.get('SIM_OUT')
if out:
    STAT.update(workload=os.path.basename(WL), ckey_min=CKEY_MIN, cand=int(os.environ.get('ASTKV_CKEY_CAND', '4')),
                prefix=bool(os.environ.get('SIM_PREFIX')), tot_tok=tot_tok, tot_pfx=tot_pfx, tot_claim=tot_claim)
    json.dump(STAT, open(out, 'w'))
