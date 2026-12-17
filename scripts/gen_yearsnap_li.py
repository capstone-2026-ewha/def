"""gen_yearsnap_li.py — 연도별 시점 워크로드의 LlamaIndex 판 (10-06, 국외 트랙).

왜: 국내 트랙(git 판)에서 "실제 RAG 프레임워크에서도 같은 방향"을 보이던 LlamaIndex 행을 새 워크로드에도 만든다.
규칙은 git 판 LlamaIndex 조립(gen_llamaindex_variants.py A)과 같다.
  - 문서: 그 시점 커밋의 .py 파일(fix3 규칙), SentenceSplitter 기본(청크 1024 / 겹침 200)
  - 검색기: LlamaIndex BM25Retriever, top-K = s/m/l 13/25/50, RetrieverQueryEngine(compact)가 만든 프롬프트를 그대로 기록
  - 정답 파일을 강제로 넣지 않는다(검색 성공 여부는 meta)
다른 점: 정답·이슈는 전체 SWE-bench, 질문 끝 문장은 FINAL 형식, 요청 집합·순서는 같은 시점·같은 문맥의 통파일 판과 1:1.
판 두 개: 점수순(LlamaIndex 기본) = rag_li_ys_<이름>_li<c>fin, 정렬(file_path 해시 순, 순서 고정) = ..._li<c>sortfin
사용: envs/llamaindex/bin/python scripts/gen_yearsnap_li.py [시점 이름 ...]
"""
import hashlib, json, os, re, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repo_source as RS
from llama_index.core import Document, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.retrievers.bm25 import BM25Retriever

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KS = {'s': 13, 'm': 25, 'l': 50}
# 10-06 3축(조각 길이): YS_LI_CHUNK/YS_LI_OVERLAP 로 청크 크기를 바꾸고, YS_LI_SUFFIX 를 문맥 자리 뒤에 붙여 다른 이름으로 저장한다.
# YS_LI_SIZES 로 문맥을 고른다(예: m). 기본값은 기존 판 그대로(1024/200, 접미사 없음, s·m·l).
CHUNK = int(os.environ.get('YS_LI_CHUNK', '1024')); OVERLAP = int(os.environ.get('YS_LI_OVERLAP', '200'))
SUFFIX = os.environ.get('YS_LI_SUFFIX', '')
KS = {c: k for c, k in KS.items() if c in os.environ.get('YS_LI_SIZES', 'sml')}
MODE = 'fix3'
SYS = "You are a code assistant. Use the retrieved repository context to answer precisely."
Q = ("Which single file must be modified to fix this bug? You may explain briefly, but end your response with "
     "a final line in exactly this format: FINAL: <repository-relative file path>")

REC = []
class RecordingLLM(CustomLLM):
    @property
    def metadata(self): return LLMMetadata(context_window=131072, num_output=512, model_name="recorder")
    @llm_completion_callback()
    def complete(self, prompt, **kw): REC.append(prompt); return CompletionResponse(text="")
    @llm_completion_callback()
    def stream_complete(self, prompt, **kw): REC.append(prompt); yield CompletionResponse(text="", delta="")
Settings.llm = RecordingLLM(); Settings.embed_model = None

summ = json.load(open(f'{ROOT}/results/yearsnap/build_summary.json'))
snaps = {}
for s in summ: snaps.setdefault(s['name'], s)
want = sys.argv[1:] or sorted(snaps)
df = pd.read_parquet(f'{ROOT}/data/swebench_full/test-00000-of-00001.parquet').set_index('instance_id')
CLONE = {}
for c in sorted(os.listdir(f'{ROOT}/data/repos')):
    o, rest = c.split('__', 1); CLONE.setdefault(f'{o}/{rest.rsplit("-", 1)[0]}', f'{ROOT}/data/repos/{c}')

HEAD = 'Context information is below.\n---------------------\n'; TAIL = '---------------------\nGiven the context'
hkey = lambda u: hashlib.sha1(re.match(r'file_path: (\S+)', u).group(1).encode()).hexdigest()
def sort_prompt(c):
    i = c.index(HEAD) + len(HEAD); j = c.index(TAIL); body = c[i:j]
    parts = [m.group(0) for m in re.finditer(r'file_path: [^\n]+\n(?:(?!file_path: ).)*', body, re.S)]
    assert ''.join(parts) == body, '본문 재구성 불일치'
    return c[:i] + ''.join(sorted(parts, key=hkey)) + c[j:]

for name in want:
    s0 = snaps[name]; d = CLONE[s0['repo']]; snap = s0['snap']
    files = RS.load_repo(d, snap, MODE)
    t, u, y, _ = RS.audit(d, snap, files, MODE)
    docs = [Document(text=x, metadata={'file_path': rel}) for rel, x in files.items() if x.strip()]
    nodes = SentenceSplitter(chunk_size=CHUNK, chunk_overlap=OVERLAP).get_nodes_from_documents(docs)
    for c, K in KS.items():
        ref = [json.loads(l) for l in open(f'{ROOT}/data/traces/rag_bugloc_ys_{name}_{c}sortfin_open.jsonl')]
        refkey = json.load(open(f'{ROOT}/results/judge/bugloc_ys_{name}_{c}sortfin_key.json'))
        qe = RetrieverQueryEngine.from_args(BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=K), response_mode="compact")
        rows, meta = [], {}
        for r in ref:
            i = str(r['i']); inst = r['inst']; goldrel = refkey[i]['answer']
            REC.clear(); resp = qe.query(f"<bug_report>\n{df.loc[inst].problem_statement[:6000]}\n</bug_report>\n\n{Q}")
            fl = [nd.node.metadata.get('file_path') for nd in resp.source_nodes]
            assert len(REC) == 1, f'{name} {c} {inst}: LLM 호출 {len(REC)}회 (compact 가 프롬프트를 나눔)'
            rows.append((r['i'], inst, REC[0]))
            meta[i] = {'inst': inst, 'retrieved_gold': goldrel in fl, 'gold_rank': (fl.index(goldrel) + 1) if goldrel in fl else None,
                       'n_nodes': len(fl), 'n_files': len(set(fl)), 'chars': len(REC[0])}
        for var in ('fin', 'sortfin'):
            tag = f'li_ys_{name}_li{c}{SUFFIX}{var}'      # 10-06: 문맥 자리에 li 를 붙여 통파일 판 태그와 겹치지 않게
            with open(f'{ROOT}/data/traces/rag_{tag}_open.jsonl', 'w') as f:
                for i, inst, p in rows:
                    f.write(json.dumps({'i': i, 'inst': inst, 'msgs': [{'role': 'system', 'content': SYS},
                        {'role': 'user', 'content': sort_prompt(p) if var == 'sortfin' else p}]}, ensure_ascii=False) + '\n')
            json.dump(refkey, open(f'{ROOT}/results/judge/bugloc_{tag}_key.json', 'w'), ensure_ascii=False, indent=1)
            json.dump(meta, open(f'{ROOT}/results/judge/bugloc_{tag}_meta.json', 'w'), ensure_ascii=False, indent=1)
        ret = sum(m['retrieved_gold'] for m in meta.values()); ch = sorted(m['chars'] for m in meta.values())
        print(f"{name:14s} {c}{SUFFIX} 청크 {CHUNK}  요청 {len(rows):3d}  노드 {len(nodes):5d}  정답 검색 성공 {ret:3d} ({100*ret/max(len(rows),1):.0f}%)  "
              f"문맥 중앙 {ch[len(ch)//2] if ch else 0:,}자  점검 테스트류 {t} 추적밖 {u} 내용다름 {y}", flush=True)
