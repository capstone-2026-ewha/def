"""score_git.py — git 판(국내 트랙) 품질 채점을 한 곳에서 (09-29).

전에는 score_final.py(통파일·스니펫), score_li_final.py(django), rescore_ver.py(이미 고쳐짐 제외)로
흩어져 있었고, django 쪽 "기출" 정의가 달랐다(앞선 요청의 정답까지 셈). 논문 표는 이 스크립트 하나로 낸다.

정의 (전 워크로드 공통)
- 기출: 정답 파일 경로가 **앞선 요청의 프롬프트에 실제로 나온** 문항 (통파일·스니펫은 `### FILE:` 헤더,
  LlamaIndex 는 `file_path:` 헤더). 재사용된 KV 가 정답 파일에 닿을 수 있는 문항이다.
- 주 집합: 기출 중 **대표 커밋에서 이미 버그가 고쳐진 문제**(vercls.json 의 '이미 고쳐짐', 본표 11·django 1)를 뺀 것
- 강건성 집합: 기출 중 '버그 그대로' 판정 문제만
- 채점: FINAL 줄(마지막 `FINAL: <경로>`)이 정답과 같으면 정답(주), 응답 어디든 정답 경로가 있으면 정답(포함 규칙, 부)
- 잘림: FINAL 줄이 없는 응답. **오답으로 센다** — 재사용 팔에서 더 많다면 그 자체가 손상일 수 있어 빼지 않는다.
  대신 개수를 함께 내고, 양쪽 팔 모두 FINAL 줄이 있는 문항만 다시 센 값을 강건성으로 낸다.
- 검정: 맞→틀 / 틀→맞 에 대한 양측 부호검정

사용: python scripts/score_git.py <워크로드 파일 이름> <off 태그> <재사용 태그>
  예: python scripts/score_git.py rag_bugloc_g2msortfin_open.jsonl llama_g2msortoff llama_g2msortx0
키 파일은 워크로드 이름에서 찾는다: rag_bugloc_<X>_open → bugloc_<X>_key.json, rag_li_<X>_open → bugloc_li_<X>_key.json
"""
import json, os, re, sys
from math import comb

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 10-01: 판정표를 작업 폴더(jobs/fb100d66, 사라질 수 있음)에서 results/judge 로 옮겼다.
# git 판 = vercls_git.json (09-22 판정, 내용 그대로 복사) / 새 워크로드(_ys_) = vercls_ys.json (연도별 시점, 전부 '버그 그대로').
# 워크로드 이름으로 자동 선택한다 — 새 워크로드에 git 판 표를 쓰면 '버그 그대로' 집합이 조용히 비었다.
VERCLS_ENV = os.environ.get('ASTKV_VERCLS')


def vercls_path(wl):
    if VERCLS_ENV:
        return VERCLS_ENV
    return f"{R}/results/judge/{'vercls_ys.json' if '_ys_' in wl else 'vercls_git.json'}"
# 09-30: score_final.py 와 같은 식. 처음엔 줄 맨 앞(^FINAL:)만 잡아 Mistral 의 " FINAL: 경로"(앞 공백)를 놓쳤다.
FIN = re.compile(r'FINAL:\s*`?([^\s`*]+)`?')


def final_path(t):
    m = FIN.findall(t or '')
    return m[-1] if m else None


def p2(lost, gain):
    n = lost + gain; k = min(lost, gain)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def load(wl):
    name = wl[:-len('_open.jsonl')]
    if name.startswith('rag_li_'):
        kind, key = 'li', f'bugloc_li_{name[len("rag_li_"):]}_key.json'
    else:
        kind, key = 'bug', f'bugloc_{name[len("rag_bugloc_"):]}_key.json'
    rows = [json.loads(l) for l in open(f'{R}/data/traces/{wl}')]
    K = json.load(open(f'{R}/results/judge/{key}'))
    seen, g = set(), []
    for r in rows:
        i = str(r['i'])
        if K[i]['answer'] in seen:
            g.append(i)
        c = r['msgs'][-1]['content']
        if kind == 'li':
            seen.update(l[11:].strip() for l in c.split('\n') if l.startswith('file_path: '))
        else:
            seen.update(m.strip() for m in re.findall(r'^### FILE: (.+)$', c, re.M))
    return K, g


def count(K, S, ta, tb, ok):
    ca = sum(ok(ta.get(i), K[i]['answer']) for i in S)
    cb = sum(ok(tb.get(i), K[i]['answer']) for i in S)
    lost = sum(1 for i in S if ok(ta.get(i), K[i]['answer']) and not ok(tb.get(i), K[i]['answer']))
    gain = sum(1 for i in S if not ok(ta.get(i), K[i]['answer']) and ok(tb.get(i), K[i]['answer']))
    return ca, cb, lost, gain


def main():
    wl, a, b = sys.argv[1:4]
    K, g = load(wl)
    vp = vercls_path(wl)
    V = json.load(open(vp))
    miss = sum(1 for k in K.values() if k['inst'] not in V)
    if miss:
        sys.exit(f'❌ 판정표 {os.path.basename(vp)} 에 없는 문제 {miss}개 — 판정표가 워크로드와 맞지 않는다')
    ta = json.load(open(f'{R}/results/rag_text_{a}.json'))
    tb = json.load(open(f'{R}/results/rag_text_{b}.json'))
    main_set = [i for i in g if V.get(K[i]['inst']) != '이미 고쳐짐']
    bug_set = [i for i in g if V.get(K[i]['inst']) == '버그 그대로']
    both_fin = [i for i in main_set if final_path(ta.get(i)) and final_path(tb.get(i))]
    # 10-02: '문맥 없이' 판별이 있으면 문맥 없이도 FINAL 로 맞힌 문제를 뺀 '문맥필요' 줄을 더 낸다(FINAL 규칙만).
    # 판별은 모델마다 다르므로 off 태그 앞부분(qwen/llama/mistral)의 파일을 쓴다.
    #  - 새 워크로드(_ys_): 항상. 판별 = rag_text_<모델>_ys_closedoff.json
    #  - git 판(국내): ASTKV_CB=lite_closedfin 일 때만. 판별 = rag_text_<모델>_lite_closedfinoff.json,
    #    결과는 results/score_git_cb/ 에 따로 쓴다 — 국내 표가 읽는 results/score_git/ 은 바뀌지 않는다.
    extra_sets = []
    cbname = 'ys_closed' if '_ys_' in wl else os.environ.get('ASTKV_CB', '')
    if cbname:
        m = a.split('_')[0]
        cb = f'{R}/results/rag_text_{m}_{cbname}off.json'
        if os.path.exists(cb):
            CT = json.load(open(cb)); CK = json.load(open(f'{R}/results/judge/bugloc_{cbname}_key.json'))
            memo = {CK[j]['inst'] for j in CK if final_path(CT.get(j)) == CK[j]['answer']}
            need = [i for i in main_set if K[i]['inst'] not in memo]
            extra_sets.append(('문맥필요', need))
        else:
            print(f'  (문맥 없이 판별 없음: {os.path.basename(cb)} — 문맥필요 줄 생략)')
    rules = (('FINAL', lambda t, x: final_path(t) == x), ('포함', lambda t, x: x in (t or '')))
    out = {'workload': wl, 'off': a, 'x0': b, 'n_기출': len(g)}
    print(f'[{wl}]  기출 {len(g)} → 이미 고쳐짐 제외 {len(main_set)} (버그 그대로 {len(bug_set)})')
    for sname, S in (('주', main_set), ('버그그대로', bug_set), ('양쪽FINAL있음', both_fin), *extra_sets):
        for rname, ok in rules:
            if sname in ('양쪽FINAL있음', '문맥필요') and rname == '포함':
                continue
            ca, cb, lo, ga = count(K, S, ta, tb, ok)
            p = p2(lo, ga)
            star = '★' if p <= 0.05 else ' '
            print(f'  {sname:12s} n={len(S):3d} {rname:5s} off {ca:3d} → 재사용 {cb:3d}  {cb-ca:+3d}{star} '
                  f'(맞→틀 {lo} 틀→맞 {ga}, p={p:.2f})')
            out[f'{sname}_{rname}'] = {'n': len(S), 'off': ca, 'x0': cb, 'd': cb - ca, 'lost': lo, 'gain': ga, 'p': p}
    na = sum(1 for i in main_set if not final_path(ta.get(i)))
    nb = sum(1 for i in main_set if not final_path(tb.get(i)))
    print(f'  잘림(FINAL 줄 없음, 주 집합) off {na} / 재사용 {nb}')
    out['잘림'] = {'off': na, 'x0': nb}
    od = 'score_git_cb' if ('_ys_' not in wl and os.environ.get('ASTKV_CB')) else 'score_git'
    os.makedirs(f'{R}/results/{od}', exist_ok=True)
    json.dump(out, open(f'{R}/results/{od}/{b}.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
