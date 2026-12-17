"""공통 설정: 경로, IEEE 2단 크기, Okabe-Ito 팔레트, matplotlib rcParams, CSV 저장."""
import csv, os, json, re, statistics as st
from math import comb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
R = RECOSPAN_ROOT
RES = f'{R}/results'
OUT = f'{R}/figures/out'
COL_W, FULL_W = 3.5, 7.16

# Okabe-Ito
OI = dict(orange='#E69F00', skyblue='#56B4E9', green='#009E73', yellow='#F0E442',
          blue='#0072B2', vermillion='#D55E00', purple='#CC79A7', black='#000000', grey='#7F7F7F')

MODEL_NAME = {'qwen': 'Qwen3', 'llama': 'Llama', 'mistral': 'Mistral'}
ASM_NAME = {'': 'Whole-file', 'bm': 'Snippet', 'li': 'LlamaIndex'}
ARM_NAME = {'x0': 'ReCoSpan', 'lego0': 'LegoLink-0', 'lego16': 'LegoLink-16', 'lego32': 'LegoLink-32',
            'cb1k': 'CacheBlend (layer 1)', 'cbdev': 'CacheBlend (all layers)'}
ARM_ORDER = ['x0', 'lego0', 'lego16', 'lego32', 'cb1k', 'cbdev']

# 시점 이어 재기 체인 (IV-D), k=0 은 체인 첫 시점(평가 제외)
CHAINS = {'django': ['django19', 'django20', 'django21', 'django22', 'django23'],
          'sympy': ['sympy17', 'sympy18', 'sympy19', 'sympy20', 'sympy21', 'sympy22'],
          'pytest': ['pytest19', 'pytest20', 'pytest21', 'pytest22'],
          'sphinx': ['sphinx20', 'sphinx21', 'sphinx22']}
CARRY_CELLS = [(repo, k, s) for repo, ss in CHAINS.items() for k, s in enumerate(ss) if k > 0]   # 14칸


def setup():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'lines.linewidth': 1.0, 'lines.markersize': 4,
        'legend.frameon': False, 'legend.handlelength': 1.6,
        'axes.spines.top': False, 'axes.spines.right': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    })


def save_fig(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f'{OUT}/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=300)
    print(f'saved {OUT}/{name}.pdf / .png')


def write_csv(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    p = f'{OUT}/{name}.csv'
    with open(p, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f'saved {p} ({len(rows)} rows)')


def read_csv(name):
    """key 열이 있는 CSV 를 {key: {col: value}} 로."""
    with open(f'{OUT}/{name}.csv') as f:
        rows = list(csv.DictReader(f))
    return {r['key']: r for r in rows}


# ---- 정답률 채점 (score_git.py 와 같은 규칙: 마지막 FINAL: 줄의 경로 == 정답 파일 경로) ----
FIN = re.compile(r'FINAL:\s*`?([^\s`*]+)`?')


def final_path(text):
    return (FIN.findall(text or '') or [None])[-1]


def sign_test_p(lost, gain):
    """양측 부호검정 (맞→틀 vs 틀→맞)."""
    n = lost + gain
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(lost, gain) + 1)) / 2 ** n)


def pair_score(off_file, arm_file, key_file):
    """같은 실행의 off 응답과 팔 응답을 문항별로 짝지어 센다. 반환: dict(n, off, x, lost, gain, trunc_off, trunc_x)."""
    A = json.load(open(off_file)); B = json.load(open(arm_file)); K = json.load(open(key_file))
    ids = [i for i in K if i in A and i in B]
    ok = lambda T, i: final_path(T.get(i)) == K[i]['answer']
    return dict(n=len(ids),
                off=sum(ok(A, i) for i in ids), x=sum(ok(B, i) for i in ids),
                lost=sum(1 for i in ids if ok(A, i) and not ok(B, i)),
                gain=sum(1 for i in ids if not ok(A, i) and ok(B, i)),
                trunc_off=sum(1 for i in ids if not final_path(A.get(i))),
                trunc_x=sum(1 for i in ids if not final_path(B.get(i))))


def add_scores(tot, s):
    for k in ('n', 'off', 'x', 'lost', 'gain', 'trunc_off', 'trunc_x'):
        tot[k] = tot.get(k, 0) + s[k]
    return tot


def key_file(snap, tag):
    """정답 키 파일. 통파일·스니펫은 bugloc_ys_<시점>_<태그>fin_key, LlamaIndex 는 bugloc_li_ys_... (§11-12)."""
    for p in (f'{RES}/judge/bugloc_ys_{snap}_{tag}fin_key.json', f'{RES}/judge/bugloc_li_ys_{snap}_{tag}fin_key.json'):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'key for {snap} {tag}')


def half_mean(v):
    """후반 절반 평균 (보낸 순서 뒤쪽 절반) — 본표 정상 상태 TTFT 지표."""
    return st.mean(v[len(v) // 2:])


def fmt_pp(x, bold=False):
    if bold:   # 숫자와 부호를 함께 굵게 (\textbf 안의 $-$ 는 굵어지지 않음)
        return f'$\\mathbf{{{x:+.1f}}}$'
    return f'{x:+.1f}'.replace('-', '$-$').replace('+', '$+$')


def fmt_pct(x):
    return f'{x:+.1f}'.replace('-', '$-$').replace('+', '$+$')
