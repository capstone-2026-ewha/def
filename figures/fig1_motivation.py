"""Fig. 1. (a) 접두사 캐시 포착 몫 vs ≥256 연속 구간 몫 (s/m/l, 토큰 가중, 오프라인 시뮬레이터 로그).
         (b) 이웃 시점 20쌍 (m) 재사용 단위별 파일 토큰 재사용 비율 (req 기준, 토큰 가중) + 쌍별 점.
입력: out/pfx_share_1024.log (claim_sim_c.py 로그 사본), results/yearsnap/xver_reuse_m.json
"""
import re, json, collections
from common import *

setup()

# ---------- (a) ----------
tot = collections.defaultdict(lambda: dict(pfx=0, span=0, span_nopfx=0, tok=0, n=0))
snap_rows = []
pat = re.compile(r'^(\w) (\w+) \| pfx_on: .*?pfx ([\d,]+) claim ([\d,]+)/([\d,]+) tok.*?pfx_off: .*?pfx 0 claim ([\d,]+)/')
for line in open(f'{OUT}/pfx_share_1024.log'):
    m = pat.match(line)
    if not m:
        continue
    sz, snap = m.group(1), m.group(2)
    g = lambda i: int(m.group(i).replace(',', ''))
    pfx, span, tok, span_nopfx = g(3), g(4), g(5), g(6)
    t = tot[sz]; t['pfx'] += pfx; t['span'] += span; t['span_nopfx'] += span_nopfx; t['tok'] += tok; t['n'] += 1
    snap_rows.append([f'{sz}_{snap}', sz, snap, tok, pfx, span, span_nopfx, 100 * pfx / tok, 100 * span / tok])
a_rows = []
for sz in 'sml':
    t = tot[sz]
    a_rows.append([sz, t['n'], t['tok'], t['pfx'], t['span'], 100 * t['pfx'] / t['tok'], 100 * t['span'] / t['tok'], 100 * t['span_nopfx'] / t['tok']])
write_csv('fig1_motivation_a', ['key', 'n_snaps', 'prompt_tokens', 'prefix_tokens', 'span_tokens', 'prefix_pct', 'span_pct', 'span_pct_prefix_cache_off'], a_rows)
write_csv('fig1_motivation_a_snapshots', ['key', 'size', 'snapshot', 'prompt_tokens', 'prefix_tokens', 'span_tokens', 'span_tokens_prefix_cache_off', 'prefix_pct', 'span_pct'], snap_rows)

# ---------- (b) ----------
pairs = json.load(open(f'{RES}/yearsnap/xver_reuse_m.json'))
T = sum(p['tok'] for p in pairs)
UNITS = [('req_chunk', 'Whole\nfile'), ('req_c512', '512-token\nblock'), ('req_run256', 'Span\n$\\geq$256')]
b_rows = []
for k, lab in UNITS:
    b_rows.append([k, lab.replace('\n', ' ').replace('$\\geq$', '>='), len(pairs), 100 * sum(p[k] * p['tok'] for p in pairs) / T,
                   100 * st.mean(p[k] for p in pairs)])
b_rows.append(['req_run1024', 'Span >=1024 (not plotted)', len(pairs), 100 * sum(p['req_run1024'] * p['tok'] for p in pairs) / T,
               100 * st.mean(p['req_run1024'] for p in pairs)])
write_csv('fig1_motivation_b', ['key', 'unit', 'n_pairs', 'pct_token_weighted', 'pct_simple_mean'], b_rows)
write_csv('fig1_motivation_b_pairs', ['key', 'repo', 'from', 'to', 'file_tokens', 'files', 'files_same', 'files_changed', 'whole_file_pct', 'block512_pct', 'span256_pct', 'span1024_pct'],
          [[f"{p['from']}_{p['to']}", p['repo'], p['from'], p['to'], p['tok'], p['files'], p['files_same'], p['files_changed'],
            100 * p['req_chunk'], 100 * p['req_c512'], 100 * p['req_run256'], 100 * p['req_run1024']] for p in pairs])

# ---------- figure ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 1.6), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.5))
x = range(3); w = 0.38
pf = [r[5] for r in a_rows]; sp = [r[6] for r in a_rows]
b1 = ax1.bar([i - w / 2 for i in x], pf, w, color='#9E9E9E', edgecolor='white', linewidth=0.4, label='Prefix match')
b2 = ax1.bar([i + w / 2 for i in x], sp, w, color='#1F4E79', edgecolor='white', linewidth=0.4, label='Spans $\\geq$256 tokens at another position')
for b, v in zip(list(b1) + list(b2), pf + sp):
    ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f'{v:.1f}', ha='center', va='bottom', fontsize=6)
ax1.set_xticks(list(x)); ax1.set_xticklabels(['s', 'm', 'l'], fontsize=6); ax1.set_xlabel('Prompt length', fontsize=6)   # 11-16: 우측 x축 글씨(6pt)와 맞춤
ax1.set_ylabel('Share of prompt tokens (%)'); ax1.set_ylim(0, 80)
# 11-16: 범례는 (a) 전용이라 좌측 그래프 바로 위에, 작게
ax1.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=5, handlelength=1.0, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.2)

vals = [r[3] for r in b_rows[:3]]
cols = [OI['vermillion'], OI['skyblue'], OI['green']]
bars = ax2.bar(range(3), vals, 0.6, color=cols, edgecolor='white', linewidth=0.4)
import random
rnd = random.Random(1)
for i, (k, _) in enumerate(UNITS):
    ys = [100 * p[k] for p in pairs]
    xs = [i + rnd.uniform(-0.18, 0.18) for _ in ys]
    ax2.scatter(xs, ys, s=4, color=OI['black'], alpha=0.55, linewidths=0, zorder=3)
for b, v in zip(bars, vals):
    ax2.text(b.get_x() + b.get_width() / 2 + 0.33, v, f'{v:.1f}', ha='left', va='center', fontsize=6)
ax2.set_xticks(range(3)); ax2.set_xticklabels([lab for _, lab in UNITS], fontsize=6)
ax2.set_ylabel('Reusable file tokens (%)'); ax2.set_ylim(0, 80); ax2.set_xlim(-0.6, 2.9)
# 11-16: (a)·(b) 는 같은 높이로, 두 그래프의 x축 글자 가운데 더 낮은 쪽 바로 밑에
fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
low = min([ax1.xaxis.label.get_window_extent(rend).y0] + [t.get_window_extent(rend).y0 for t in ax1.get_xticklabels() + ax2.get_xticklabels()])
y = inv.transform((0, low))[1] - 0.02
for ax, lab in ((ax1, '(a)'), (ax2, '(b)')):
    xc = inv.transform(ax.transAxes.transform((0.5, 0)))[0]
    fig.text(xc, y, lab, ha='center', va='top', fontsize=7)
save_fig(fig, 'fig1_motivation')
