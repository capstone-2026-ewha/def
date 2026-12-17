"""Fig. 4. 선행 방법 비교 (통파일 m, 28시점, 1,019문항): x = 정상 상태 TTFT 감소 (%, 양수가 빠름), y = 정답률 변화 (pp).
속도: results/rag_ttft_pr_<모델>_<시점>_<팔>_c4_r{0,1,2}.json 후반 절반 평균(3회 평균) vs 본표 off (results/ttft_<모델>_ys_<시점>_msort_c4/summary.json 'off').
      ReCoSpan 은 본표 summary 'delta_pct'. compile 시간은 TTFT 에 포함됨.
정답률: results/rag_text_<모델>_pr_<시점>_{off,팔}q.json 을 같은 실행 off 와 짝지어 전체 문항 FINAL 로 채점, 양측 부호검정.
        ReCoSpan 도 선행 비교 실행의 x0q (본표 실행과 다름, 초안 각주).
"""
import glob, re
from common import *

setup()
rows = []; pts = {}
for M in ('llama', 'qwen'):
    snaps = sorted({re.search(r'_pr_([a-z]+\d+)_offq', f).group(1) for f in glob.glob(f'{RES}/rag_text_{M}_pr_*_offq.json') if '_pr_v_' not in f})
    assert len(snaps) == 28, (M, len(snaps))
    for arm in ARM_ORDER:
        deltas = []
        for s in snaps:
            S = json.load(open(f'{RES}/ttft_{M}_ys_{s}_msort_c4/summary.json'))
            if arm == 'x0':
                deltas.append(S['delta_pct'])
            else:
                fs = sorted(glob.glob(f'{RES}/rag_ttft_pr_{M}_{s}_{arm}_c4_r[0-9].json'))
                assert len(fs) == 3, (M, s, arm, len(fs))
                v = st.mean(half_mean(json.load(open(f))) for f in fs)
                deltas.append((v - S['off']) / S['off'] * 100)
        tot = {}
        for s in snaps:
            add_scores(tot, pair_score(f'{RES}/rag_text_{M}_pr_{s}_offq.json', f'{RES}/rag_text_{M}_pr_{s}_{arm}q.json', key_file(s, 'msort')))
        d_ttft = st.mean(deltas); d_acc = (tot['x'] - tot['off']) / tot['n'] * 100; p = sign_test_p(tot['lost'], tot['gain'])
        pts[(M, arm)] = (-d_ttft, d_acc)
        rows.append([f'{M}_{arm}', MODEL_NAME[M], ARM_NAME[arm], len(snaps), d_ttft, -d_ttft, tot['n'], tot['off'], tot['x'], d_acc, tot['lost'], tot['gain'], p, tot['trunc_off'], tot['trunc_x']])
        print(f'{M:6s} {arm:7s} TTFT {d_ttft:+6.1f}%  acc {d_acc:+5.1f}pp ({tot["lost"]}/{tot["gain"]}, p={p:.3g})')
write_csv('fig4_prior', ['key', 'model', 'method', 'n_snaps', 'ttft_change_pct', 'ttft_reduction_pct', 'n_questions', 'off_correct', 'arm_correct', 'acc_change_pp', 'lost', 'gain', 'p', 'trunc_off', 'trunc_arm'], rows)

STY = {'x0': dict(marker='*', color=OI['black'], ms=7), 'lego0': dict(marker='o', color=OI['vermillion'], ms=4.5),
       'lego16': dict(marker='s', color=OI['orange'], ms=4), 'lego32': dict(marker='^', color=OI['orange'], ms=4.5, mfc='white'),
       'cb1k': dict(marker='D', color=OI['blue'], ms=4), 'cbdev': dict(marker='v', color=OI['skyblue'], ms=4.5, mfc='white')}
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.7), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, M in zip(axes, ('llama', 'qwen')):
    ax.axhline(0, color=OI['grey'], lw=0.5, ls=':'); ax.axvline(0, color=OI['grey'], lw=0.5, ls=':')
    for arm in ARM_ORDER:
        x, y = pts[(M, arm)]
        s = STY[arm]
        ax.plot([x], [y], marker=s['marker'], color=s['color'], markersize=s['ms'], mfc=s.get('mfc', s['color']), mew=0.8, ls='none', label=ARM_NAME[arm])
    ax.text(0.04, 0.05, MODEL_NAME[M], transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5)
axes[0].set_ylabel('Accuracy change (pp)')
fig.supxlabel('Steady-state TTFT reduction (%)', fontsize=8, y=-0.06)
axes[0].set_xlim(-32, 40); axes[0].set_ylim(-36, 4)
axes[0].text(0.97, 0.95, 'better $\\nearrow$', transform=axes[0].transAxes, ha='right', va='top', fontsize=6.5, color='#333333')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.33), fontsize=6, columnspacing=1.0, handletextpad=0.3)
save_fig(fig, 'fig4_prior')
