#!/usr/bin/env python
"""DAC 2027 Fig. 3: TTFT ratio (ReCoSpan / off) by request number within a snapshot, fresh start.
Run with envs/analysis/bin/python (matplotlib 3.10).
Input: results/yearsnap/warmup_curve_1024.json
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("RECOSPAN_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures/out")
RES = os.path.join(ROOT, "results/yearsnap")
C_Q, C_L = "#1f77b4", "#d62728"   # Qwen3, Llama
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.titlesize": 9,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def fig3():
    w = json.load(open(os.path.join(RES, "warmup_curve_1024.json")))
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.65), sharey=True, gridspec_kw={"wspace": 0.08})
    titles = {"s": "s (median 13K tokens)", "m": "m (median 25K tokens)", "l": "l (median 50K tokens)"}
    for ax, L in zip(axs, "sml"):
        for key, col, name in (("qwen", C_Q, "Qwen3"), ("llama", C_L, "Llama")):
            cur = np.array(w[f"{key}_{L}"]["curve"], dtype=float)   # [i, median, q1, q3, n]
            cur = cur[cur[:, 0] <= 40]
            ax.fill_between(cur[:, 0], cur[:, 2], cur[:, 3], color=col, alpha=0.15, lw=0)
            ax.plot(cur[:, 0], cur[:, 1], color=col, lw=1.1, label=name)
        ax.axhline(1.0, color="#666", lw=0.6, ls="--")
        ax.set_title(titles[L]); ax.set_xlim(1, 40)
        ax.set_xticks([1, 10, 20, 30, 40])
    fig.supxlabel("request number within snapshot", fontsize=11, y=-0.14)
    axs[0].set_ylabel("TTFT ratio\n(ReCoSpan / off)")
    axs[0].set_ylim(0.4, 2.0)
    axs[0].legend(loc="upper right", frameon=False)
    save(fig, "fig3_fresh_start_big")


if __name__ == "__main__":
    fig3()
