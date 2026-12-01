"""Fig. 2: (a) TTL vs. offline-oracle frontier for Llama-3.1-70B; (b) DeepSeek-V3
resume stall vs. the number of links a parked latent is striped over.

  python scripts/fig_policy_placement.py --out out
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W1 = 3.45


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out")
    a = ap.parse_args()
    R = json.load(open(os.path.join(a.out, "results_policy_placement.json")))
    pol = R["policy"]
    mean = lambda rows, k: float(np.mean([x[k] for x in rows]))
    fig, ax = plt.subplots(1, 2, figsize=(W1, 1.55))

    def curve(prefix, suffix, vals, color, ls, marker, label):
        xs = [mean(pol[f"{prefix}{v:g}{suffix}"], "traffic_gbs") for v in vals]
        ys = [100 * mean(pol[f"{prefix}{v:g}{suffix}"], "freed") for v in vals]
        ax[0].semilogx(xs, ys, color=color, ls=ls, marker=marker, ms=2.5, label=label)
        return dict(zip(vals, zip(xs, ys)))

    ttl = curve("ttl", "", [0.5, 1, 2, 5, 10, 30], C[0], "-", "o", "TTL")
    orc = curve("oracle", "", [1, 2, 5, 10, 23, 60], C[1], "--", "s", "Oracle")
    x2, y2 = ttl[2]
    ax[0].plot([x2], [y2], marker="o", ms=6, mfc="none", mec=INK, mew=0.7)   # tau = 2 s
    ax[0].set_xlabel("Offload+reload traffic (GB/s)")
    ax[0].set_ylabel("Idle KV moved off HBM (%)")
    ax[0].set_title("(a) Llama-3.1-70B policies", fontsize=7, color=INK)
    ax[0].legend(loc="lower right", frameon=False, handlelength=1.6, borderaxespad=0.1)

    pl = R["placement"]["rows"]
    ks = sorted(int(k) for k in pl)
    lo = [min(x["stall_p99_ms"] for x in pl[str(k)]) for k in ks]
    hi = [max(x["stall_p99_ms"] for x in pl[str(k)]) for k in ks]
    md = [float(np.mean([x["stall_p99_ms"] for x in pl[str(k)]])) for k in ks]
    ax[1].plot(ks, md, color=C[2], marker="o", ms=2.5)
    ax[1].fill_between(ks, lo, hi, color=C[2], alpha=0.18, lw=0)
    ax[1].axhline(100, color=MUTED, lw=0.6, ls=":")
    ax[1].text(ks[-1], 103, "100 ms", ha="right", fontsize=5.8, color=MUTED)
    ax[1].set_xscale("log", base=2); ax[1].set_xticks(ks); ax[1].set_xticklabels([str(k) for k in ks])
    ax[1].set_ylim(0, max(hi) * 1.15)
    ax[1].set_xlabel("Links a parked latent spans")
    ax[1].set_ylabel("p99 resume stall (ms)")
    ax[1].set_title("(b) DeepSeek-V3 placement", fontsize=7, color=INK)
    fig.tight_layout(w_pad=0.8)
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    fig.savefig(os.path.join(a.out, "figs", "fig3_policy_placement.pdf")); plt.close(fig)


if __name__ == "__main__":
    main()
