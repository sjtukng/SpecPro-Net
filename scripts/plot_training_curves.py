"""Plot COCO-4,500 progressive source pretraining convergence on annotated COCO val452:
  - Enlarged full-width readable typography (>= 9 pt legends/ticks when rendered at \\textwidth)
  - Accurate 452-image held-out validation count (from 500 reserved val2017 IDs)
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 12.2,
    "axes.titlesize": 13.4,
    "axes.labelsize": 12.2,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 10.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures")


def load_hist(s1_name, s2_name):
    s1 = json.load(open(os.path.join(RES_DIR, s1_name)))["history"]
    s2 = json.load(open(os.path.join(RES_DIR, s2_name)))["history"]
    ep = [h["epoch"] for h in s1] + [10 + h["epoch"] for h in s2]
    loss = [h["loss"] for h in s1] + [h["loss"] for h in s2]
    val_ep = [h["epoch"] for h in s1 if "val" in h] + [10 + h["epoch"] for h in s2 if "val" in h]
    val_ap = [h["val"]["AP"] for h in s1 if "val" in h] + [h["val"]["AP"] for h in s2 if "val" in h]
    val_rt = [h["val"]["rec_tiny"] for h in s1 if "val" in h] + [h["val"]["rec_tiny"] for h in s2 if "val" in h]
    return ep, loss, val_ep, val_ap, val_rt


def _plot_broken(ax, ve, vals, fmt, color, lw, ms, label):
    s1 = [(x, y) for x, y in zip(ve, vals) if x <= 10]
    s2 = [(x, y) for x, y in zip(ve, vals) if x > 10]
    if s1:
        ax.plot([p[0] for p in s1], [p[1] for p in s1], fmt, color=color, lw=lw, ms=ms, label=label)
    if s2:
        ax.plot([p[0] for p in s2], [p[1] for p in s2], fmt, color=color, lw=lw, ms=ms, label="_nolegend_")


def main():
    h_ep, h_l, h_ve, h_ap, h_rt = load_hist("train_haar_cxcywh_s1.json", "train_haar_cxcywh_s2.json")
    r_ep, r_l, r_ve, r_ap, r_rt = load_hist("train_rgbconv_cxcywh_s1.json", "train_rgbconv_cxcywh_s2.json")
    n_ep, n_l, n_ve, n_ap, n_rt = load_hist("train_noanc_cxcywh_s1.json", "train_noanc_cxcywh_s2.json")
    u_ep, u_l, u_ve, u_ap, u_rt = load_hist("train_unreganc_cxcywh_s1.json", "train_unreganc_cxcywh_s2.json")
    o_ep, o_l, o_ve, o_ap, o_rt = load_hist("coco_train_s1_448.json", "coco_train_s2_672.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.35), dpi=300)

    # Panel (a): Open-Set COCO val452 AP across Anchor & Stem variants
    ax = axes[0]
    _plot_broken(ax, h_ve, h_ap, "o-", "#1D4ED8", 2.4, 6.0, f"Haar + Ortho [A]: {h_ap[-1]:.2f}")
    _plot_broken(ax, r_ve, r_ap, "s--", "#059669", 2.2, 5.6, f"RGB-Conv + Ortho [A]: {r_ap[-1]:.2f}")
    _plot_broken(ax, u_ve, u_ap, "^:", "#7C3AED", 2.0, 5.6, f"Haar + Unreg [A]: {u_ap[-1]:.2f}")
    _plot_broken(ax, o_ve, o_ap, "d-.", "#64748B", 1.9, 5.2, f"Legacy LTRB [B]: {o_ap[-1]:.2f}")
    _plot_broken(ax, n_ve, n_ap, "x-", "#DC2626", 2.3, 6.4, f"No Anchor [A]: {n_ap[-1]:.2f}")
    ax.axvspan(10.05, 10.95, color="#E2E8F0", alpha=0.55)
    ax.axvline(10.5, color="#64748B", ls="--", lw=1.2)
    ax.text(5.2, 30.8, "Stage 1 (448 px)", ha="center", va="top", fontsize=10.5, fontweight="bold", color="#475569")
    ax.text(12.2, 30.8, "Stage 2\n(672 px)", ha="center", va="top", fontsize=10.2, fontweight="bold", color="#475569")
    ax.set_xlim(0.4, 13.7)
    ax.set_xlabel("Source Training Epoch (COCO-4,500)")
    ax.set_ylabel("Held-Out LOO-Proto AP (%)")
    ax.set_title("(a) Source Prototype AP on Held-Out Val", fontweight="bold")
    ax.set_ylim(0, 32.8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", loc="lower right", fontsize=10.4)
    ax.grid(True, ls="--", alpha=0.3)

    # Panel (b): Tiny-Object Proposal Recall (<16px) on Set A vs Historical Set B (Broken at Resolution Switch)
    ax = axes[1]
    _plot_broken(ax, h_ve, h_rt, "o-", "#1D4ED8", 2.4, 6.0, f"Haar (cxcywh) [A]: {h_rt[-1]:.1f}%")
    _plot_broken(ax, r_ve, r_rt, "s--", "#059669", 2.2, 5.6, f"RGB-Conv (cxcywh) [A]: {r_rt[-1]:.1f}%")
    _plot_broken(ax, n_ve, n_rt, "^:", "#D97706", 2.0, 5.6, f"No Anchor [A]: {n_rt[-1]:.1f}%")
    _plot_broken(ax, o_ve, o_rt, "d-.", "#64748B", 2.0, 5.6, f"Legacy LTRB [B]: {o_rt[-1]:.1f}%")
    ax.axvspan(10.05, 10.95, color="#E2E8F0", alpha=0.55)
    ax.axvline(10.5, color="#64748B", ls="--", lw=1.2)
    ax.text(5.2, 62.5, "Stage 1 @448 px", ha="center", va="top", fontsize=10.5, fontweight="bold", color="#475569")
    ax.text(12.2, 62.5, "Stage 2\n@672 px", ha="center", va="top", fontsize=10.2, fontweight="bold", color="#475569")
    ax.set_xlim(0.4, 13.7)
    ax.set_xlabel("Source Training Epoch (COCO-4,500)")
    ax.set_ylabel("Tiny (<16 px) Recall@0.5 (%)")
    ax.set_title("(b) Tiny Recall Across Res. Switch", fontweight="bold")
    ax.set_ylim(10, 64.5)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", loc="lower right", fontsize=10.4)
    ax.grid(True, ls="--", alpha=0.3)

    plt.tight_layout(w_pad=2.0)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig3_coco_curriculum_convergence.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved updated fig3_coco_curriculum_convergence (val452, enlarged readable typography)")


if __name__ == "__main__":
    main()
