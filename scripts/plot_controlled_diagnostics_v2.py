"""Publication-grade strictly controlled single-variable diagnostic figure (Fig. 1).
Zero cross-subset or cross-representation mixing (2x2 readable TPAMI layout):
  (a) Same-split AnyUp foreground-to-outer-ring cosine mixing vs. Native DINOv2-L24.
  (b) Single-variable background estimator sweep (None, Global Mean, Ring q=100%, 80%, 60%, 40%)
      on fixed SpecPro-P2 stride-4 maps & fixed Ellip pooling.
  (c) Independent GT-Clean outer-ring token purity & neighbor rejection recall (SpecPro-P2 vs. Random).
  (d) Target-domain L24 pairwise cosine rank preservation (Spearman rho_S vs. Native DINOv2-L24).
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 10.4,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.2,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures")


def main():
    d = json.load(open(os.path.join(RES_DIR, "diag_gtclean_cxcywh.json"), "r"))

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), dpi=300)

    # Panel (a): Same-Split AnyUp Foreground-Background Bleed vs Native DINOv2-L24
    ax = axes[0, 0]
    cats = ["DIOR\nTiny (<16)", "DIOR\nLarge (>=32)", "AI-TOD\nTiny (<16)", "AI-TOD\nLarge (>=32)"]
    ad_d = d["anyup_dispersion"]["dior"]
    ad_a = d["anyup_dispersion"]["aitod"]
    nat_cos = [ad_d["fg_ring_cos_native_tiny"], ad_d["fg_ring_cos_native_large"],
               ad_a["fg_ring_cos_native_tiny"], ad_a["fg_ring_cos_native_large"]]
    any_cos = [ad_d["fg_ring_cos_anyup_tiny"], ad_d["fg_ring_cos_anyup_large"],
               ad_a["fg_ring_cos_anyup_tiny"], ad_a["fg_ring_cos_anyup_large"]]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, nat_cos, w, label="Native DINOv2-L24 (s=14)", color="#2563EB")
    b2 = ax.bar(x + w / 2, any_cos, w, label="AnyUp (ICLR'26, s=4)", color="#EA580C")
    for r1, r2 in zip(b1, b2):
        ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 0.018, f"{r1.get_height():.3f}", ha="center", fontsize=8.0)
        ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 0.018, f"{r2.get_height():.3f}", ha="center", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.6)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("FG-to-Outer-Ring Cosine Sim.")
    ax.set_title("(a) AnyUp FG-BG Bleed (<16 & >=32, Own Ring)", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.3)

    # Panel (b): Strictly Single-Variable Background Estimator Sweep (Fixed SpecPro-P2 cxcywh + Fixed Ellip Core)
    ax = axes[0, 1]
    ests = ["none", "global_mean", "ring_q100", "ring_q80", "ring_q60", "ring_q40"]
    est_lbls = ["None\n(Raw)", "Global\nProj.", "Ring\nq=100%", "Ring\nq=80%", "Ring\nq=60%", "Ring\nq=40%"]
    xe = np.arange(len(ests))
    aitod_dense = [d["controlled_ring"]["aitod"]["specpro_p2"][e]["by_occupancy"]["dense(eps>0.25)"]["acc5"] for e in ests]
    aitod_tiny = [d["controlled_ring"]["aitod"]["specpro_p2"][e]["by_scale"]["tiny(<16)"]["acc5"] for e in ests]
    dior_dense = [d["controlled_ring"]["dior"]["specpro_p2"][e]["by_occupancy"]["dense(eps>0.25)"]["acc5"] for e in ests]
    dior_tiny = [d["controlled_ring"]["dior"]["specpro_p2"][e]["by_scale"]["tiny(<16)"]["acc5"] for e in ests]

    ax.plot(xe, aitod_dense, "o-", color="#059669", lw=2.2, ms=6.0, label="AI-TOD Dense (eps>0.25)")
    ax.plot(xe, aitod_tiny, "s--", color="#10B981", lw=1.9, ms=5.5, label="AI-TOD Tiny (<16px)")
    ax.plot(xe, dior_dense, "D-", color="#1D4ED8", lw=2.1, ms=5.6, label="DIOR Dense (eps>0.25)")
    ax.plot(xe, dior_tiny, "^-", color="#D97706", lw=2.2, ms=6.2, label="DIOR Tiny (<16px)")
    for xi, y1, y3, y4 in zip(xe, aitod_dense, dior_dense, dior_tiny):
        ax.text(xi, y1 + 0.9, f"{y1:.1f}", ha="center", fontsize=7.6, color="#065F46")
        ax.text(xi, y3 - 2.6, f"{y3:.1f}", ha="center", fontsize=7.6, color="#1E3A8A")
        ax.text(xi, y4 + 1.1, f"{y4:.1f}", ha="center", fontsize=7.6, color="#92400E")
    ax.set_xticks(xe)
    ax.set_xticklabels(est_lbls, fontsize=8.4)
    ax.set_ylim(54, 100.5)
    ax.set_ylabel("5-Shot Top-1 RoI Acc (%, Fixed P2)")
    ax.set_title("(b) Controlled Estimator Sweep", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", loc="center right", bbox_to_anchor=(0.99, 0.42))
    ax.grid(True, ls="--", alpha=0.3)

    # Panel (c): Independent GT-Clean Outer-Ring Purity & Mean GT Rejection (q=60%, SpecPro-P2)
    ax = axes[1, 0]
    p_cats = ["DIOR Valid\n(n=931/993)", "DIOR Dense\n(n=352)", "AI-TOD Valid\n(n=6,452)", "AI-TOD Dense\n(n=1,587)"]
    gd_q60 = d["gt_clean"]["dior"]["ring_purity_specpro_p2"]["ring_q60"]
    ga_q60 = d["gt_clean"]["aitod"]["ring_purity_specpro_p2"]["ring_q60"]
    rand_pur = [gd_q60["all_used"]["random_purity"], gd_q60["dense(eps>0.25)"]["random_purity"],
                ga_q60["all_used"]["random_purity"], ga_q60["dense(eps>0.25)"]["random_purity"]]
    q60_pur = [gd_q60["all_used"]["purity"], gd_q60["dense(eps>0.25)"]["purity"],
               ga_q60["all_used"]["purity"], ga_q60["dense(eps>0.25)"]["purity"]]
    q60_rej = [gd_q60["all_used"]["nbr_reject_recall"], gd_q60["dense(eps>0.25)"]["nbr_reject_recall"],
               ga_q60["all_used"]["nbr_reject_recall"], ga_q60["dense(eps>0.25)"]["nbr_reject_recall"]]
    xp = np.arange(len(p_cats))
    w3 = 0.26
    r_rp = ax.bar(xp - w3, rand_pur, w3, label="Random Baseline Purity", color="#94A3B8", zorder=2)
    r_qp = ax.bar(xp, q60_pur, w3, label="Ring Filter (q=60%) Purity", color="#059669", zorder=2)
    r_qr = ax.bar(xp + w3, q60_rej, w3, label="Mean GT-Token Rejection (vs. 39.58% Rand.)", color="#7C3AED", zorder=2)
    ax.axhline(0.3958, color="#7C3AED", ls=":", lw=1.2, alpha=0.75, zorder=1)
    for b in list(r_rp) + list(r_qp) + list(r_qr):
        h = b.get_height()
        yt = h + 0.022 if abs(h - 0.375) < 0.03 else h + 0.016
        ax.text(
            b.get_x() + b.get_width() / 2, yt, f"{h:.2f}", ha="center", fontsize=7.6, zorder=4,
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8),
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(p_cats, fontsize=8.4)
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("Occ.-Proxy Purity / Mean GT Rejection")
    ax.set_title("(c) Box-Based Occupancy Proxy (GT-Clean, q=60%)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=1)
    ax.grid(axis="y", ls="--", alpha=0.3)

    # Panel (d): Target-Domain Source-Prototype Geometry Preservation (Spearman rho vs Native DINOv2-L24)
    ax = axes[1, 1]
    anc_keys = [
        ("specpro_noanc_cxcywh_s2_best", "No Anchor\n(w/o Skip)"),
        ("specpro_unreganc_cxcywh_s2_best", "Linear Anchor\n(Unreg.)"),
        ("main_ckpt", "Ortho-Reg\n(Haar)"),
        ("specpro_rgbconv_cxcywh_s2_best", "Ortho-Reg\n(RGB-Conv)"),
    ]
    xa = np.arange(len(anc_keys))
    sp_dior = [d["anchor_geometry"]["dior"][k]["spearman_vs_l24"] for k, _ in anc_keys]
    sp_aitod = [d["anchor_geometry"]["aitod"][k]["spearman_vs_l24"] for k, _ in anc_keys]
    w2 = 0.34
    r1 = ax.bar(xa - w2 / 2, sp_dior, w2, label="DIOR (200 Imgs, Target)", color="#2563EB")
    r2 = ax.bar(xa + w2 / 2, sp_aitod, w2, label="AI-TOD-v2 (200 Imgs, Target)", color="#059669")
    for b in list(r1) + list(r2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.016, f"{b.get_height():.3f}", ha="center", fontsize=8.0)
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in anc_keys], fontsize=8.5)
    ax.set_ylim(0, 0.94)
    ax.set_ylabel(r"Pairwise Cosine Spearman $\rho_S$ vs. Native L24")
    ax.set_title("(d) Target-Domain Cosine Geometry Preservation", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.3)

    plt.tight_layout(h_pad=1.6, w_pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig1_root_cause_diagnostics.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved strictly controlled 2x2 fig1_root_cause_diagnostics")


if __name__ == "__main__":
    main()
