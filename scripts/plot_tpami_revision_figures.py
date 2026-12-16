"""Generate updated Fig. 4 (5-seed main benchmarks from unified_* and ctrl5_specprorpn_cxcywh_*)
and Fig. 6 (5-seed paired discriminative ablations, unified optimization-matched masking,
and RTX 4090 resolution-speed frontier from res_scaling_cxcywh.json).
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
    "font.size": 12.0,
    "axes.titlesize": 13.2,
    "axes.labelsize": 12.2,
    "xtick.labelsize": 11.4,
    "ytick.labelsize": 11.4,
    "legend.fontsize": 10.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures")


def _load(name):
    p = os.path.join(RES_DIR, name)
    return json.load(open(p, "r")) if os.path.exists(p) else None


def plot_fig4_benchmarks():
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=300)
    shots = ["1", "5", "10"]
    x = np.arange(len(shots))

    ds_cfg = [
        ("dior", "(a) DIOR (5,000 Test Imgs, 5 Seeds)"),
        ("aitod", "(b) AI-TOD-v2 Tiny (2,804 Imgs, 5 Seeds)"),
        ("dota", "(c) DOTA-v1.0 HBB (458 Scenes, 5 Seeds)"),
    ]

    for ax, (ds, title) in zip(axes, ds_cfg):
        ctrl = _load(f"ctrl5_{ds}.json")
        ctrl_sp = _load(f"ctrl5_specprorpn_cxcywh_{ds}.json")
        defrcn = _load(f"modern_defrcn_faithful_{ds}.json")
        cdvito = _load(f"modern_cdvito_{ds}.json")
        u_tf = _load(f"unified_tfabl_{ds}.json")
        u_ft = _load(f"unified_ft_{ds}.json")

        if defrcn:
            ys = [defrcn["shots"][s]["mean"]["AP"] for s in shots]
            ax.plot(x, ys, "v:", color="#64748B", lw=1.6, ms=5.8,
                    label="DeFRCN-style R50+PCB")
        if ctrl and "methods" in ctrl and "native_coco_rpn" in ctrl["methods"]:
            ys = [ctrl["methods"]["native_coco_rpn"]["shots"][s]["mean"]["AP"] for s in shots]
            ax.plot(x, ys, "o--", color="#94A3B8", lw=1.6, ms=5.5,
                    label="Native DINOv2 + COCO-RPN")
        if ctrl_sp and "methods" in ctrl_sp:
            for mk, mlbl, mst, mcol in [
                ("anyup_specpro_rpn", "AnyUp + SpecPro-RPN", "P-.", "#EA580C"),
                ("native_specpro_rpn", "Native DINOv2 + SpecPro-RPN", "^-.", "#7C3AED"),
            ]:
                if mk in ctrl_sp["methods"]:
                    ys = [ctrl_sp["methods"][mk]["shots"][s]["mean"]["AP"] for s in shots]
                    ax.plot(x, ys, mst, color=mcol, lw=1.6, ms=5.6, label=mlbl)
        if cdvito:
            y_dv = [cdvito["devit_tf"]["shots"][s]["mean"]["AP"] for s in shots]
            y_cv = [cdvito["cdvito_ft"]["shots"][s]["mean"]["AP"] for s in shots]
            ax.plot(x, y_dv, "s--", color="#0EA5E9", lw=1.8, ms=5.6,
                    label="SimpleFPN-TF Ctrl (DE-ViT)")
            ax.plot(x, y_cv, "s-", color="#D97706", lw=2.0, ms=6.0,
                    label="SimpleFPN-FT Ctrl (CD-ViTO)")
        if u_tf and u_ft:
            tf_s = u_tf["summary"]
            ft_s = u_ft["summary"]
            y_tf = [tf_s[f"tf_{s}s"]["AP"] for s in shots]
            e_tf = [tf_s[f"tf_{s}s"]["AP_std"] for s in shots]
            ax.errorbar(x, y_tf, yerr=e_tf, fmt="D-", color="#1D4ED8", lw=2.3, ms=6.2,
                        capsize=3, label="SpecPro-Net-TF (Ours)")
            y_ft = [tf_s["tf_1s"]["AP"], ft_s["ft_proto_5s"]["AP"], ft_s["ft_proto_10s"]["AP"]]
            e_ft = [tf_s["tf_1s"]["AP_std"], ft_s["ft_proto_5s"]["AP_std"], ft_s["ft_proto_10s"]["AP_std"]]
            ax.errorbar(x, y_ft, yerr=e_ft, fmt="*-", color="#059669", lw=2.6, ms=8.8,
                        capsize=3, label="SpecPro-Net-FT (Proto-Mask)")

        ax.set_xticks(x)
        ax.set_xticklabels(["1-Shot", "5-Shot", "10-Shot"])
        ax.set_ylabel("mAP (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, ls="--", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=12.0,
        columnspacing=1.1,
        handlelength=2.2,
    )
    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig4_full_benchmark_and_ablations.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved updated fig4_full_benchmark_and_ablations")


def plot_fig6_sensitivity_and_pareto():
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.45), dpi=300)

    r_dior = _load("retrained_5seed_dior.json")
    r_aitod = _load("retrained_5seed_aitod.json")
    r_dota = _load("retrained_5seed_dota.json")
    ft_dior = _load("unified_ft_dior.json")
    ft_aitod = _load("unified_ft_aitod.json")
    ft_dota = _load("unified_ft_dota.json")
    res_sc = _load("res_scaling_cxcywh.json")

    # Panel (a): 5-Seed Discriminative Architecture Controls (5-shot TF APt across all 3 benchmarks)
    ax = axes[0]
    models = [
        ("noanc_cxcywh", "No Anc\n[A]"),
        ("haar_ltrb_legacy", "LTRB\n[B]"),
        ("unreganc_cxcywh", "Unreg.\n[A]"),
        ("rgbconv_cxcywh", "RGB-Conv\n[A]"),
        ("haar_cxcywh", "Haar\n[A]"),
    ]
    xm = np.arange(len(models))
    w = 0.27
    d_apt = [float(np.mean([x["APt"] for x in r_dior["models"][k]["tf"]["5"]["runs"]])) for k, _ in models]
    a_apt = [float(np.mean([x["APt"] for x in r_aitod["models"][k]["tf"]["5"]["runs"]])) for k, _ in models]
    do_apt = [float(np.mean([x["APt"] for x in r_dota["models"][k]["tf"]["5"]["runs"]])) for k, _ in models]
    ax.bar(xm - w, d_apt, w, label="DIOR", color="#1D4ED8")
    ax.bar(xm, a_apt, w, label="AI-TOD-v2", color="#D97706")
    ax.bar(xm + w, do_apt, w, label="DOTA-v1.0", color="#059669")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=11.4)
    ax.set_ylim(0, max(a_apt) * 1.24)
    ax.set_ylabel("5-Shot Tiny APt (%)", fontsize=12.2)
    ax.set_title("(a) Stem, Anchor & Box Head", fontsize=13.2, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=11.0)
    ax.grid(axis="y", ls="--", alpha=0.3)

    # Panel (b): Optimization-Matched Pure Masking Comparison (Locked LR & RPN weight, Fixed 0.5 Fusion, 5 Seeds)
    ax = axes[1]
    fams = [
        ("ft_none_5s", "Naive\nFT"),
        ("ft_uniform_5s", "Fixed-\nThr."),
        ("ft_proto_5s", "Proto-\nMask"),
        ("ft_spa_5s", "SPA\n(Int.)"),
    ]
    xf = np.arange(len(fams))
    fd = [ft_dior["summary"][k]["AP"] for k, _ in fams]
    fa = [ft_aitod["summary"][k]["AP"] for k, _ in fams]
    fdo = [ft_dota["summary"][k]["AP"] for k, _ in fams]
    ax.bar(xf - w, fd, w, label="DIOR", color="#1D4ED8")
    ax.bar(xf, fa, w, label="AI-TOD-v2", color="#EA580C")
    ax.bar(xf + w, fdo, w, label="DOTA-v1.0", color="#047857")
    ax.set_xticks(xf)
    ax.set_xticklabels([lbl for _, lbl in fams], fontsize=11.4)
    ax.set_ylim(0, max(fd) * 1.24)
    ax.set_ylabel("5-Shot FT mAP (%)", fontsize=12.2)
    ax.set_title("(b) Opt.-Matched Masking", fontsize=13.2, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", ncol=3, columnspacing=0.8, handletextpad=0.35, fontsize=10.2)
    ax.grid(axis="y", ls="--", alpha=0.3)

    # Panel (c): Strictly Same-Hardware (Single RTX 4090) 5-Head Resolution Scaling Curve
    ax = axes[2]
    if res_sc and "datasets" in res_sc:
        res_list = sorted([int(r) for r in res_sc["datasets"].get("dior", {}).keys()])
        fps_d = [res_sc["datasets"]["dior"][str(r)]["efficiency"]["fps"] for r in res_list]
        ap_d = [res_sc["datasets"]["dior"][str(r)]["metrics"]["mean"]["AP"] for r in res_list]
        ax.plot(fps_d, ap_d, "o-", color="#1D4ED8", lw=2.4, ms=7.2, label="DIOR AP (5-Head)")
        for r, fx, ay in zip(res_list, fps_d, ap_d):
            ox, oy = (-18, -18) if r == 1120 else ((5, -16) if r == 896 else ((-10, 9) if r == 672 else (-26, 12)))
            ax.annotate(f"{r}px", (fx, ay), textcoords="offset points", xytext=(ox, oy),
                        fontsize=11.0, fontweight="bold", color="#1E3A8A")
        res_list_a = sorted([int(r) for r in res_sc["datasets"].get("aitod", {}).keys()])
        fps_a = [res_sc["datasets"]["aitod"][str(r)]["efficiency"]["fps"] for r in res_list_a]
        aps_a = [res_sc["datasets"]["aitod"][str(r)]["metrics"]["mean"]["APs"] for r in res_list_a]
        ax.plot(fps_a, aps_a, "s-", color="#D97706", lw=2.3, ms=6.8, label="AI-TOD APs (5-Head)")

    ax.set_ylim(-0.4, 16.4)
    ax.margins(x=0.14)
    ax.set_xlabel("Throughput (FPS, RTX 4090)", fontsize=12.0)
    ax.set_ylabel("5-Shot mAP / APs (%)", fontsize=12.2)
    ax.set_title("(c) 5-Head Resolution Scaling", fontsize=13.2, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#E2E8F0",
              loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=10.8)
    ax.grid(True, ls="--", alpha=0.3)

    plt.tight_layout(w_pad=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig6_sensitivity_and_pareto.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved updated fig6_sensitivity_and_pareto")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    plot_fig4_benchmarks()
    plot_fig6_sensitivity_and_pareto()


if __name__ == "__main__":
    main()
