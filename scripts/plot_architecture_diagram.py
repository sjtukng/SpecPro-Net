"""Publication-grade IEEE TPAMI Classic Scientific Vector architecture diagram
for SpecPro-Net (Fig. 2: figures/fig_arch_specpro.{pdf,png}).

Strictly aligned with SpecPro-Net v12.0:
  - Upper architecture canvas:
      1. Input Aerial RGB + Dual-Stream Encoding:
         Frozen DINOv2-L/14 (304.37M, s=14, F_12 & F_24 2.5D token slabs) +
         3-Stage 2D Haar DWT SpecStem (2.29M, LL/LH/HL/HH subbands -> H_2..4 pyramid, s={4,8,16})
      2. FSC-Upsampler & Gram-Regularized L24 Anchor:
         Top-Down VFM FPN (P_5, P_4) + Semantic-Gated Fusion (G_l otimes H'_l -> P_l, P_4->P_2) +
         Gram-Reg. L24 Anchor Skip (M_l = Norm_2(Interp(W_anc F_24) + alpha_res SemHead(P_l)), Eq. 14)
      3. Proposals & Sparse-Safe Adaptation:
         Signed cxcywh NWD-FCOS (strides {4,8,16,32}, Tiny Rule 1.5 s_l, OOB signed center offset schematic,
         IoU-NWD quality) + Optional BoxRefine MLP + Target Adaptation Switch (K=1 TF vs. K>=5 Proto-Mask)
      4. Dual-Space Decontaminated Recognition:
         LRD-Proto Bottom-60% Ring Filter (7x7 / 11x11 k=58/96 pre-refined M_l; 5x5 / 9x9 k=43/72 post-refined F_24) +
         Equal-0.5 Dual-Space Matching (Eqs. 11-12) + Foreground-Gated Detections (Eq. 13, tau=18, NMS 0.50)
  - Dedicated horizontal feature bus channel (zero panel-border crossings, explicit F_24 + M_l junction)
  - Lower 3-phase lifecycle strip: (A) Source Pretraining -> (B) Support Adaptation -> (C) Single-Pass Query Inference
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Circle,
    Rectangle,
    Arc,
)


def set_tpami_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#334155", lw=1.4, rad=0.11, alpha=1.0, ls="-", zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def tag_pill(ax, x_right, y_top, txt, fc="#E2E8F0", ec="#475569", tc="#1E293B",
             w=0.78, h=0.23, fs=8.8, zorder=8):
    """Crisp top-right module trainability badge."""
    rbox(ax, x_right - w, y_top - h, w, h, fc=fc, ec=ec, lw=0.95, rad=0.06, zorder=zorder)
    ax.text(x_right - w / 2.0, y_top - h / 2.0, txt, ha="center", va="center",
            fontsize=fs, fontweight="bold", color=tc, zorder=zorder + 1)


def legend_pill(ax, cx, cy, txt, fc, ec, tc, w=1.16, h=0.28, fs=9.6, zorder=8):
    rbox(ax, cx - w / 2.0, cy - h / 2.0, w, h, fc=fc, ec=ec, lw=1.15, rad=0.07, zorder=zorder)
    ax.text(cx, cy, txt, ha="center", va="center",
            fontsize=fs, fontweight="bold", color=tc, zorder=zorder + 1)


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.6, ls="-", rad=0.0,
          style="-|>", ms=11.0, zorder=7):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style, mutation_scale=ms,
        linewidth=lw, linestyle=ls, color=color,
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def ortho(ax, pts, color="#334155", lw=1.6, ls="-", ms=11.0, start_dot=False, zorder=7):
    if start_dot:
        c = Circle(pts[0], 0.044, facecolor=color, edgecolor="#FFFFFF", lw=0.7, zorder=zorder + 1)
        ax.add_patch(c)
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1],
          color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


def op_node(ax, cx, cy, sym, fc="#FFFFFF", ec="#1D4ED8", tc="#1E3A8A", r=0.165, fs=12.0, zorder=8):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, lw=1.5, zorder=zorder)
    ax.add_patch(c)
    ax.text(cx, cy, sym, ha="center", va="center",
            fontsize=fs, fontweight="bold", color=tc, zorder=zorder + 1)


def draw_aerial_input_card(ax, x, y, w, h, zorder=3):
    """Input RGB card with clean vector aerial scene & tiny target cues."""
    rbox(ax, x, y, w, h, fc="#F8FAFC", ec="#475569", lw=1.45, rad=0.10, zorder=zorder)
    ax.text(x + w / 2.0, y + h - 0.21, "Input RGB", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#0F172A", zorder=zorder + 1)

    tx, ty, tw, th = x + 0.14, y + 0.64, w - 0.28, 0.72
    rbox(ax, tx, ty, tw, th, fc="#E2E8F0", ec="#64748B", lw=1.0, rad=0.04, zorder=zorder + 1)
    for gx in np.linspace(tx, tx + tw, 5)[1:-1]:
        ax.plot([gx, gx], [ty, ty + th], color="#CBD5E1", lw=0.65, zorder=zorder + 2)
    for gy in np.linspace(ty, ty + th, 4)[1:-1]:
        ax.plot([tx, tx + tw], [gy, gy], color="#CBD5E1", lw=0.65, zorder=zorder + 2)
    ax.plot([tx + 0.07, tx + tw - 0.08], [ty + 0.12, ty + th - 0.10],
            color="#94A3B8", lw=2.2, alpha=0.65, solid_capstyle="round", zorder=zorder + 2)
    for bx, by, bw, bh, bc in [
        (tx + 0.15, ty + 0.42, 0.16, 0.14, "#0284C7"),
        (tx + 0.43, ty + 0.27, 0.15, 0.13, "#059669"),
        (tx + 0.70, ty + 0.46, 0.16, 0.14, "#D97706"),
    ]:
        ax.add_patch(Rectangle((bx, by), bw, bh, facecolor="none", edgecolor=bc, lw=1.25, zorder=zorder + 3))

    ax.text(x + w / 2.0, y + 0.31, "Src: 448/672\nEval: 896 px",
            ha="center", va="center", fontsize=9.7, color="#334155", linespacing=1.22, zorder=zorder + 1)


def draw_vit_slab(ax, x, y, w, h, dx=0.055, dy=0.045, n=3, fc="#C7D2FE", ec="#3730A3",
                  label="", sub="", tc="#1E1B4B", zorder=4):
    """2.5D stacked ViT coarse token map with subtle patch-grid lines on front face."""
    for k in range(n - 1, -1, -1):
        ox, oy = x + k * dx, y + k * dy
        alp = 1.0 if k == 0 else (0.78 if k == 1 else 0.56)
        rbox(ax, ox, oy, w, h, fc=fc, ec=ec, lw=1.2, rad=0.05, alpha=alp, zorder=zorder + (n - k) * 0.1)
    for frac in (0.25, 0.50, 0.75):
        ax.plot([x + w * frac, x + w * frac], [y + 0.03, y + h - 0.03],
                color=ec, lw=0.45, alpha=0.20, zorder=zorder + 1)
        ax.plot([x + 0.03, x + w - 0.03], [y + h * frac, y + h * frac],
                color=ec, lw=0.45, alpha=0.20, zorder=zorder + 1)
    if sub:
        ax.text(x + w / 2.0, y + h * 0.65, label, ha="center", va="center",
                fontsize=10.6, fontweight="bold", color=tc, zorder=zorder + 2)
        ax.text(x + w / 2.0, y + h * 0.24, sub, ha="center", va="center",
                fontsize=9.0, color=tc, zorder=zorder + 2)
    else:
        ax.text(x + w / 2.0, y + h / 2.0, label, ha="center", va="center",
                fontsize=10.6, fontweight="bold", color=tc, zorder=zorder + 2)


def draw_haar_subbands(ax, x, y, s, zorder=5):
    """4-quadrant 2D Haar DWT tile (LL, LH, HL, HH) with subtle directional frequency cues."""
    hs = s / 2.0
    cells = [
        (0, hs, "#CCFBF1", "#0F766E", "LL", "low"),
        (hs, hs, "#99F6E4", "#0F766E", "LH", "h"),
        (0, 0, "#99F6E4", "#0F766E", "HL", "v"),
        (hs, 0, "#5EEAD4", "#115E59", "HH", "d"),
    ]
    for ox, oy, fc, tc, lbl, mode in cells:
        cx0, cy0 = x + ox, y + oy
        ax.add_patch(Rectangle((cx0, cy0), hs, hs, facecolor=fc, edgecolor="#0F766E", lw=1.15, zorder=zorder))
        if mode == "h":
            for f in (0.24, 0.76):
                ax.plot([cx0 + 0.05, cx0 + hs - 0.05], [cy0 + hs * f, cy0 + hs * f],
                        color="#0F766E", lw=0.6, alpha=0.28, zorder=zorder + 0.5)
        elif mode == "v":
            for f in (0.22, 0.78):
                ax.plot([cx0 + hs * f, cx0 + hs * f], [cy0 + 0.05, cy0 + hs - 0.05],
                        color="#0F766E", lw=0.6, alpha=0.28, zorder=zorder + 0.5)
        elif mode == "d":
            ax.plot([cx0 + 0.05, cx0 + hs - 0.05], [cy0 + 0.05, cy0 + hs - 0.05],
                    color="#0F766E", lw=0.6, alpha=0.25, zorder=zorder + 0.5)
        ax.text(cx0 + hs / 2.0, cy0 + hs / 2.0, lbl, ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=tc, zorder=zorder + 1)


def draw_multiscale_pyramid(ax, x, y, w, h, zorder=4):
    """3-level 2.5D multi-scale Haar pyramid stack H_2 (s=4), H_3 (s=8), H_4 (s=16)."""
    levels = [
        (x + 0.22, y + 0.24, w * 0.64, h * 0.60, "#5EEAD4", "#0F766E"),
        (x + 0.11, y + 0.12, w * 0.76, h * 0.70, "#99F6E4", "#0F766E"),
        (x + 0.00, y + 0.00, w * 0.88, h * 0.80, "#CCFBF1", "#0F766E"),
    ]
    for lx, ly, lw_i, lh_i, fc, ec in levels:
        rbox(ax, lx, ly, lw_i, lh_i, fc=fc, ec=ec, lw=1.15, rad=0.05, zorder=zorder)
    fw, fh = w * 0.88, h * 0.80
    ax.text(x + fw / 2.0, y + fh * 0.63, r"$\mathbf{H}_{2..4}$", ha="center", va="center",
            fontsize=10.4, fontweight="bold", color="#134E4A", zorder=zorder + 2)
    ax.text(x + fw / 2.0, y + fh * 0.24, "3 Levels", ha="center", va="center",
            fontsize=8.5, color="#115E59", zorder=zorder + 2)


def draw_oob_diagram(ax, x, y, w, h, zorder=5):
    """Geometry schematic: tiny GT box strictly between stride grid points + OOB signed offset."""
    rbox(ax, x, y, w, h, fc="#FFFBEB", ec="#D97706", lw=1.15, rad=0.07, zorder=zorder)
    gx_list = [x + w * 0.20, x + w * 0.46, x + w * 0.72]
    gy_list = [y + h * 0.17, y + h * 0.41, y + h * 0.65]
    for gx in gx_list:
        for gy in gy_list:
            ax.plot(gx, gy, "+", ms=4.4, mew=0.9, color="#94A3B8", zorder=zorder + 1)

    bx, by, bw, bh = x + w * 0.53, y + h * 0.47, w * 0.29, h * 0.23
    ax.add_patch(Rectangle((bx, by), bw, bh, facecolor="#FDE68A", edgecolor="#B45309",
                           lw=1.35, ls="--", zorder=zorder + 2))
    cx_gt, cy_gt = bx + bw * 0.50, by + bh * 0.50
    ax.plot(cx_gt, cy_gt, "+", ms=4.0, mew=1.05, color="#92400E", zorder=zorder + 3)

    px, py = gx_list[1], gy_list[1]
    arc = Arc((cx_gt, cy_gt), w * 0.62, h * 0.52, angle=0, theta1=175, theta2=285,
              color="#D97706", lw=0.95, ls=":", zorder=zorder + 2)
    ax.add_patch(arc)
    ax.plot(px, py, "o", ms=4.8, color="#DC2626", zorder=zorder + 4)
    arrow(ax, px, py, cx_gt, cy_gt, color="#DC2626", lw=1.5, ms=8.2, zorder=zorder + 5)

    ax.text(x + w * 0.50, y + h * 0.87, "OOB Rule", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#92400E", zorder=zorder + 4)


def draw_lrd_ring_diagram(ax, x, y, w, h, zorder=5):
    """11x11 outer ring + 5x5 exclusion border + core f_raw + rejected red clutter vs kept 60% green BG."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#ECFDF5", edgecolor="#047857", lw=1.35, zorder=zorder))
    for frac in (0.2, 0.4, 0.6, 0.8):
        ax.plot([x + w * frac, x + w * frac], [y, y + h], color="#A7F3D0", lw=0.5, zorder=zorder + 0.2)
        ax.plot([x, x + w], [y + h * frac, y + h * frac], color="#A7F3D0", lw=0.5, zorder=zorder + 0.2)
    ew, eh = w * 0.54, h * 0.52
    ex0, ey0 = x + (w - ew) / 2.0, y + (h - eh) / 2.0
    ax.add_patch(Rectangle((ex0, ey0), ew, eh, facecolor="#F8FAFC", edgecolor="#64748B",
                           lw=0.9, ls="--", zorder=zorder + 1))
    cw, ch = w * 0.38, h * 0.36
    cx0, cy0 = x + (w - cw) / 2.0, y + (h - ch) / 2.0
    ax.add_patch(Rectangle((cx0, cy0), cw, ch, facecolor="#DBEAFE", edgecolor="#1D4ED8",
                           lw=1.35, zorder=zorder + 2))
    ax.text(x + w / 2.0, y + h / 2.0, r"$\mathbf{f}_{\mathrm{raw}}$", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color="#1E3A8A", zorder=zorder + 3)

    for nx, ny in [(x + w * 0.14, y + h * 0.84), (x + w * 0.86, y + h * 0.82), (x + w * 0.85, y + h * 0.17)]:
        ax.add_patch(Circle((nx, ny), 0.070, facecolor="#FEE2E2", edgecolor="#DC2626", lw=1.05, zorder=zorder + 3))
        ax.plot([nx - 0.032, nx + 0.032], [ny - 0.032, ny + 0.032], color="#B91C1C", lw=1.2, zorder=zorder + 4)
        ax.plot([nx - 0.032, nx + 0.032], [ny + 0.032, ny - 0.032], color="#B91C1C", lw=1.2, zorder=zorder + 4)

    for bx, by in [
        (x + w * 0.14, y + h * 0.17),
        (x + w * 0.13, y + h * 0.50),
        (x + w * 0.50, y + h * 0.87),
        (x + w * 0.50, y + h * 0.13),
        (x + w * 0.87, y + h * 0.50),
    ]:
        ax.add_patch(Circle((bx, by), 0.056, facecolor="#34D399", edgecolor="#047857", lw=1.0, zorder=zorder + 3))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(root, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    set_tpami_rc()
    fig, ax = plt.subplots(figsize=(16.6, 7.25), dpi=300)
    ax.set_xlim(0, 16.6)
    ax.set_ylim(0, 7.25)
    ax.axis("off")

    # ==========================================================================
    # OUTER ARCHITECTURE FRAME (y=1.42..7.14) & HEADER BAR
    # ==========================================================================
    rbox(ax, 0.10, 1.42, 16.40, 5.72, fc="#FFFFFF", ec="#CBD5E1", lw=1.25, rad=0.14, zorder=0)
    ax.plot([0.24, 16.36], [6.64, 6.64], color="#E2E8F0", lw=1.0, zorder=1)

    ax.text(
        0.28, 6.89,
        "SpecPro-Net  |  Frozen DINOv2-L/14: 304.37M  |  Src-Train: 15.18M  |  Total: 319.55M",
        ha="left", va="center", fontsize=10.8, fontweight="bold", color="#0F172A", zorder=3,
    )

    # Functional Top-Right Parameter Status Legend (generous clearance from title!)
    legend_pill(ax, 11.88, 6.89, "FROZEN", fc="#E2E8F0", ec="#475569", tc="#1E293B", w=1.12, h=0.28, fs=9.5)
    legend_pill(ax, 13.28, 6.89, "SRC ONLY", fc="#CCFBF1", ec="#0F766E", tc="#134E4A", w=1.32, h=0.28, fs=9.5)
    legend_pill(ax, 15.08, 6.89, "SRC + K>=5 FT", fc="#FEE2E2", ec="#DC2626", tc="#991B1B", w=1.88, h=0.28, fs=9.5)

    # ==========================================================================
    # STAGE 1: INPUT RGB & DUAL-STREAM ENCODING (x=0.22..4.02, y=1.96..6.48)
    # ==========================================================================
    draw_aerial_input_card(ax, 0.22, 3.34, 1.26, 1.74, zorder=3)

    # 1A. Frozen DINOv2-L/14
    rbox(ax, 1.74, 4.64, 2.30, 1.84, fc="#EEF2FF", ec="#3730A3", lw=1.5, rad=0.11, zorder=2)
    tag_pill(ax, 3.96, 6.40, "FROZEN", fc="#E2E8F0", ec="#475569", tc="#1E293B", w=0.72, h=0.22, fs=8.3)
    ax.text(1.86, 6.28, "DINOv2-L/14", ha="left", va="center",
            fontsize=10.2, fontweight="bold", color="#1E1B4B", zorder=4)
    ax.text(2.89, 5.90, "304.37M | s=14, 1024-D", ha="center", va="center",
            fontsize=9.5, color="#312E81", zorder=4)
    draw_vit_slab(ax, 1.90, 4.80, 0.82, 0.74, fc="#C7D2FE", ec="#4338CA",
                  label=r"$\mathbf{F}_{12}$", sub="Blk 12", tc="#1E1B4B")
    draw_vit_slab(ax, 2.96, 4.80, 0.82, 0.74, fc="#A5B4FC", ec="#3730A3",
                  label=r"$\mathbf{F}_{24}$", sub="Blk 24", tc="#1E1B4B")

    # 1B. 3-Stage 2D Haar DWT SpecStem
    rbox(ax, 1.74, 1.96, 2.30, 2.00, fc="#F0FDFA", ec="#0F766E", lw=1.5, rad=0.11, zorder=2)
    tag_pill(ax, 3.96, 3.88, "SRC ONLY", fc="#CCFBF1", ec="#0F766E", tc="#134E4A", w=0.84, h=0.22, fs=8.3)
    ax.text(1.86, 3.76, "Haar Stem", ha="left", va="center",
            fontsize=10.2, fontweight="bold", color="#134E4A", zorder=4)
    ax.text(2.89, 3.38, "2.29M | s = {4, 8, 16}", ha="center", va="center",
            fontsize=9.5, color="#115E59", zorder=4)
    draw_haar_subbands(ax, 1.90, 2.14, 0.90, zorder=4)
    draw_multiscale_pyramid(ax, 2.96, 2.14, 0.90, 0.92, zorder=4)

    # Orthogonal fork from Input RGB to both encoders
    ortho(ax, [(1.48, 4.28), (1.61, 4.28), (1.61, 5.56), (1.74, 5.56)],
          color="#3730A3", lw=1.65, start_dot=True)
    ortho(ax, [(1.48, 4.12), (1.61, 4.12), (1.61, 2.96), (1.74, 2.96)],
          color="#0F766E", lw=1.65, start_dot=True)

    # ==========================================================================
    # STAGE 2: FSC-UPSAMPLER & L24 ANCHOR (x=4.32..8.24, y=1.96..6.48)
    # ==========================================================================
    rbox(ax, 4.32, 1.96, 3.92, 4.52, fc="#F8FAFC", ec="#94A3B8", lw=1.25, rad=0.13, zorder=1)
    ax.text(4.46, 6.28, "2. FSC-Upsampler & Anchor", ha="left", va="center",
            fontsize=10.4, fontweight="bold", color="#1E3A8A", zorder=3)
    tag_pill(ax, 8.16, 6.40, "SRC+FT", fc="#FEE2E2", ec="#DC2626", tc="#991B1B", w=0.74, h=0.22, fs=8.3)

    # 2A. Top-Down VFM FPN
    rbox(ax, 4.48, 5.10, 3.60, 0.92, fc="#DBEAFE", ec="#1D4ED8", lw=1.45, rad=0.09, zorder=3)
    ax.text(6.28, 5.74, "Top-Down VFM FPN", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.text(6.28, 5.35, r"Mix $(\mathbf{F}_{24}, \mathbf{F}_{12}) \rightarrow \mathbf{S}_{\mathrm{VFM}};\ \mathrm{Interp}(\mathbf{S}_{\mathrm{VFM}}) \rightarrow \hat{\mathbf{P}}_4$",
            ha="center", va="center", fontsize=8.8, color="#1E40AF", zorder=4)

    # 2B. Semantic-Gated Fusion
    rbox(ax, 4.48, 3.58, 3.60, 1.24, fc="#FFFFFF", ec="#0F766E", lw=1.45, rad=0.09, zorder=3)
    ax.text(6.28, 4.60, r"Semantic-Gated Fusion ($P_4 \rightarrow P_2$)", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#0F766E", zorder=4)
    op_node(ax, 4.78, 3.98, r"$\odot$", fc="#CCFBF1", ec="#0F766E", tc="#134E4A", r=0.165, fs=12.0)
    ax.text(6.54, 3.98, r"$\mathbf{P}_\ell = \mathcal{R}_\ell([\hat{\mathbf{P}}_\ell,\ \mathbf{G}_\ell \odot \mathbf{H}'_\ell])$  ($s{=}4,8,16$)" + "\n" + r"$\mathbf{P}_5 = \mathrm{Down}_2(\mathbf{P}_4)$  ($s{=}32$)",
            ha="center", va="center", fontsize=8.3, color="#1E293B", linespacing=1.28, zorder=4)

    # 2C. Gram-Reg. L24 Anchor
    rbox(ax, 4.48, 2.08, 3.60, 1.24, fc="#F5F3FF", ec="#6D28D9", lw=1.45, rad=0.09, zorder=3)
    ax.text(6.28, 3.10, r"Gram-Reg. L24 Anchor ($\mathbf{M}_\ell$)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#4C1D95", zorder=4)
    op_node(ax, 4.76, 2.50, "+", fc="#EDE9FE", ec="#6D28D9", tc="#4C1D95", r=0.16, fs=12.4)
    ax.text(6.50, 2.50, r"$\mathrm{Norm}_2(\mathrm{Interp}(\mathbf{W}_{\mathrm{anc}}\mathbf{F}_{24}) + \alpha_{\mathrm{res}}\,\mathrm{Sem}(\mathbf{P}_\ell))$" + "\nOrtho Init + Gram Align (Eq. 14)",
            ha="center", va="center", fontsize=8.4, color="#3B0764", linespacing=1.28, zorder=4)

    # Stage 1 -> Stage 2 non-colliding lanes with crisp white bridge gap
    arrow(ax, 4.04, 5.56, 4.48, 5.56, color="#3730A3", lw=1.65)
    # F_24 skip goes down in lane x=4.14 (and also taps straight down to bottom feature bus!)
    ortho(ax, [(3.42, 4.64), (3.42, 4.34), (4.14, 4.34), (4.14, 2.50), (4.48, 2.50)],
          color="#6D28D9", lw=1.45, ls="--", zorder=5)
    ax.text(3.76, 4.40, r"$\mathbf{F}_{24}$", ha="center", va="bottom",
            fontsize=10.0, fontweight="bold", color="#6D28D9", zorder=8)
    # White underpass halo at (4.14, 3.98) for Haar->Gate crossing
    ax.plot([4.07, 4.21], [3.98, 3.98], color="#FFFFFF", lw=4.4, zorder=6)
    ortho(ax, [(4.04, 2.80), (4.22, 2.80), (4.22, 3.98), (4.48, 3.98)],
          color="#0F766E", lw=1.65, zorder=7)

    arrow(ax, 6.28, 5.10, 6.28, 4.82, color="#1D4ED8", lw=1.55)
    arrow(ax, 6.28, 3.58, 6.28, 3.32, color="#6D28D9", lw=1.55)

    # ==========================================================================
    # STAGE 3: PROPOSALS & ADAPTATION (x=8.50..11.96, y=1.96..6.48)
    # ==========================================================================
    rbox(ax, 8.50, 1.96, 3.46, 4.52, fc="#FFFBEB", ec="#F59E0B", lw=1.3, rad=0.13, zorder=1)
    ax.text(8.66, 6.27, "3. Proposals & Adapt.", ha="left", va="center",
            fontsize=10.6, fontweight="bold", color="#92400E", zorder=3)
    tag_pill(ax, 11.88, 6.40, "SRC+FT", fc="#FEE2E2", ec="#DC2626", tc="#991B1B", w=0.78, h=0.22, fs=8.6)

    # 3A. Signed cxcywh NWD-FCOS
    rbox(ax, 8.64, 4.28, 3.18, 1.74, fc="#FFFFFF", ec="#D97706", lw=1.45, rad=0.09, zorder=3)
    ax.text(10.23, 5.80, r"Signed $\mathtt{cxcywh}$ NWD-FCOS", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#92400E", zorder=4)
    draw_oob_diagram(ax, 8.76, 4.40, 1.08, 1.16, zorder=4)
    ax.text(10.84, 4.98, "Strides {4, 8, 16, 32}\nTiny Rule (1.5 " + r"$s_\ell$" + ")\nSigned Center Off.\n0.5 IoU + 0.5 NWD",
            ha="center", va="center", fontsize=9.7, color="#451A03", linespacing=1.24, zorder=4)

    # 3B. Optional BoxRefine MLP
    rbox(ax, 8.64, 3.14, 3.18, 0.86, fc="#FFFFFF", ec="#D97706", lw=1.45, rad=0.09, zorder=3)
    ax.text(10.23, 3.74, "Optional BoxRefine MLP", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#92400E", zorder=4)
    ax.text(10.23, 3.36, r"Residual $\Delta = 0.5\tanh(\mathrm{MLP}(\mathbf{f}))$",
            ha="center", va="center", fontsize=9.8, color="#78350F", zorder=4)

    # 3C. Sparse-Safe Target Adaptation
    rbox(ax, 8.64, 2.08, 3.18, 0.84, fc="#FEF2F2", ec="#DC2626", lw=1.45, ls="--", rad=0.09, zorder=3)
    ax.text(10.23, 2.68, "Sparse-Safe Target Adapt.", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#991B1B", zorder=4)
    ax.text(10.23, 2.30, r"$K{=}1$: Frozen  |  $K{\geq}5$: Proto-Mask",
            ha="center", va="center", fontsize=9.6, color="#7F1D1D", zorder=4)

    # Orthogonal Stage 2 -> Stage 3 connector
    ortho(ax, [(8.08, 4.20), (8.36, 4.20), (8.36, 5.15), (8.64, 5.15)],
          color="#D97706", lw=1.65, start_dot=True)
    arrow(ax, 10.23, 4.28, 10.23, 4.00, color="#D97706", lw=1.55)
    arrow(ax, 9.46, 2.92, 9.46, 3.14, color="#DC2626", lw=1.35, ls="--", ms=9.5)
    arrow(ax, 11.00, 3.14, 11.00, 2.92, color="#DC2626", lw=1.35, ls="--", ms=9.5)

    # ==========================================================================
    # STAGE 4: DUAL-SPACE RECOGNITION (x=12.40..16.38, y=1.96..6.48)
    # ==========================================================================
    rbox(ax, 12.40, 1.96, 3.98, 4.52, fc="#ECFDF5", ec="#10B981", lw=1.3, rad=0.13, zorder=1)
    ax.text(14.39, 6.27, "4. Dual-Space Recognition", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#065F46", zorder=3)

    # 4A. LRD-Proto Bottom-60% Filter
    rbox(ax, 12.52, 4.16, 3.74, 1.86, fc="#FFFFFF", ec="#059669", lw=1.45, rad=0.09, zorder=3)
    ax.text(14.39, 5.80, "LRD-Proto: Bottom-60% Filter", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#065F46", zorder=4)
    draw_lrd_ring_diagram(ax, 12.64, 4.30, 1.08, 1.24, zorder=4)
    ax.text(
        14.98, 4.92,
        "Sem: 7x7, k=58/96\nL24: 5x5, k=43/72\nBottom-60% BG:\n"
        + r"$\mathrm{Norm}_2(\mathbf{f}_{\mathrm{raw}}-\lambda_{\mathrm{eff}}\gamma\hat{\mathbf{b}}_q)$",
        ha="center", va="center", fontsize=9.6, color="#064E3B", linespacing=1.24, zorder=4,
    )

    # 4B. Equal-0.5 Dual-Space Matching
    rbox(ax, 12.52, 3.08, 3.74, 0.88, fc="#FFFFFF", ec="#059669", lw=1.45, rad=0.09, zorder=3)
    ax.text(14.39, 3.72, "Equal-0.5 Dual-Space Matching", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#065F46", zorder=4)
    ax.text(14.39, 3.32, r"$S_{\mathrm{dual}} = 0.5\,a_{\mathrm{sem}}^{\mathrm{pre}} + 0.5\,a_{\mathrm{L24}}^{\mathrm{post}} - \mathrm{BG\ Pen.}$",
            ha="center", va="center", fontsize=9.7, color="#064E3B", zorder=4)

    # 4C. FG-Gated Final Detections (Eq. 13)
    rbox(ax, 12.52, 2.08, 3.74, 0.80, fc="#D1FAE5", ec="#047857", lw=1.45, rad=0.09, zorder=3)
    ax.text(14.39, 2.66, "FG-Gated Detections (Eq. 13)", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color="#064E3B", zorder=4)
    ax.text(14.39, 2.28, r"$p_{\mathrm{rpn}}^{0.5}\,\mathrm{Softmax}(18\,S_{\mathrm{dual}})\cdot\mathrm{Gate}$  |  NMS 0.50",
            ha="center", va="center", fontsize=9.6, color="#065F46", zorder=4)

    # Three crisp separated vertical bus lanes in Stage 3->4 gutter (x=12.06, 12.18, 12.30)!
    # Lane 1 (x=12.06): Pre-Ref proposals tapped cleanly from midpoint (10.23, 4.14) before BoxRefine
    ortho(ax, [(10.23, 4.14), (12.06, 4.14), (12.06, 5.32), (12.52, 5.32)],
          color="#D97706", lw=1.35, ls=":", start_dot=True)
    # Lane 2 (x=12.18): Post-Ref proposals tapped from BoxRefine output
    ortho(ax, [(11.82, 3.57), (12.18, 3.57), (12.18, 4.94), (12.52, 4.94)],
          color="#059669", lw=1.6, start_dot=True)

    arrow(ax, 14.39, 4.16, 14.39, 3.96, color="#059669", lw=1.55)
    arrow(ax, 14.39, 3.08, 14.39, 2.88, color="#047857", lw=1.55)

    # ==========================================================================
    # DEDICATED HORIZONTAL FEATURE BUS LANE (y=1.66, ZERO BORDER COLLISIONS!)
    # Explicit taps from BOTH Frozen F_24 (x=4.14) and Anchor M_l (x=6.28)!
    # ==========================================================================
    ax.plot([4.14, 4.14], [2.50, 1.66], color="#6D28D9", lw=1.45, ls="--", zorder=5)
    ax.plot([4.14, 6.28], [1.66, 1.66], color="#6D28D9", lw=1.45, ls="--", zorder=5)
    ax.add_patch(Circle((4.14, 2.50), 0.042, facecolor="#6D28D9", edgecolor="#FFFFFF", lw=0.7, zorder=8))
    # Lane 3 (x=12.30): Unified feature bus M_l + F_24 entering LRD-Proto
    ortho(
        ax,
        [(6.28, 2.08), (6.28, 1.66), (12.30, 1.66), (12.30, 4.56), (12.52, 4.56)],
        color="#6D28D9", lw=1.6, ls="-", start_dot=True, zorder=6,
    )
    ax.add_patch(Circle((6.28, 1.66), 0.044, facecolor="#6D28D9", edgecolor="#FFFFFF", lw=0.7, zorder=8))
    ax.text(
        9.36, 1.66,
        r"Anchor Maps $\mathbf{M}_\ell$ (Pre-Ref RoI, 256-D)  +  Frozen $\mathbf{F}_{24}$ (Post-Ref RoI, 1024-D)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.13,rounding_size=0.06", fc="#FAF5FF", ec="#C4B5FD", lw=0.9),
        zorder=8,
    )

    # ==========================================================================
    # BOTTOM 3-PHASE EXECUTION LIFECYCLE STRIP (y=0.10..1.26)
    # ==========================================================================
    phases = [
        (
            0.10, 0.10, 5.30, 1.16, "#EEF2FF", "#4338CA", "#1E1B4B",
            "(A) Source Pretraining (COCO-4,500 Set A)",
            r"Train 15.18M atop frozen DINOv2 ($448\rightarrow 672$ px)"
            + "\n" + r"GT boxes align $\mathbf{M}_\ell, \mathbf{F}_{24}$; jitter trains BoxRefine",
        ),
        (
            5.62, 0.10, 5.36, 1.16, "#FEF2F2", "#DC2626", "#991B1B",
            "(B) Support Adaptation (896 px)",
            r"$K{=}1$: Strictly Frozen TF  |  $K{\geq}5$: 65-Step Proto-Mask"
            + "\n" + r"Freeze Stem ($12.89\mathrm{M} + 1{,}280\,N_{\mathrm{cls}}$); Mask $(0.08, 0.38)$",
        ),
        (
            11.20, 0.10, 5.30, 1.16, "#ECFDF5", "#059669", "#064E3B",
            "(C) Single-Pass Query Inference (896 px)",
            r"One pass / image (or DOTA chip): Pool $\mathbf{M}_\ell$ (pre-ref.)"
            + "\n" + r"$\rightarrow$ BoxRefine $\rightarrow$ Pool $\mathbf{F}_{24}$ (post-ref.) $\rightarrow$ Eq. (13)",
        ),
    ]
    for px, py, pw, ph, pfc, pec, ptc, ptitle, psub in phases:
        rbox(ax, px, py, pw, ph, fc=pfc, ec=pec, lw=1.5, rad=0.11, zorder=3)
        ax.text(px + pw / 2.0, py + ph * 0.74, ptitle, ha="center", va="center",
                fontsize=10.6, fontweight="bold", color=ptc, zorder=4)
        ax.text(px + pw / 2.0, py + ph * 0.31, psub, ha="center", va="center",
                fontsize=9.8, color="#1E293B", linespacing=1.24, zorder=4)

    arrow(ax, 5.42, 0.68, 5.60, 0.68, color="#475569", lw=1.75, ms=11.5)
    arrow(ax, 11.00, 0.68, 11.18, 0.68, color="#475569", lw=1.75, ms=11.5)

    pdf_path = os.path.join(fig_dir, "fig_arch_specpro.pdf")
    png_path = os.path.join(fig_dir, "fig_arch_specpro.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved canonical TPAMI Fig. 2:", pdf_path, png_path)


if __name__ == "__main__":
    main()
