# SpecPro-Net: High-Resolution Proposals and Dual-Space Recognition for Cross-Domain Few-Shot Small Object Detection

Official PyTorch implementation and verified experimental provenance for **SpecPro-Net**, submitted to *IEEE Transactions on Image Processing*.

**Authors:** Feng Jiang\*, Zhipeng Ye, and Lili Zhou  
*School of Computer Science and Engineering & School of Electronic and Electrical Engineering, Taizhou Institute of Science and Technology, NJUST, Taizhou 225300, China.*  
(\* Corresponding author)

---

## Overview

![SpecPro-Net Architecture](assets/fig_arch_specpro.png)

**SpecPro-Net** is a vision-only cross-domain few-shot object detector built atop a frozen **DINOv2-ViT-L/14** backbone (`304.37M` frozen parameters) with `15.18M` source-trainable parameters (`319.55M` total; `12.89M` adapted at `K >= 5` with a frozen stem), trained with additional detection supervision from `4,500` COCO `val2017` images without external universal proposal networks or segmentation cascades.

Key components:
- **FSC-Upsampler & Gram-Regularized L24 Anchor** (`src/specpro_net.py`): Fuses stride-14 DINOv2 (`F_12`, `F_24`) semantics with a high-resolution spatial-frequency stream (`SpecStem` with orthonormal 2D Haar DWT, or approximately parameter-matched `RGBConvStem` control) across strides `{4, 8, 16, 32}` and anchors prototype maps `M_l` to interpolated `W_anc F_24`.
- **Signed-Offset (`cxcywh`) NWD-FCOS Proposal Head & Optional `BoxRefine`** (`src/specpro_net.py`, `src/specpro_losses.py`): Eliminates non-negative `(l, t, r, b)` regression conflicts under relaxed tiny-box assignment (`1.5 s_l`) using unbounded signed center offsets and combined NWD–GIoU localization quality supervision.
- **LRD-Proto & Equal-0.5 Dual-Space Recognition** (`src/specpro_adapt.py`): Pools Gaussian-weighted foreground cores and bottom-60% outer-ring background tokens (`k=58/96` semantic, `k=43/72` L24) for scale- and bleed-adaptive background projection with equal-0.5 dual-space matching.
- **Sparse-Safe Adaptation (`Proto-Mask`)** (`src/specpro_adapt.py`): Keeps detector weights strictly frozen at `K = 1` and applies a static two-threshold safety mask `(p_obj >= 0.08, sim >= 0.38)` over `65` AdamW steps at `K >= 5` to suppress potentially unannotated co-occurring targets from acting as false background negatives. (The internal density-adaptive `SPA` control in `src/specpro_adapt.py` additionally masks locations where `p_obj >= tau_levels[lvl_i]`, with `tau_levels` interpolated from support-set tiny-object density `rho_tiny`.)

---

## Main Benchmark Results (5-Seed Mean ± SD, `ddof = 1`)

![5-Seed Scaling Curves](assets/fig4_full_benchmark_and_ablations.png)

All 5-seed evaluations use fixed support seeds `{42, 1234, 2023, 7, 99}` on a single RTX 4090 (`896 × 896` input; unified `pycocotools` evaluation, `max_dets=100` on DIOR, `300` on AI-TOD-v2 and DOTA-v1.0 HBB):

| Method | DIOR 5s AP / APs / APt | DIOR 10s AP / APs / APt | AI-TOD-v2 5s AP / APs / APt | AI-TOD-v2 10s AP / APs / APt | DOTA HBB 5s AP / APs / APt | DOTA HBB 10s AP / APs / APt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DeFRCN-style R50+PCB Ctrl | 4.96 / 0.23 / 0.09 | 7.01 / 0.35 / 0.08 | 0.25 / 0.26 / 0.23 | 0.28 / 0.28 / 0.20 | 1.44 / 0.16 / 0.01 | 1.84 / 0.21 / 0.02 |
| Native DINOv2 + SpecPro-RPN | 11.88 / 1.83 / 0.74 | 13.17 / 2.06 / 0.79 | 5.25 / 5.08 / 4.94 | 5.53 / 5.43 / 5.21 | 4.15 / 2.71 / 1.45 | 4.51 / 2.78 / **1.57** |
| AnyUp + SpecPro-RPN | 10.55 / 1.35 / 0.46 | 12.06 / 1.54 / 0.52 | 4.50 / 4.30 / 4.06 | 4.97 / 4.79 / 4.51 | 3.61 / 2.28 / 1.02 | 3.86 / 2.33 / 0.95 |
| SimpleFPN-TF Ctrl (DE-ViT-insp.) | 12.59 / 1.80 / 0.47 | 13.48 / 1.96 / 0.51 | 2.70 / 2.58 / 1.78 | 2.75 / 2.71 / 1.84 | 3.84 / 1.51 / 0.12 | 4.14 / 1.46 / 0.11 |
| SimpleFPN-FT Ctrl (CD-ViTO-insp.) | 16.40 / 1.58 / 0.51 | 17.87 / 1.74 / 0.55 | 2.51 / 2.37 / 1.61 | 3.30 / 3.03 / 1.83 | 8.11 / 2.11 / 0.13 | 8.32 / 2.11 / 0.16 |
| **SpecPro-Net-TF (Ours)** | 13.75 / 2.29 / **1.01** | 14.54 / 2.38 / **1.07** | 5.44 / 5.38 / **5.08** | 5.68 / 5.69 / 5.15 | 4.47 / 2.65 / 1.06 | 4.55 / 2.60 / 0.95 |
| **SpecPro-Net-FT (Proto-Mask)** | **19.05** / **2.52** / 0.96 | **19.88** / **2.57** / 1.01 | **5.67** / **5.39** / 5.00 | **6.49** / **6.14** / **5.22** | **9.01** / **3.50** / **1.46** | **8.72** / **3.32** / 1.33 |

> **Scope Notes:** Both the Haar wavelet stem (`SpecPro-Haar`) and approximately parameter-matched `RGB-Conv` stem beat `SimpleFPN-FT` on both `AP_s^COCO` and `AP_t` across all 5 support draws in all six 5/10-shot settings. Pre-adaptation, `SpecPro-Haar` improves raw tiny-object proposal recall (`<= 256 px^2`, IoU 0.50) by `+13.09–16.10 pp` over `SimpleFPN-RPN` and `+1.44–2.25 pp` over `RGB-Conv` on aerial query sets; after `Proto-Mask` adaptation, all six paired 95% confidence intervals for the overall AP difference between Haar and `RGB-Conv` include zero at the recorded precision.

---

## Repository Structure

```text
SpecPro-Net/
├── src/                                  # Core architecture, losses, and Proto-Mask adaptation
│   ├── specpro_net.py                    # SpecStem (Haar DWT), RGBConvStem, FSCUpsampler, cxcywh NWD-FCOS, BoxRefine
│   ├── specpro_losses.py                 # DINOv2 L12/L24 extractor, FCOS/NWD/GIoU, InfoNCE, L24 Gram alignment
│   └── specpro_adapt.py                  # LRD-Proto, equal-0.5 dual-space matching, Proto-Mask adaptation
├── scripts/                              # Training, 5-seed benchmarks, ablations, diagnostics & plotting
│   ├── train_coco_source.py              # Two-stage COCO-4,500 source training (448 -> 672 px)
│   ├── eval_final_unified.py             # Main 5-seed TF/FT benchmarks & masking ablations (Tables II-IV, VII, VIII)
│   ├── eval_official_dior_cxcywh.py      # Deterministic DIOR Official 5-shot split evaluation
│   ├── eval_r3_discriminative_suite.py   # Proposal recall (Table V-A), locked recognition (V-D1), StaticFusion/NoGram
│   ├── eval_r4_verification_suite.py     # Locked-proposal Proto-Mask dual-space scoring & timing audits
│   ├── eval_r5_audits.py                 # Source Set A/B audit, OOB geometry coverage & real-proto single-head timing
│   ├── eval_r7_rgb_protomask.py          # Matched Set A Haar vs. RGB-Conv under Proto-Mask (Table VII-d)
│   ├── eval_retrained_models_5seed.py    # Retrained COCO-4,500 architecture/anchor/box ablations (Table VI)
│   ├── eval_tpami_revision_suite.py      # Shared COCOeval detailed metrics & multi-seed summary utilities
│   ├── exp_controlled_masking_and_paired_abl.py # Paired Student-t stats & masking/ablation harness
│   ├── eval_resolution_scaling.py        # 448..1120 px resolution-throughput scaling (Table IX)
│   ├── eval_controlled_baselines_5seed.py# TFA-Cosine, Native/AnyUp + COCO-RPN / SpecPro-RPN controls
│   ├── train_and_eval_modern_baselines.py# SimpleFPN-TF/FT (DE-ViT/CD-ViTO-inspired) & DeFRCN baselines
│   ├── eval_defrcn_faithful.py           # DeFRCN-style R50-FPN + ImageNet PCB control
│   ├── exp_diag_controlled_ring_and_anyup.py # Controlled FG-BG bleed, ring sweep & GT-Clean audits (Table I)
│   ├── audit_dataset_isolation.py        # Support/query & DOTA parent-scene isolation verification
│   ├── plot_*.py                         # Scripts to reproduce paper figures (Figs. 1-6) from results/*.json
│   └── smoke_test_net.py                 # Quick forward/backward and parameter-count sanity check
├── configs/
│   └── support_and_dota_isolation_manifest.json # Audited manifest of 48 support splits & SHA-256 digests
├── results/                              # All 59 paper-verified JSON result files + provenance index
└── assets/                               # Preview figures for documentation
```

---

## Installation

```bash
git clone https://github.com/sjtukng/SpecPro-Net.git
cd SpecPro-Net
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Pretrained Backbones & Datasets
1. **DINOv2-ViT-L/14**: Download `dinov2_vitl14_pretrain.pth` and the `facebookresearch/dinov2` hub repo into `~/.cache/torch/hub/` (standard `torch.hub` cache layout).
2. **Datasets & Exact Path Layout**: Set `SPECPRO_DATA_PREFIX` to a local data root matching the exact paths read by `scripts/train_coco_source.py` and `scripts/eval_specpro_fsod.py` (or adjust `get_dataset_spec()` in `scripts/eval_specpro_fsod.py` to match your local layout):
   ```text
   $SPECPRO_DATA_PREFIX/
   ├── datasets/
   │   ├── COCO2017_K/
   │   │   ├── val2017/
   │   │   └── annotations/instances_val2017.json
   │   ├── AI-TOD/
   │   │   ├── train/images/
   │   │   ├── val/images/
   │   │   └── annotations/aitod_val_v2.json
   │   └── DOTA-v1.0/chips_1024_gap200/{train,val}/
   └── projects/
       ├── PF_RPN_SR/
       │   ├── data/DIOR/annotations/{test.json, {shot}_shot_seed{seed}.json, 5_shot.json}
       │   ├── c0_datasets/DIOR/{train,test}/
       │   ├── c0_datasets/DOTA/annotations/{shot}_shot_seed{seed}.json
       │   └── runs/scqe_v1/splits/dota_v1_hbb/{val_parents_hbb.json, val_chips_1024_gap200.json}
       └── specpro_fsod_2026/configs/aitod_splits/{shot}_shot_seed{seed}.json
   ```
   - `configs/support_and_dota_isolation_manifest.json` audits the exact SHA-256 digests, filename/category counts, and scene-isolation checks for all 48 support split JSONs (and the deterministic DIOR official 5-shot split). Obtain raw images/annotations from the official COCO, DIOR, AI-TOD-v2, and DOTA-v1.0 releases (tiling DOTA into `1024×1024` stride-824 chips), and construct or place K-shot COCO-format support JSONs matching the audited manifest digests (or regenerate the manifest via `scripts/export_split_manifest.py` for custom splits).
3. **Optional AnyUp Baseline**: Clone the official [AnyUp](https://github.com/wimmerth/anyup) repository into `third_party/anyup` if reproducing the AnyUp comparison scripts.

---

## Quick Start

### 1. Source Pretraining on COCO-4,500 (Two-Stage Set A Curriculum)
> **Split Note:** `train_coco_source.py` defaults to `--split-mode set_b` (shuffling all `5,000` COCO `val2017` IDs, `e539cc21`/`333ca4e3`, as documented in Section V-A of the paper). Pass `--split-mode set_a` to reproduce the exact `4,952` non-crowd-filtered **Set A** split (`train` SHA-256 prefix `0203e655`, `val452` prefix `5101b24a`) used by our canonical checkpoints.

```bash
export SPECPRO_DATA_PREFIX=/path/to/your/data_root

# Stage 1: 10 epochs @ 448 px -> checkpoints/specpro_haar_cxcywh_s1_{best,last}.pth
python scripts/train_coco_source.py \
  --split-mode set_a \
  --stem-type haar \
  --anchor-mode ortho_reg \
  --fusion-mode gated \
  --box-param cxcywh \
  --img-size 448 \
  --epochs 10 \
  --batch-size 8 \
  --eval-every 5 \
  --lr 2.5e-4 \
  --tag haar_cxcywh_s1 \
  --save-dir checkpoints

# Stage 2: 3 epochs @ 672 px -> checkpoints/specpro_haar_cxcywh_s2_best.pth
python scripts/train_coco_source.py \
  --split-mode set_a \
  --stem-type haar \
  --anchor-mode ortho_reg \
  --fusion-mode gated \
  --box-param cxcywh \
  --img-size 672 \
  --epochs 3 \
  --batch-size 6 \
  --eval-every 1 \
  --lr 1e-4 \
  --resume checkpoints/specpro_haar_cxcywh_s1_last.pth \
  --tag haar_cxcywh_s2 \
  --save-dir checkpoints
```
Swap `--stem-type rgb_conv`, `--anchor-mode none`, `--anchor-mode linear_unreg`, `--anchor-mode ortho_align_nogram`, or `--fusion-mode static` (adjusting `--tag` accordingly) to train the retrained architectural controls reported in Table VI.

### 2. Unified 5-Seed Evaluation (TF & Proto-Mask FT)
```bash
# Training-free (1/5/10-shot + TF ablations)
python scripts/eval_final_unified.py \
  --dataset dior \
  --ckpt checkpoints/specpro_haar_cxcywh_s2_best.pth \
  --mode tfabl \
  --out-json results/unified_tfabl_dior.json

# Sparse-safe Proto-Mask adaptation (5/10-shot + masking controls)
python scripts/eval_final_unified.py \
  --dataset dior \
  --ckpt checkpoints/specpro_haar_cxcywh_s2_best.pth \
  --mode ft \
  --out-json results/unified_ft_dior.json
```
Replace `--dataset dior` with `aitod` or `dota` to reproduce Tables II–IV, VII, and VIII.

### 3. Disentangled Proposal Recall & Locked-Proposal Recognition (Table V)
```bash
# Part A: Class-agnostic proposal recall across DIOR / AI-TOD-v2 / DOTA
python scripts/eval_r3_discriminative_suite.py --part A --out-json results/r3_proposal_recall.json

# Part D1: Locked-proposal 5-shot TF recognition (Native L24 vs. AnyUp vs. SpecPro)
python scripts/eval_r3_discriminative_suite.py --part D --dataset dior --out-json results/r3_locked_recog_dior.json
```

### 4. Reproduce Figures from Verified JSON Results
All 59 paper-verified JSON outputs are archived under `results/`, allowing direct figure regeneration without re-running GPU training:
```bash
python scripts/plot_controlled_diagnostics_v2.py   # Fig. 1
python scripts/plot_architecture_diagram.py        # Fig. 2
python scripts/plot_training_curves.py             # Fig. 3
python scripts/plot_tpami_revision_figures.py      # Figs. 4 & 5
```

---

## Pretrained Checkpoints

To keep the repository lightweight, binary PyTorch checkpoints (`~59 MB` each) are excluded from git history and will be attached to the **GitHub Releases** page (or made available upon acceptance):
- `specpro_haar_cxcywh_s2_best.pth` (Canonical SpecPro-Net, Haar stem, COCO-4,500 Set A)
- `specpro_rgbconv_cxcywh_s2_best.pth` (Parameter-matched RGB-Conv stem control, Set A)
- `cdvito_coco4500.pth` (`SimpleFPN-TF/FT` control, COCO-4,500)

---

## Acknowledgments

This study was supported by the **Qing Lan Project** and **Jiangsu Province's 333 Talent Project**.

## Citation

If you find this code or benchmark audit useful in your research, please cite:

```bibtex
@article{jiang2026specpronet,
  title={SpecPro-Net: High-Resolution Proposals and Dual-Space Recognition for Cross-Domain Few-Shot Small Object Detection},
  author={Jiang, Feng and Ye, Zhipeng and Zhou, Lili},
  journal={IEEE Transactions on Image Processing},
  note={Under review},
  year={2026}
}
```
