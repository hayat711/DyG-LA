# DyG-LA: Dynamic Graph Learning via Linear Attention and Recurrent Matrix States

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/downloads/release/python-3100/"><img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg" alt="PyTorch 2.1+"></a>
  <img src="https://img.shields.io/badge/Benchmark-DyGLib%20(12%20CTDGs)-9cf.svg" alt="DyGLib 12 CTDGs">
</p>

Official PyTorch implementation of **DyG-LA** (*Dynamic Graph Learning via Linear Attention and Recurrent Matrix States*).

---

## Overview

**DyG-LA** is a Continuous-Time Dynamic Graph (CTDG) architecture that combines chunked RWKV-6 linear-attention sequence encoding with multi-head Matrix-Valued Hidden States (MVHS), memory-conditioned structural cross-attention, multi-scale log-recency pairwise co-occurrence, and 4-way adaptive gate fusion, trained with a causal mix of random and past-edge negatives ($\rho_{\text{hard}}=0.5$).

### Core Architectural Components

| Module | Functionality | Complexity | Ablation Flag |
| :--- | :--- | :---: | :--- |
| **Chunked RWKV-6 Scanner** | Dual-form chunked linear-attention sequence encoder ($K=\min(64,L)$) | $\mathcal{O}(L \cdot K)$ | `--ablation_temporal_scanner {rwkv,gru}` |
| **2D MVHS Matrix Memory** | Multi-head $H \times D_h \times D_h$ node memory with power-law decay, 64-bit $\mu$s clock, simplex keys, and associative readout | $\mathcal{O}(1)$ / event | `--ablation_1d_memory`, `--ablation_no_memory`, `--log_time_decay` |
| **Structural Cross-Attention** | Memory-conditioned 1-hop multi-head neighbor cross-attention | $\mathcal{O}(L)$ | `--ablation_no_struct` |
| **Time-Aware Co-Occurrence** | Ego-excluded cross-pair `(src, dst)` counts with multi-scale log-recency gates and pair-synchronized `co_dropout` | $\mathcal{O}(L \log L)$ | `--ablation_no_co_occurrence`, `--time_aware_co`, `--co_dropout` |
| **Selective Gate Fusion** | Data-dependent 4-way softmax fusion over normalized streams | $\mathcal{O}(D)$ | Enabled by default |
| **Causal Past-Edge Negative Sampling** | Model-agnostic negative sampler (50% uniform random + 25% source past + 25% global past, causal $t < t_{\mathrm{start}}$) | $\mathcal{O}(B \log \lvert E \rvert)$ | `--causal_hard_neg_ratio {0.0, 0.5}` |

<p align="center">
  <img src="assets/dygla-architecture.png" alt="DyG-LA System Architecture" width="95%"/>
</p>

---

## Main Experimental Results (NVIDIA RTX 3090)

### 1. Dynamic Link Prediction Across 12 DyGLib Benchmarks (Test AP, %, 3 Seeds)

- **Hard Negative Sampling ($\rho_{\text{hard}}=0.5$):** DyG-LA achieves **87.17%** Macro AP under Historical NS and **83.90%** Macro AP under Inductive NS, outperforming all eight published neural baselines on **9 of 12** benchmarks in each setting and surpassing non-parametric `LastSeenRecency` on **9/12** Historical and **11/12** Inductive benchmarks (exact Wilcoxon $p = 0.0068$).
- **Standard Random-Only Training ($\rho_{\text{hard}}=0.0$):** Achieves **84.78%** Random Macro AP (including `99.25 ± 0.02%` on Wikipedia and `99.26%` on Reddit) and stays ahead of matched `DyGFormer` and `GraphMixer` controls on UCI and on Wikipedia Historical evaluation under identical training objectives.

| Dataset | Rand NS (3-seed) | Ind NS (3-seed) | Hist NS (3-seed) | Random-Only ($\rho{=}0$: R / I / H) | `LastSeenRecency` (R / I / H) | Peak GPU Mem |
|---|---:|---:|---:|---:|---:|---:|
| **Wikipedia** | 98.55 ± 0.15 | 93.28 ± 0.76 | 95.87 ± 0.04 | 99.25 / 72.83 / 85.73 | 90.95 / 72.53 / 85.03 | 1.20 GB |
| **Reddit** | 98.60 ± 0.12 | 92.27 ± 0.47 | 90.16 ± 0.19 | 99.26 / 88.32 / 83.07 | 95.52 / 70.53 / 85.71 | 2.34 GB |
| **MOOC** | 87.48 ± 1.64 | 92.26 ± 1.81 | 96.73 ± 0.38 | 84.82 / 64.28 / 66.20 | 63.28 / 56.35 / 66.15 | 2.24 GB |
| **LastFM** | 89.89 ± 0.64 | 79.10 ± 2.08 | 91.44 ± 0.32 | 91.32 / 66.28 / 78.87 | 88.02 / 69.50 / 85.68 | 2.10 GB |
| **Enron** | 91.95 ± 0.05 | 83.85 ± 0.39 | 86.72 ± 0.51 | 92.12 / 76.40 / 78.47 | 88.06 / 79.59 / 86.83 | 0.95 GB |
| **SocialEvo** | 94.28 ± 0.12 | 99.34 ± 0.04 | 99.29 ± 0.05 | 94.47 / 97.50 / 97.26 | 91.92 / 98.96 / 98.94 | 2.06 GB |
| **UCI** | 94.54 ± 0.81 | 86.34 ± 1.75 | 92.42 ± 1.86 | 96.73 / 81.02 / 88.48 | 78.02 / 62.19 / 75.11 | 1.00 GB |
| **CanParl** *(discrete)* | 65.29 ± 5.01 | 67.16 ± 4.95 | 68.01 ± 7.46 | 73.48 / 67.26 / 65.72 | 65.26 / 59.30 / 64.68 | 4.39 GB |
| **USLegis** *(discrete)* | 70.31 ± 0.54 | 81.36 ± 0.61 | 88.79 ± 0.92 | 71.22 / 53.56 / 59.58 | 60.36 / 69.07 / 67.34 | 2.18 GB |
| **UNTrade** *(discrete)* | 63.32 ± 0.54 | 79.66 ± 1.85 | 79.35 ± 2.87 | 64.86 / 62.46 / 60.71 | 61.38 / 60.47 / 83.20 | 2.06 GB |
| **UNVote** *(discrete)* | 53.14 ± 0.72 | 55.26 ± 1.32 | 58.55 ± 4.41 | 51.92 / 50.87 / 53.63 | 58.84 / 66.41 / 86.51 | 2.06 GB |
| **Contacts** | 97.71 ± 0.11 | 96.90 ± 0.21 | 98.71 ± 0.08 | 97.91 / 95.50 / 96.97 | 97.04 / 94.19 / 97.04 | 0.97 GB |
| **Macro Mean** | **83.76** | **83.90** | **87.17** | 84.78 / 73.02 / 76.22 | 78.22 / 71.59 / 81.85 | — |

### 2. Dynamic Node Classification (5 Seeds, Frozen-Backbone DyGLib Protocol)

| Dataset | Random-Only Pretraining ($\rho{=}0.0$) | **Causal Pretraining ($\rho{=}0.5$)** | Transfer Gain |
|---|---:|---:|---:|
| **Wikipedia** | 84.66 ± 0.09% | **86.39 ± 0.49%** | **+1.73 pts** |
| **Reddit** | 61.10 ± 0.72% | **63.60 ± 0.57%** | **+2.50 pts** |
| **MOOC** | 72.06 ± 0.19% | **74.76 ± 0.34%** | **+2.70 pts** |

### 3. Efficiency, Scaling & DeXposure Interpretability

- **End-to-End Runtime (`B=200, L=32`, RTX 3090):** **2.66× faster/epoch** than DyGFormer on UCI (`10.60 s` vs. `28.17 s`) and **2.80× faster** on Wikipedia (`23.83 s` vs. `66.62 s`).
- **Sequence-Length Memory Scaling (`B=64, K=64, L=32..2048`):** Scales linearly for $L > K$, reaching **4.50 GB** at $L=2048$ vs. **12.86 GB** for full-resolution DyGFormer (`p=1`, **2.86× lower peak GPU memory**).
- **DeXposure DeFi Network (`12.58M` events, `17,029` entities):** Supports direct SVD role decomposition of learned MVHS states in `1.81 GB` peak evaluation memory without a separate post-hoc explanation model.

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/hayat711/DyG-LA.git
cd DyG-LA

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Dataset Preparation

Download the 12 DyGLib datasets from Zenodo (`https://zenodo.org/records/7213796`) into `DG_data/<dataset_name>/` and preprocess once:

```bash
python preprocess_data/preprocess_all_data.py
```

### 3. Training & Evaluation

```bash
# Train DyG-LA with the causal past-edge objective (rho_hard = 0.5)
python train_link_prediction.py --model_name DyGLA --dataset_name uci \
  --negative_sample_strategy random --causal_hard_neg_ratio 0.5 \
  --batch_size 200 --learning_rate 0.0001 --num_epochs 30 --patience 8 --seed 0 \
  --max_input_sequence_length 32 --memory_grad_mode positive_associative \
  --time_aware_co --log_time_decay --co_dropout 0.5 --comments dygla_causal --force

# Evaluate under Random, Inductive, and Historical negative sampling
for strat in random inductive historical; do
  python evaluate_link_prediction.py --model_name DyGLA --dataset_name uci \
    --negative_sample_strategy "$strat" --batch_size 200 --seed 0 \
    --max_input_sequence_length 32 --memory_grad_mode positive_associative \
    --time_aware_co --log_time_decay --co_dropout 0.5 --comments dygla_causal
done

# Frozen-backbone dynamic node classification (5 seeds, unweighted BCE)
python scripts/evaluate_node_classification_frozen.py --datasets wikipedia reddit mooc --tags dygla_causal

# Non-parametric EdgeBank & LastSeenRecency baselines across all 12 datasets
python scripts/eval_edgebank_recency.py --datasets all
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for per-dataset hyperparameters and exact reproduction commands for every table and figure in the paper.

---

## Acknowledgments

This codebase builds upon [DyGLib](https://github.com/yule-BUAA/DyGLib) (Yu et al., NeurIPS 2023) and [DyG-Mamba](https://github.com/Clearloveyuan/DyG-Mamba) (Li et al., NeurIPS 2025). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full upstream attributions and licenses.

## Citation

```bibtex
@article{hassanpour2026dygla,
  title   = {DyG-LA: Dynamic Graph Learning via Linear Attention and Recurrent Matrix States},
  author  = {Hassanpour, Hayatullah and Obregon, Josue},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
