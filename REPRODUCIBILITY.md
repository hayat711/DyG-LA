# Reproducing DyG-LA Experiments

Run all commands from the repository root (`DyG-LA/`). All reported measurements were collected on a single NVIDIA GeForce RTX 3090 GPU (24 GB VRAM, CUDA 12.8, PyTorch 2.8.0).

---

## 1. Environment & Dataset Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the 12 DyGLib datasets from Zenodo (`https://zenodo.org/records/7213796`) into `DG_data/<dataset_name>/`, then preprocess chronologically:

```bash
python preprocess_data/preprocess_all_data.py
python preprocess_data/data_statistics.py
```

---

## 2. Per-Dataset Hyperparameters

Shared settings across all 12 datasets: `channel_embedding_dim = 128`, `num_heads = 8` ($D_h = 16$), `num_layers = 2`, chunk size $K = \min(64, L)$, Adam (`learning_rate = 1e-4`), `--memory_grad_mode positive_associative --time_aware_co --log_time_decay --co_dropout 0.5`. Causal training uses `--causal_hard_neg_ratio 0.5`; random-only controls use `--causal_hard_neg_ratio 0.0`. Training and evaluation use identical `--batch_size`.

| Dataset | Seq. $L$ | Chunk $K$ | Batch $B$ | Max Epochs (Patience) |
| :--- | :---: | :---: | :---: | :---: |
| `wikipedia`, `uci`, `enron` | 32 | 32 | 200 | 30 (8) |
| `Contacts` | 32 | 32 | 200 | 5 (2) |
| `reddit`, `mooc` | 64 | 64 | 200 | 15 (5) |
| `lastfm`, `UNtrade`, `UNvote` | 64 | 64 | 200 | 10 (4) |
| `SocialEvo` | 64 | 64 | 200 | 5 (2) |
| `USLegis` | 128 | 64 | 100 | 30 (8) |
| `CanParl` | 256 | 64 | 100 | 30 (8) |

Matched `DyGFormer` and `GraphMixer` controls on `uci` and `wikipedia` use official DyGLib configurations (`--load_best_configs --num_epochs 60 --patience 12`) under both `--causal_hard_neg_ratio 0.0` and `--causal_hard_neg_ratio 0.5`.

---

## 3. Exact Reproduction Commands

### Link Prediction (Tables 5 & B.10, Seeds 0–2)

```bash
# Train DyG-LA (replace dataset, L, B, epochs, patience per the table above)
for seed in 0 1 2; do
  python train_link_prediction.py --model_name DyGLA --dataset_name uci \
    --negative_sample_strategy random --causal_hard_neg_ratio 0.5 \
    --batch_size 200 --learning_rate 0.0001 --num_epochs 30 --patience 8 --seed $seed \
    --max_input_sequence_length 32 --memory_grad_mode positive_associative \
    --time_aware_co --log_time_decay --co_dropout 0.5 --comments dygla_causal --force

  for strat in random inductive historical; do
    python evaluate_link_prediction.py --model_name DyGLA --dataset_name uci \
      --negative_sample_strategy "$strat" --batch_size 200 --seed $seed \
      --max_input_sequence_length 32 --memory_grad_mode positive_associative \
      --time_aware_co --log_time_decay --co_dropout 0.5 --comments dygla_causal
  done
done
```

For standard random-only training (Table B.10 / B.11), set `--causal_hard_neg_ratio 0.0 --comments dygla_random`.

### Dynamic Node Classification (Table 6, 5 Seeds, Frozen Backbone, Unweighted BCE)

After training link-prediction checkpoints for `wikipedia`, `reddit`, and `mooc` (Seed 0, `--comments dygla_causal` and `--comments dygla_random`):

```bash
python scripts/evaluate_node_classification_frozen.py \
  --datasets wikipedia reddit mooc \
  --tags dygla_causal dygla_random \
  --seeds 0 1 2 3 4
```

Alternatively, `train_node_classification.py` uses unweighted BCE by default in frozen-backbone mode (applying `pos_weight` only when `--fine_tune` is passed).

### Component Ablations (Table 7, UCI & Wikipedia)

Add the corresponding flag to the link-prediction command above:
- **w/o Co-Occurrence:** `--ablation_no_co_occurrence`
- **w/o Time-Aware Co-occ (static counts):** omit `--time_aware_co`
- **w/o Co-Stream Dropout:** `--co_dropout 0.0`
- **1D Vector Memory:** `--ablation_1d_memory`
- **w/o Power-Law Decay:** omit `--log_time_decay`
- **GRU Temporal Scanner:** `--ablation_temporal_scanner gru`
- **w/o Structural Cross-Attention:** `--ablation_no_struct`
- **w/o Matrix Memory:** `--ablation_no_memory`
- **w/o Causal Past-Edge Negatives:** `--causal_hard_neg_ratio 0.0`

### Non-Parametric Recency Controls (Table B.10 & Appendix C.1)

```bash
python scripts/eval_edgebank_recency.py --datasets all --batch_size 200
python scripts/eval_edgebank_recency.py --datasets USLegis CanParl --batch_size 100
```

---

## 4. Hardware & Evaluation Notes

- **Reference Hardware:** Single NVIDIA GeForce RTX 3090 (24 GB VRAM, CUDA 12.8, PyTorch 2.8.0).
- **Peak GPU Memory:** Recorded via `torch.cuda.max_memory_allocated()`, ranging from `0.95 GB` (`enron`) to `4.39 GB` (`CanParl`, $L=256$).
- **Evaluation Protocol:** Follows upstream DyGLib chronological 70%/15%/15% splits, validation-AP checkpoint selection on random negatives, and per-batch last-event memory deduplication (`_deduplicate_last`).
