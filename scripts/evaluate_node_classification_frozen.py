#!/usr/bin/env python3
"""
Frozen-backbone dynamic node classification evaluator for DyG-LA.
Extracts temporal source embeddings once from a pretrained link-prediction
backbone, then trains S independent DyGLib MLPClassifier heads with unweighted
binary cross-entropy across seeds {0..4}, selecting checkpoints by validation
ROC-AUC and evaluating test ROC-AUC once.
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.DyGLA import DyGLA
from models.modules import MLPClassifier
from utils.DataLoader import get_idx_data_loader, get_node_classification_data
from utils.metrics import get_node_classification_metrics
from utils.utils import get_git_commit_hash, get_neighbor_sampler, set_random_seed


DATASET_SEQ_LEN = {
    "wikipedia": 32,
    "reddit": 64,
    "mooc": 64,
}


class BatchedMLPClassifier(nn.Module):
    """Exact S-seed batched equivalent of models.modules.MLPClassifier."""

    def __init__(self, seeds, input_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.S = len(seeds)
        self.dropout_p = dropout
        ref_clfs = []
        for s in seeds:
            set_random_seed(s)
            ref_clfs.append(MLPClassifier(input_dim=input_dim, dropout=dropout))

        self.in_ln_w = nn.Parameter(torch.stack([c.input_ln.weight.detach().clone() for c in ref_clfs]))
        self.in_ln_b = nn.Parameter(torch.stack([c.input_ln.bias.detach().clone() for c in ref_clfs]))
        self.fc1_w = nn.Parameter(torch.stack([c.fc1.weight.detach().clone().t() for c in ref_clfs]))
        self.fc1_b = nn.Parameter(torch.stack([c.fc1.bias.detach().clone() for c in ref_clfs]))
        self.ln1_w = nn.Parameter(torch.stack([c.ln1.weight.detach().clone() for c in ref_clfs]))
        self.ln1_b = nn.Parameter(torch.stack([c.ln1.bias.detach().clone() for c in ref_clfs]))
        self.fc2_w = nn.Parameter(torch.stack([c.fc2.weight.detach().clone().t() for c in ref_clfs]))
        self.fc2_b = nn.Parameter(torch.stack([c.fc2.bias.detach().clone() for c in ref_clfs]))
        self.ln2_w = nn.Parameter(torch.stack([c.ln2.weight.detach().clone() for c in ref_clfs]))
        self.ln2_b = nn.Parameter(torch.stack([c.ln2.bias.detach().clone() for c in ref_clfs]))
        self.fc3_w = nn.Parameter(torch.stack([c.fc3.weight.detach().clone().t() for c in ref_clfs]))
        self.fc3_b = nn.Parameter(torch.stack([c.fc3.bias.detach().clone() for c in ref_clfs]))

    @staticmethod
    def _batched_ln(x, w, b, eps=1e-5):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return ((x - mean) * torch.rsqrt(var + eps)) * w.unsqueeze(1) + b.unsqueeze(1)

    def forward(self, x):
        h = x.unsqueeze(0).expand(self.S, -1, -1)
        h = self._batched_ln(h, self.in_ln_w, self.in_ln_b)
        h = F.dropout(h, p=self.dropout_p, training=self.training)
        h = torch.bmm(h, self.fc1_w) + self.fc1_b.unsqueeze(1)
        h = F.dropout(F.leaky_relu(self._batched_ln(h, self.ln1_w, self.ln1_b), 0.2), p=self.dropout_p, training=self.training)
        h = torch.bmm(h, self.fc2_w) + self.fc2_b.unsqueeze(1)
        h = F.dropout(F.leaky_relu(self._batched_ln(h, self.ln2_w, self.ln2_b), 0.2), p=self.dropout_p, training=self.training)
        out = (torch.bmm(h, self.fc3_w) + self.fc3_b.unsqueeze(1)).squeeze(-1)
        return out


def extract_frozen_embeddings(model, train_data, val_data, test_data,
                              train_sampler, full_sampler, batch_size, device):
    model.eval()
    model.memory_bank.__init_memory_bank__()

    def _pass(data, sampler):
        model.set_neighbor_sampler(sampler)
        loader = get_idx_data_loader(
            indices_list=list(range(len(data.src_node_ids))),
            batch_size=batch_size,
            shuffle=False,
        )
        embs = []
        with torch.no_grad():
            for idx_t in loader:
                idx = idx_t.numpy()
                src_emb, _ = model.compute_src_dst_node_temporal_embeddings(
                    src_node_ids=data.src_node_ids[idx],
                    dst_node_ids=data.dst_node_ids[idx],
                    node_interact_times=data.node_interact_times[idx],
                    edge_ids=data.edge_ids[idx],
                    edges_are_positive=True,
                )
                embs.append(src_emb.detach().cpu())
        return torch.cat(embs, dim=0)

    t0 = time.time()
    train_emb = _pass(train_data, train_sampler)
    val_emb = _pass(val_data, full_sampler)
    test_emb = _pass(test_data, full_sampler)
    elapsed = time.time() - t0
    return train_emb, val_emb, test_emb, elapsed


def train_mlp_probes_batched(train_emb, train_y, val_emb, val_y, test_emb, test_y,
                             seeds, device, batch_size=200, lr=1e-4, dropout=0.1,
                             num_epochs=100, patience=20, weight_decay=0.0):
    net = BatchedMLPClassifier(seeds=seeds, input_dim=train_emb.shape[1], dropout=dropout).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    X_tr = train_emb.to(device)
    y_tr = torch.from_numpy(train_y.astype(np.float32)).to(device)
    X_va = val_emb.to(device)
    y_va = torch.from_numpy(val_y.astype(np.float32)).to(device)
    X_te = test_emb.to(device)
    y_te = torch.from_numpy(test_y.astype(np.float32)).to(device)

    n_tr = X_tr.shape[0]
    n_s = len(seeds)
    best_val = [-1.0] * n_s
    best_ep = [0] * n_s
    best_params = [None] * n_s
    no_imp = [0] * n_s
    done = [False] * n_s
    ep_ran = [0] * n_s

    t0 = time.time()
    for ep in range(1, num_epochs + 1):
        if all(done):
            break
        for i in range(n_s):
            if not done[i]:
                ep_ran[i] = ep
        net.train()
        for start in range(0, n_tr, batch_size):
            end = min(start + batch_size, n_tr)
            xb = X_tr[start:end]
            yb = y_tr[start:end].unsqueeze(0).expand(n_s, -1)
            opt.zero_grad(set_to_none=True)
            logits = net(xb)
            # Unweighted binary cross-entropy loss (standard DyGLib frozen-backbone protocol)
            loss = F.binary_cross_entropy_with_logits(logits, yb, reduction="none").mean(dim=1).sum()
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            val_probs = net(X_va).sigmoid()
            for i in range(n_s):
                if done[i]:
                    continue
                val_auc = float(get_node_classification_metrics(predicts=val_probs[i], labels=y_va)["roc_auc"])
                if val_auc > best_val[i] + 1e-7:
                    best_val[i] = val_auc
                    best_ep[i] = ep
                    best_params[i] = {k: v[i].detach().cpu().clone() for k, v in net.state_dict().items()}
                    no_imp[i] = 0
                else:
                    no_imp[i] += 1
                    if no_imp[i] >= patience:
                        done[i] = True

        if ep % 10 == 0 or all(done):
            print(f"    ep {ep:3d} ({time.time()-t0:.1f}s) | best val AUCs: {[round(v*100,2) for v in best_val]} | active={sum(not d for d in done)}", flush=True)

    sd = {k: torch.stack([best_params[i][k] for i in range(n_s)]).to(device) for k in net.state_dict().keys()}
    net.load_state_dict(sd)
    net.eval()
    seed_runs = []
    with torch.no_grad():
        test_probs = net(X_te).sigmoid()
        for i, s in enumerate(seeds):
            test_auc = float(get_node_classification_metrics(predicts=test_probs[i], labels=y_te)["roc_auc"])
            seed_runs.append({
                "seed": s,
                "best_epoch": best_ep[i],
                "epochs_run": ep_ran[i],
                "val_roc_auc": best_val[i],
                "test_roc_auc": test_auc,
            })
    return seed_runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["wikipedia", "reddit", "mooc"])
    parser.add_argument("--tags", nargs="+", default=["dygla_causal", "dygla_random"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=str, default="saved_results/node_classification_frozen.json")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.resume and os.path.exists(args.output):
        with open(args.output) as f:
            out = json.load(f)
        print(f"Resuming from existing {args.output}", flush=True)
    else:
        out = {
            "git_commit": get_git_commit_hash(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "protocol": "frozen_backbone_exact_dyglib_mlp",
            "loss": "unweighted_bce_with_logits",
            "lr": args.lr,
            "dropout": args.dropout,
            "results": {},
        }

    for ds in args.datasets:
        seq_len = DATASET_SEQ_LEN[ds]
        out["results"].setdefault(ds, {})
        pending_tags = [t for t in args.tags if t not in out["results"][ds]]
        if not pending_tags:
            print(f"\n=== Dataset: {ds} (all tags already complete, skipping) ===", flush=True)
            continue

        print(f"\n=== Dataset: {ds} (L={seq_len}) ===", flush=True)
        node_raw, edge_raw, full_data, train_data, val_data, test_data = get_node_classification_data(
            dataset_name=ds, val_ratio=0.15, test_ratio=0.15
        )
        train_sampler = get_neighbor_sampler(data=train_data, sample_neighbor_strategy="recent", time_scaling_factor=1e-6, seed=0)
        full_sampler = get_neighbor_sampler(data=full_data, sample_neighbor_strategy="recent", time_scaling_factor=1e-6, seed=1)

        for tag in pending_tags:
            ckpt_path = f"./saved_models/DyGLA/{ds}/DyGLA_seed0_{tag}/DyGLA_seed0_{tag}.pkl"
            if not os.path.exists(ckpt_path):
                print(f"  [SKIP] Missing checkpoint: {ckpt_path}", flush=True)
                continue

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            backbone = DyGLA(
                node_raw_features=node_raw,
                edge_raw_features=edge_raw,
                neighbor_sampler=train_sampler,
                time_feat_dim=100,
                channel_embedding_dim=128,
                num_layers=2,
                num_heads=8,
                dropout=0.1,
                max_input_sequence_length=seq_len,
                device=device,
                memory_grad_mode="positive_associative",
                time_aware_co=True,
                log_time_decay=True,
                co_dropout=0.5,
            ).to(device)

            ckpt = torch.load(ckpt_path, map_location="cpu")
            sd = {k[2:]: v for k, v in ckpt.items() if k.startswith("0.")}
            msg = backbone.load_state_dict(sd, strict=False)
            print(f"  Loaded {ckpt_path} (missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})", flush=True)

            tr_emb, va_emb, te_emb, ext_sec = extract_frozen_embeddings(
                backbone, train_data, val_data, test_data,
                train_sampler, full_sampler, args.batch_size, device
            )
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            print(f"  Extracted embeddings in {ext_sec:.1f}s (peak VRAM={peak_gb:.2f} GB)", flush=True)

            seed_runs = train_mlp_probes_batched(
                tr_emb, train_data.labels,
                va_emb, val_data.labels,
                te_emb, test_data.labels,
                seeds=args.seeds, device=device, batch_size=args.batch_size,
                lr=args.lr, dropout=args.dropout,
                num_epochs=args.num_epochs, patience=args.patience,
            )
            te_aucs = [r["test_roc_auc"] * 100.0 for r in seed_runs]
            va_aucs = [r["val_roc_auc"] * 100.0 for r in seed_runs]
            mean_te = float(np.mean(te_aucs))
            std_te = float(np.std(te_aucs, ddof=1)) if len(te_aucs) > 1 else 0.0
            mean_va = float(np.mean(va_aucs))
            print(f"  >>> [{ds} | {tag}] Val AUC={mean_va:.2f}% | Test AUC={mean_te:.2f} +/- {std_te:.2f}%  (per-seed: {[round(x,2) for x in te_aucs]})", flush=True)

            out["results"][ds][tag] = {
                "checkpoint": ckpt_path,
                "extract_sec": round(ext_sec, 2),
                "peak_vram_gb": round(peak_gb, 3),
                "val_mean": round(mean_va, 4),
                "test_mean": round(mean_te, 4),
                "test_std": round(std_te, 4),
                "seeds": seed_runs,
            }
            del backbone, tr_emb, va_emb, te_emb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            with open(args.output, "w") as f:
                json.dump(out, f, indent=2)

    print(f"\nALL DONE -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
