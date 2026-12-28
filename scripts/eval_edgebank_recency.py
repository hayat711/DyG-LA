"""
Exact O(N) Incremental EdgeBank_inf, EdgeBank_tw (fixed_proportion=0.15), and
Continuous LastSeenRecency (1 / (1 + log1p(dt))) evaluator matching upstream
DyGLib NegativeEdgeSampler(seed=2) with configurable batch-size parity.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

ALL_DATASETS = [
    "wikipedia", "reddit", "mooc", "lastfm", "enron", "SocialEvo",
    "uci", "CanParl", "USLegis", "UNtrade", "UNvote", "Contacts",
]


def score_edgebank_and_recency_batch(
    pos_pairs: list,
    neg_pairs: list,
    batch_ts_list: list,
    last_t: dict,
    tw_start: float,
) -> tuple:
    """
    Production O(B) scoring kernel for EdgeBank_inf, EdgeBank_tw, and LastSeenRecency.
    Returns ((p_inf, n_inf), (p_tw, n_tw), (p_rec, n_rec)) as float32 numpy arrays.
    """
    p_inf = np.array([1.0 if p in last_t else 0.0 for p in pos_pairs], dtype=np.float32)
    n_inf = np.array([1.0 if p in last_t else 0.0 for p in neg_pairs], dtype=np.float32)
    p_tw = np.array([1.0 if last_t.get(p, -1.0) >= tw_start else 0.0 for p in pos_pairs], dtype=np.float32)
    n_tw = np.array([1.0 if last_t.get(p, -1.0) >= tw_start else 0.0 for p in neg_pairs], dtype=np.float32)
    p_rec = np.array(
        [1.0 / (1.0 + np.log1p(max(t_now - last_t[p], 0.0))) if p in last_t else 0.0
         for p, t_now in zip(pos_pairs, batch_ts_list)],
        dtype=np.float32,
    )
    n_rec = np.array(
        [1.0 / (1.0 + np.log1p(max(t_now - last_t[p], 0.0))) if p in last_t else 0.0
         for p, t_now in zip(neg_pairs, batch_ts_list)],
        dtype=np.float32,
    )
    return (p_inf, n_inf), (p_tw, n_tw), (p_rec, n_rec)


def evaluate_edgebank_and_recency_dataset(dataset: str, batch_size: int = 200) -> dict:
    from utils.DataLoader import get_idx_data_loader, get_link_prediction_data
    from utils.metrics import get_link_prediction_metrics
    from utils.utils import NegativeEdgeSampler, set_random_seed

    orig_cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        t0 = time.time()
        _, _, full_data, train_data, val_data, test_data, _, _ = get_link_prediction_data(
            dataset_name=dataset, val_ratio=0.15, test_ratio=0.15, args=None
        )
        train_val_src = np.concatenate([train_data.src_node_ids, val_data.src_node_ids])
        train_val_dst = np.concatenate([train_data.dst_node_ids, val_data.dst_node_ids])
        train_val_ts = np.concatenate([train_data.node_interact_times, val_data.node_interact_times])
        all_hist_ts = np.concatenate([train_val_ts, test_data.node_interact_times])
        all_hist_sorted = bool(np.all(all_hist_ts[:-1] <= all_hist_ts[1:]))
        n_tv = len(train_val_ts)

        base_last_t = {}
        for u, v, t in zip(train_val_src.tolist(), train_val_dst.tolist(), train_val_ts.tolist()):
            base_last_t[(u, v)] = t

        test_loader = get_idx_data_loader(
            indices_list=list(range(len(test_data.src_node_ids))), batch_size=batch_size, shuffle=False
        )

        ds_res = {"batch_size": int(batch_size)}
        for strat in ("random", "historical", "inductive"):
            if strat != "random":
                sampler = NegativeEdgeSampler(
                    src_node_ids=full_data.src_node_ids,
                    dst_node_ids=full_data.dst_node_ids,
                    interact_times=full_data.node_interact_times,
                    last_observed_time=val_data.node_interact_times[-1],
                    negative_sample_strategy=strat,
                    seed=2,
                )
            else:
                sampler = NegativeEdgeSampler(
                    src_node_ids=full_data.src_node_ids,
                    dst_node_ids=full_data.dst_node_ids,
                    seed=2,
                )
            set_random_seed(seed=0)
            sampler.reset_random_state()

            last_t = dict(base_last_t)
            prev_test_end = 0
            m_inf, m_tw, m_rec = [], [], []

            for batch_indices_t in test_loader:
                idx_np = batch_indices_t.numpy()
                cur_start = int(idx_np[0])
                if cur_start > prev_test_end:
                    for u, v, t in zip(
                        test_data.src_node_ids[prev_test_end:cur_start].tolist(),
                        test_data.dst_node_ids[prev_test_end:cur_start].tolist(),
                        test_data.node_interact_times[prev_test_end:cur_start].tolist(),
                    ):
                        last_t[(u, v)] = t
                    prev_test_end = cur_start

                b_src = test_data.src_node_ids[idx_np]
                b_dst = test_data.dst_node_ids[idx_np]
                b_ts = test_data.node_interact_times[idx_np]

                if strat != "random":
                    neg_src, neg_dst = sampler.sample(
                        size=len(b_src),
                        batch_src_node_ids=b_src,
                        batch_dst_node_ids=b_dst,
                        current_batch_start_time=b_ts[0],
                        current_batch_end_time=b_ts[-1],
                    )
                else:
                    _, neg_dst = sampler.sample(size=len(b_src))
                    neg_src = b_src

                m_len = n_tv + cur_start
                if all_hist_sorted:
                    q_pos = 0.85 * (m_len - 1)
                    q_lo = int(q_pos)
                    q_frac = q_pos - q_lo
                    q_hi = min(q_lo + 1, m_len - 1)
                    tw_start = float(all_hist_ts[q_lo] + q_frac * (all_hist_ts[q_hi] - all_hist_ts[q_lo]))
                else:
                    tw_start = float(np.quantile(all_hist_ts[:m_len], 0.85))

                (p_inf, n_inf), (p_tw, n_tw), (p_rec, n_rec) = score_edgebank_and_recency_batch(
                    list(zip(b_src.tolist(), b_dst.tolist())),
                    list(zip(neg_src.tolist(), neg_dst.tolist())),
                    b_ts.tolist(),
                    last_t,
                    tw_start,
                )
                labels_t = torch.cat([torch.ones(len(b_src)), torch.zeros(len(b_src))], dim=0)
                m_inf.append(get_link_prediction_metrics(torch.from_numpy(np.concatenate([p_inf, n_inf])), labels_t))
                m_tw.append(get_link_prediction_metrics(torch.from_numpy(np.concatenate([p_tw, n_tw])), labels_t))
                m_rec.append(get_link_prediction_metrics(torch.from_numpy(np.concatenate([p_rec, n_rec])), labels_t))

            ds_res[strat] = {
                "EdgeBank_inf_ap": round(float(np.mean([x["average_precision"] for x in m_inf])), 4),
                "EdgeBank_inf_auc": round(float(np.mean([x["roc_auc"] for x in m_inf])), 4),
                "EdgeBank_tw_ap": round(float(np.mean([x["average_precision"] for x in m_tw])), 4),
                "EdgeBank_tw_auc": round(float(np.mean([x["roc_auc"] for x in m_tw])), 4),
                "LastSeenRecency_ap": round(float(np.mean([x["average_precision"] for x in m_rec])), 4),
                "LastSeenRecency_auc": round(float(np.mean([x["roc_auc"] for x in m_rec])), 4),
            }

        ds_res["wall_s"] = round(time.time() - t0, 2)
        return ds_res
    finally:
        os.chdir(orig_cwd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset names or 'all'")
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    datasets = ALL_DATASETS if args.datasets == ["all"] else args.datasets
    results = {}
    for ds in datasets:
        res = evaluate_edgebank_and_recency_dataset(ds, batch_size=args.batch_size)
        results[ds] = res
        print(
            f"[NONPARAM B={args.batch_size}] {ds:10s} ({res['wall_s']:.2f}s) | "
            f"Rand(EB_inf={res['random']['EdgeBank_inf_ap']*100:.2f}%, EB_tw={res['random']['EdgeBank_tw_ap']*100:.2f}%, Rec={res['random']['LastSeenRecency_ap']*100:.2f}%) | "
            f"Hist(EB_tw={res['historical']['EdgeBank_tw_ap']*100:.2f}%, Rec={res['historical']['LastSeenRecency_ap']*100:.2f}%) | "
            f"Ind(EB_tw={res['inductive']['EdgeBank_tw_ap']*100:.2f}%, Rec={res['inductive']['LastSeenRecency_ap']*100:.2f}%)",
            flush=True,
        )

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
