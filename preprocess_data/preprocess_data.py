import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import shutil
from pandas.testing import assert_frame_equal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DG_DATA_DIR = PROJECT_ROOT / "DG_data"
PROCESSED_DATA_DIR = PROJECT_ROOT / "processed_data"


def preprocess(file_path: Path):
    """
    read the original data file and return the DataFrame that has columns ['u', 'i', 'ts', 'label', 'idx']
    """
    u_list, i_list, ts_list, label_list = [], [], [], []
    feat_l = []
    idx_list = []

    with open(file_path) as f:
        # skip the first line
        s = next(f)
        previous_time = -1
        for idx, line in enumerate(f):
            e = line.strip().split(',')
            u = int(e[0])
            i = int(e[1])
            ts = float(e[2])
            assert ts >= previous_time
            previous_time = ts
            label = float(e[3])
            feat = np.array([float(x) for x in e[4:]])

            u_list.append(u)
            i_list.append(i)
            ts_list.append(ts)
            label_list.append(label)
            idx_list.append(idx)
            feat_l.append(feat)

    return pd.DataFrame({'u': u_list,
                         'i': i_list,
                         'ts': ts_list,
                         'label': label_list,
                         'idx': idx_list}), np.array(feat_l)


def reindex(df: pd.DataFrame, bipartite: bool = True):
    """
    reindex the ids of nodes and edges
    """
    new_df = df.copy()
    if bipartite:
        assert (df.u.max() - df.u.min() + 1 == len(df.u.unique()))
        assert (df.i.max() - df.i.min() + 1 == len(df.i.unique()))
        assert df.u.min() == df.i.min() == 0

        upper_u = df.u.max() + 1
        new_i = df.i + upper_u
        new_df.i = new_i

    # make the id start from 1
    new_df.u += 1
    new_df.i += 1
    new_df.idx += 1

    return new_df


def preprocess_data(dataset_name: str, bipartite: bool = True, node_feat_dim: int = 172):
    """
    preprocess the data
    """
    out_dir = PROCESSED_DATA_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    path = DG_DATA_DIR / dataset_name / f"{dataset_name}.csv"
    out_df = out_dir / f"ml_{dataset_name}.csv"
    out_feat = out_dir / f"ml_{dataset_name}.npy"
    out_node_feat = out_dir / f"ml_{dataset_name}_node.npy"

    df, edge_feats = preprocess(path)
    new_df = reindex(df, bipartite)

    # edge feature for zero index (since edge id starts from 1)
    empty = np.zeros(edge_feats.shape[1])[np.newaxis, :]
    edge_feats = np.vstack([empty, edge_feats])

    # node features with one additional feature for zero index
    max_idx = max(new_df.u.max(), new_df.i.max())
    node_feats = np.zeros((max_idx + 1, node_feat_dim))

    print('number of nodes ', node_feats.shape[0] - 1)
    print('number of node features ', node_feats.shape[1])
    print('number of edges ', edge_feats.shape[0] - 1)
    print('number of edge features ', edge_feats.shape[1])

    new_df.to_csv(out_df)
    np.save(out_feat, edge_feats)
    np.save(out_node_feat, node_feats)


def check_data(dataset_name: str):
    """
    check whether the processed datasets are identical to the given processed datasets
    """
    origin_out_df = DG_DATA_DIR / dataset_name / f"ml_{dataset_name}.csv"
    origin_out_feat = DG_DATA_DIR / dataset_name / f"ml_{dataset_name}.npy"
    origin_out_node_feat = DG_DATA_DIR / dataset_name / f"ml_{dataset_name}_node.npy"

    out_df = PROCESSED_DATA_DIR / dataset_name / f"ml_{dataset_name}.csv"
    out_feat = PROCESSED_DATA_DIR / dataset_name / f"ml_{dataset_name}.npy"
    out_node_feat = PROCESSED_DATA_DIR / dataset_name / f"ml_{dataset_name}_node.npy"

    if origin_out_df.exists() and origin_out_feat.exists() and origin_out_node_feat.exists():
        origin_g_df = pd.read_csv(origin_out_df)
        origin_e_feat = np.load(origin_out_feat)
        origin_n_feat = np.load(origin_out_node_feat)

        g_df = pd.read_csv(out_df)
        e_feat = np.load(out_feat)
        n_feat = np.load(out_node_feat)

        assert_frame_equal(origin_g_df, g_df)
        assert origin_e_feat.shape == e_feat.shape and origin_e_feat.max() == e_feat.max() and origin_e_feat.min() == e_feat.min()
        assert origin_n_feat.shape == n_feat.shape and origin_n_feat.max() == n_feat.max() and origin_n_feat.min() == n_feat.min()


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Interface for preprocessing datasets')
    parser.add_argument('--dataset_name', type=str,
                        choices=['wikipedia', 'reddit', 'mooc', 'lastfm', 'myket', 'enron', 'SocialEvo', 'uci',
                                 'Flights', 'CanParl', 'USLegis', 'UNtrade', 'UNvote', 'Contacts'],
                        help='Dataset name', default='wikipedia')
    parser.add_argument('--node_feat_dim', type=int, default=172, help='Number of node raw features')

    args = parser.parse_args()

    print(f'preprocess dataset {args.dataset_name}...')
    if args.dataset_name in ['enron', 'SocialEvo', 'uci']:
        dest_dir = PROCESSED_DATA_DIR / args.dataset_name
        src_dir = DG_DATA_DIR / args.dataset_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, dest_dir, dirs_exist_ok=True)
        print(f'the original dataset of {args.dataset_name} is unavailable, directly use the processed dataset by previous works.')
    else:
        # bipartite dataset
        if args.dataset_name in ['wikipedia', 'reddit', 'mooc', 'lastfm', 'myket']:
            preprocess_data(dataset_name=args.dataset_name, bipartite=True, node_feat_dim=args.node_feat_dim)
        else:
            preprocess_data(dataset_name=args.dataset_name, bipartite=False, node_feat_dim=args.node_feat_dim)
        print(f'{args.dataset_name} is processed successfully.')

        if args.dataset_name not in ['myket']:
            check_data(args.dataset_name)
        print(f'{args.dataset_name} passes the checks successfully.')
