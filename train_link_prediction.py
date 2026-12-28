import logging
import time
import sys
import os
from tqdm import tqdm
import numpy as np
import warnings
import shutil
import json
import torch
import torch.nn as nn

# from models.TGAT import TGAT
# from models.MemoryModel import MemoryModel, compute_src_dst_node_time_shifts
# from models.CAWN import CAWN
# from models.TCL import TCL
# from models.GraphMixer import GraphMixer
# from models.DyGFormer import DyGFormer
# from models.DyGMamba import DyGMamba
# from models.FreeDyG import FreeDyG
from models.DyGLA import DyGLA
from models.modules import MergeLayer, TriStageMergeLayer
from utils.utils import set_random_seed, convert_to_gpu, get_parameter_sizes, create_optimizer
from utils.utils import get_neighbor_sampler, NegativeEdgeSampler, sample_causal_past_negatives, get_git_commit_hash
from evaluate_models_utils import evaluate_model_link_prediction
from utils.metrics import get_link_prediction_metrics
from utils.DataLoader import get_idx_data_loader, get_link_prediction_data
from utils.EarlyStopping import EarlyStopping
from utils.load_configs import get_link_prediction_args, ExperimentSetting
# from mamba_ssm.models.config_mamba import MambaConfig

if __name__ == "__main__":

    warnings.filterwarnings('ignore')

    # get arguments
    args = get_link_prediction_args(is_evaluation=False)

    def _sync_device(device_str):
        if torch.cuda.is_available() and 'cuda' in str(device_str):
            torch.cuda.synchronize()
        elif hasattr(torch, 'mps') and torch.backends.mps.is_available() and 'mps' in str(device_str):
            torch.mps.synchronize()

    def _get_peak_mem_gb(device_str):
        try:
            if torch.cuda.is_available() and 'cuda' in str(device_str):
                return torch.cuda.max_memory_allocated() / (1024 ** 3)
            elif hasattr(torch, 'mps') and torch.backends.mps.is_available() and 'mps' in str(device_str):
                return torch.mps.driver_allocated_memory() / (1024 ** 3)
        except Exception:
            pass
        return 0.0

    def _clear_device_cache(device_str):
        import gc
        gc.collect()
        try:
            if torch.cuda.is_available() and 'cuda' in str(device_str):
                torch.cuda.empty_cache()
            elif hasattr(torch, 'mps') and torch.backends.mps.is_available() and 'mps' in str(device_str):
                torch.mps.empty_cache()
        except Exception:
            pass

    if getattr(args, 'ablation', False):
        import subprocess
        print(f"\n[Ablation Mode] Starting disentangled ablation study for dataset: {args.dataset_name}")
        
        ablation_configs = [
            {"name": "Full Model", "args": ["--memory_grad_mode", "positive_associative"]},
            {"name": "1D Memory", "args": ["--ablation_1d_memory", "--memory_grad_mode", "positive_associative"]},
            {"name": "No Co-occurrence", "args": ["--ablation_no_co_occurrence", "--memory_grad_mode", "positive_associative"]},
            {"name": "No Structural Cross-Attn", "args": ["--ablation_no_struct", "--memory_grad_mode", "positive_associative"]},
            {"name": "GRU Scanner", "args": ["--ablation_temporal_scanner", "gru", "--memory_grad_mode", "positive_associative"]},
        ]
        
        # Build base command
        base_cmd = [sys.executable, sys.argv[0]]
        skip_next = False
        for i, arg in enumerate(sys.argv[1:]):
            if skip_next:
                skip_next = False
                continue
            if arg == '--ablation':
                continue
            if arg in ['--ablation_1d_memory', '--ablation_no_co_occurrence', '--ablation_no_struct', '--ablation_no_memory']:
                continue
            if arg in ['--ablation_temporal_scanner', '--memory_grad_mode']:
                skip_next = True
                continue
            base_cmd.append(arg)
            
        for config in ablation_configs:
            print(f"\n{'='*60}\nRunning Config: {config['name']}\n{'='*60}")
            cmd = base_cmd + config['args']
            comment_name = config['name'].replace(' ', '_').replace('-', '_').lower()
            if '--comments' in cmd:
                idx = cmd.index('--comments')
                cmd[idx+1] = comment_name
            else:
                cmd.extend(['--comments', comment_name])
                
            subprocess.run(cmd, env=os.environ.copy())
            
        print(f"\n[Ablation Mode] Finished all configurations for {args.dataset_name}.")
        sys.exit(0)


    # get data for training, validation and testing
    node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data, new_node_val_data, new_node_test_data = \
        get_link_prediction_data(dataset_name=args.dataset_name, val_ratio=args.val_ratio, test_ratio=args.test_ratio, args=args)

    # initialize training neighbor sampler to retrieve temporal graph
    train_neighbor_sampler = get_neighbor_sampler(data=train_data, sample_neighbor_strategy=args.sample_neighbor_strategy,
                                                  time_scaling_factor=args.time_scaling_factor, seed=0)

    # initialize validation and test neighbor sampler to retrieve temporal graph
    full_neighbor_sampler = get_neighbor_sampler(data=full_data, sample_neighbor_strategy=args.sample_neighbor_strategy,
                                                 time_scaling_factor=args.time_scaling_factor, seed=1)

    # initialize negative samplers, set seeds for validation and testing so negatives are the same across different runs
    # in the inductive setting, negatives are sampled only amongst other new nodes
    # train negative edge sampler does not need to specify the seed, but evaluation samplers need to do so
    train_neg_edge_sampler = NegativeEdgeSampler(src_node_ids=train_data.src_node_ids, dst_node_ids=train_data.dst_node_ids,
                                                 interact_times=train_data.node_interact_times, last_observed_time=train_data.node_interact_times[-1],
                                                 negative_sample_strategy=args.negative_sample_strategy, seed=0)
    val_neg_edge_sampler = NegativeEdgeSampler(src_node_ids=full_data.src_node_ids, dst_node_ids=full_data.dst_node_ids,
                                               interact_times=full_data.node_interact_times, last_observed_time=train_data.node_interact_times[-1],
                                               negative_sample_strategy=args.negative_sample_strategy, seed=0)
    new_node_val_neg_edge_sampler = NegativeEdgeSampler(src_node_ids=new_node_val_data.src_node_ids, dst_node_ids=new_node_val_data.dst_node_ids,
                                                        interact_times=new_node_val_data.node_interact_times, last_observed_time=train_data.node_interact_times[-1],
                                                        negative_sample_strategy=args.negative_sample_strategy, seed=1)
    test_neg_edge_sampler = NegativeEdgeSampler(src_node_ids=full_data.src_node_ids, dst_node_ids=full_data.dst_node_ids,
                                                interact_times=full_data.node_interact_times, last_observed_time=val_data.node_interact_times[-1],
                                                negative_sample_strategy=args.negative_sample_strategy, seed=2)
    new_node_test_neg_edge_sampler = NegativeEdgeSampler(src_node_ids=new_node_test_data.src_node_ids, dst_node_ids=new_node_test_data.dst_node_ids,
                                                         interact_times=new_node_test_data.node_interact_times, last_observed_time=val_data.node_interact_times[-1],
                                                         negative_sample_strategy=args.negative_sample_strategy, seed=3)

    # get data loaders
    train_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(train_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)
    val_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(val_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)
    new_node_val_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(new_node_val_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)
    test_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(test_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)
    new_node_test_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(new_node_test_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)

    val_metric_all_runs, new_node_val_metric_all_runs, test_metric_all_runs, new_node_test_metric_all_runs = [], [], [], []
    training_times, peak_memories = [], []

    explicit_seed = getattr(args, 'seed', None)
    run_indices = [explicit_seed] if explicit_seed is not None else list(range(args.num_runs))

    for run in run_indices:

        set_random_seed(seed=run)

        args.seed = run
        args.save_model_name = f'{args.model_name}_seed{args.seed}' \
            if args.comments == None else f'{args.model_name}_seed{args.seed}_{args.comments}'

        cached_telemetry_path = f"./saved_results/{args.model_name}/{args.dataset_name}/{args.save_model_name}_telemetry.json"
        if (args.num_runs > 1 or explicit_seed is not None) and os.path.exists(cached_telemetry_path) and not getattr(args, 'force', False):
            with open(cached_telemetry_path, "r") as _tf:
                _cached_tel = json.load(_tf)
            if _cached_tel.get("test_metrics") and _cached_tel.get("new_node_test_metrics"):
                print(f"[SKIP] Seed {run} already completed and cached at {cached_telemetry_path}")
                test_metric_all_runs.append(_cached_tel["test_metrics"])
                new_node_test_metric_all_runs.append(_cached_tel["new_node_test_metrics"])
                if len(run_indices) == 1:
                    sys.exit(0)
                continue

        # set up logger
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
        os.makedirs(f"./logs/{args.model_name}/{args.dataset_name}/{args.save_model_name}/", exist_ok=True)
        os.makedirs("./saved_logs", exist_ok=True)
        ablation_tag = getattr(args, 'comments', None) or 'default'
        fh = logging.FileHandler(f"./logs/{args.model_name}/{args.dataset_name}/{args.save_model_name}/{str(time.time())}.log")
        fh.setLevel(logging.DEBUG)
        fh_saved = logging.FileHandler(
            f"./saved_logs/{args.model_name}_{args.dataset_name}_{args.negative_sample_strategy}_dim{args.channel_embedding_dim}_seq{args.max_input_sequence_length}_seed{args.seed}_{ablation_tag}.log",
            mode='w' if getattr(args, 'force', False) else 'a',
        )
        fh_saved.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        fh_saved.setFormatter(formatter)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(fh_saved)
        logger.addHandler(ch)

        _clear_device_cache(args.device)
        run_start_time = time.time()
        if torch.cuda.is_available() and 'cuda' in str(args.device):
            try:
                torch.cuda.set_device(args.gpu)
                torch.cuda.reset_peak_memory_stats()
            except Exception as e:
                logger.warning(f"Could not reset peak memory stats: {e}")
        logger.info(f"********** Run {run + 1} starts (device={args.device}). **********")
        logger.info(f'configuration is {args}')

        # create model
        if args.model_name == 'TGAT':
            from models.TGAT import TGAT
            dynamic_backbone = TGAT(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                    time_feat_dim=args.time_feat_dim, num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout, device=args.device)
        elif args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
            from models.MemoryModel import MemoryModel, compute_src_dst_node_time_shifts
            src_node_mean_time_shift, src_node_std_time_shift, dst_node_mean_time_shift_dst, dst_node_std_time_shift = \
                compute_src_dst_node_time_shifts(train_data.src_node_ids, train_data.dst_node_ids, train_data.node_interact_times)
            
            if args.model_name == 'DyGLA':
                from models.DyGLA import DyGLA
                _dygla_kwargs = dict(
                    ablation_no_co_occurrence=getattr(args, 'ablation_no_co_occurrence', False),
                    ablation_no_struct=getattr(args, 'ablation_no_struct', False),
                    ablation_no_memory=getattr(args, 'ablation_no_memory', False),
                    ablation_1d_memory=getattr(args, 'ablation_1d_memory', False),
                    ablation_temporal_scanner=getattr(args, 'ablation_temporal_scanner', 'rwkv'),
                    memory_grad_mode=getattr(args, 'memory_grad_mode', 'differentiable'),
                    time_aware_co=getattr(args, 'time_aware_co', False),
                    triadic_co=getattr(args, 'triadic_co', False),
                    log_time_decay=getattr(args, 'log_time_decay', False),
                    co_dropout=getattr(args, 'co_dropout', 0.0),
                    ego_last_scan=getattr(args, 'ego_last_scan', False),
                    partner_mem_msg=getattr(args, 'partner_mem_msg', False),
                )
                if getattr(args, 'chunk_size', None) is not None:
                    _dygla_kwargs['chunk_size'] = args.chunk_size
                if getattr(args, 'use_checkpoint', False):
                    _dygla_kwargs['use_checkpoint'] = True
                if getattr(args, 'prune_threshold', None) is not None:
                    _dygla_kwargs['prune_threshold'] = args.prune_threshold
                dynamic_backbone = DyGLA(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                             time_feat_dim=args.time_feat_dim, channel_embedding_dim=args.channel_embedding_dim,
                                             num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout,
                                             max_input_sequence_length=args.max_input_sequence_length, device=args.device,
                                             **_dygla_kwargs)
            else:
                dynamic_backbone = MemoryModel(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                               time_feat_dim=args.time_feat_dim, model_name=args.model_name, num_layers=args.num_layers, num_heads=args.num_heads,
                                               dropout=args.dropout, src_node_mean_time_shift=src_node_mean_time_shift, src_node_std_time_shift=src_node_std_time_shift,
                                               dst_node_mean_time_shift_dst=dst_node_mean_time_shift_dst, dst_node_std_time_shift=dst_node_std_time_shift, device=args.device,
                                               experiment_settings = None)
        elif args.model_name == 'CAWN':
            from models.CAWN import CAWN
            dynamic_backbone = CAWN(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                    time_feat_dim=args.time_feat_dim, position_feat_dim=args.position_feat_dim, walk_length=args.walk_length,
                                    num_walk_heads=args.num_walk_heads, dropout=args.dropout, device=args.device)
        elif args.model_name == 'TCL':
            from models.TCL import TCL
            dynamic_backbone = TCL(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                   time_feat_dim=args.time_feat_dim, num_layers=args.num_layers, num_heads=args.num_heads,
                                   num_depths=args.num_neighbors + 1, dropout=args.dropout, device=args.device)
        elif args.model_name == 'GraphMixer':
            from models.GraphMixer import GraphMixer
            dynamic_backbone = GraphMixer(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                          time_feat_dim=args.time_feat_dim, num_tokens=args.num_neighbors, num_layers=args.num_layers, dropout=args.dropout, device=args.device, 
                                          experiment_settings = None)
        elif args.model_name == 'FreeDyG':
            from models.FreeDyG import FreeDyG
            dynamic_backbone = FreeDyG(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                         time_feat_dim=args.time_feat_dim, channel_embedding_dim=args.channel_embedding_dim,
                                         num_layers=args.num_layers, dropout=args.dropout, max_input_sequence_length=args.max_input_sequence_length, device=args.device)
        elif args.model_name == 'DyGFormer':
            from models.DyGFormer import DyGFormer
            dynamic_backbone = DyGFormer(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                         time_feat_dim=args.time_feat_dim, channel_embedding_dim=args.channel_embedding_dim, patch_size=args.patch_size,
                                         num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout,
                                         max_input_sequence_length=args.max_input_sequence_length, device=args.device, 
                                         experiment_settings = None)
        elif args.model_name == 'DyGMamba':
            from models.DyGMamba import DyGMamba
            from mamba_ssm.models.config_mamba import MambaConfig
            config = MambaConfig()
            config.ssm_cfg = {"d_state": args.d_state, "d_conv": args.d_conv, "expand": args.expand}
            dynamic_backbone = DyGMamba(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                         time_feat_dim=args.time_feat_dim, config=config, channel_embedding_dim=args.channel_embedding_dim, 
                                         patch_size=args.patch_size, num_layers=args.num_layers, dropout=args.dropout, 
                                         max_input_sequence_length=args.max_input_sequence_length, device=args.device, 
                                         experiment_settings=None, logger=logger)
        else:
            raise ValueError(f"Wrong value for model_name {args.model_name}!")
        if args.model_name == 'DyGLA':
            merge_dim = getattr(args, 'output_dim', args.channel_embedding_dim)
            link_predictor = MergeLayer(input_dim1=merge_dim, input_dim2=merge_dim,
                                        hidden_dim=merge_dim, output_dim=1)
        else:
            link_predictor = MergeLayer(input_dim1=node_raw_features.shape[1], input_dim2=node_raw_features.shape[1],
                                        hidden_dim=node_raw_features.shape[1], output_dim=1)
        model = nn.Sequential(dynamic_backbone, link_predictor)
        logger.info(f'model -> {model}')
        logger.info(f'model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4} B, '
                    f'{get_parameter_sizes(model) * 4 / 1024} KB, {get_parameter_sizes(model) * 4 / 1024 / 1024} MB.')

        optimizer = create_optimizer(model=model, optimizer_name=args.optimizer, learning_rate=args.learning_rate, weight_decay=args.weight_decay)

        model = convert_to_gpu(model, device=args.device)

        save_model_folder = f"./saved_models/{args.model_name}/{args.dataset_name}/{args.save_model_name}/"
        shutil.rmtree(save_model_folder, ignore_errors=True)
        os.makedirs(save_model_folder, exist_ok=True)

        early_stopping = EarlyStopping(patience=args.patience, save_model_folder=save_model_folder,
                                       save_model_name=args.save_model_name, logger=logger, model_name=args.model_name)

        loss_func = nn.BCELoss()
        telemetry_epochs = []
        verified_mem_grad = False
        args.epoch_times_list = []
        args.epoch_peak_mem_list = []

        for epoch in range(args.num_epochs):

            model.train()
            if args.model_name in ['DyRep', 'TGAT', 'TGN', 'CAWN', 'TCL', 'GraphMixer', 'DyGFormer', 'DyGMamba', 'FreeDyG', 'DyGLA']:
                model[0].set_neighbor_sampler(train_neighbor_sampler)
            if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
                model[0].memory_bank.__init_memory_bank__()

            train_losses, train_metrics = [], []
            causal_hard_neg_ratio = float(getattr(args, 'causal_hard_neg_ratio', 0.0))
            causal_rng = np.random.RandomState(int(args.seed) * 1009 + epoch) if causal_hard_neg_ratio > 0.0 else None
            causal_ptr = 0
            causal_unique_edges = []
            causal_unique_set = set()
            
            _sync_device(args.device)
            epoch_start_time = time.time()
            if torch.cuda.is_available() and 'cuda' in str(args.device):
                try:
                    torch.cuda.reset_peak_memory_stats()
                except Exception:
                    pass
            if args.model_name in ['DyGMamba']:
                mininterval = 20.0
                maxinterval = 40.0
                if args.dataset_name in ['reddit', 'Flights', 'SocialEvo', 'Contacts', 'lastfm']:
                    mininterval = 60.0
                    maxinterval = 100.0
            else:
                mininterval = 2.0
                maxinterval = 10.0
            train_idx_data_loader_tqdm = tqdm(train_idx_data_loader, ncols=120, total=len(train_idx_data_loader), miniters=40, 
                                              mininterval=mininterval, maxinterval=maxinterval)
            for batch_idx, train_data_indices in enumerate(train_idx_data_loader_tqdm):
                train_data_indices = train_data_indices.numpy()
                batch_src_node_ids, batch_dst_node_ids, batch_node_interact_times, batch_edge_ids = \
                    train_data.src_node_ids[train_data_indices], train_data.dst_node_ids[train_data_indices], \
                    train_data.node_interact_times[train_data_indices], train_data.edge_ids[train_data_indices]

                if train_neg_edge_sampler.negative_sample_strategy != 'random':
                    batch_neg_src_node_ids, batch_neg_dst_node_ids = train_neg_edge_sampler.sample(size=len(batch_src_node_ids),
                                                                                                    batch_src_node_ids=batch_src_node_ids,
                                                                                                    batch_dst_node_ids=batch_dst_node_ids,
                                                                                                    current_batch_start_time=batch_node_interact_times[0],
                                                                                                    current_batch_end_time=batch_node_interact_times[-1])
                else:
                    _, batch_neg_dst_node_ids = train_neg_edge_sampler.sample(size=len(batch_src_node_ids))
                    batch_neg_src_node_ids = batch_src_node_ids
                    if causal_hard_neg_ratio > 0.0:
                        batch_neg_src_node_ids, batch_neg_dst_node_ids, causal_ptr = sample_causal_past_negatives(
                            batch_src_node_ids=batch_src_node_ids,
                            batch_rand_dst_node_ids=batch_neg_dst_node_ids,
                            batch_node_interact_times=batch_node_interact_times,
                            train_data=train_data,
                            train_neighbor_sampler=train_neighbor_sampler,
                            causal_hard_neg_ratio=causal_hard_neg_ratio,
                            causal_rng=causal_rng,
                            causal_ptr=causal_ptr,
                            causal_unique_edges=causal_unique_edges,
                            causal_unique_set=causal_unique_set,
                        )

                if args.model_name in ['TGAT', 'CAWN', 'TCL']:
                    batch_src_node_embeddings, batch_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                          dst_node_ids=batch_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times,
                                                                          num_neighbors=args.num_neighbors)

                    batch_neg_src_node_embeddings, batch_neg_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_neg_src_node_ids,
                                                                          dst_node_ids=batch_neg_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times,
                                                                          num_neighbors=args.num_neighbors)
                elif args.model_name in ['JODIE', 'DyRep', 'TGN']:
                    batch_neg_src_node_embeddings, batch_neg_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_neg_src_node_ids,
                                                                          dst_node_ids=batch_neg_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times,
                                                                          edge_ids=None,
                                                                          edges_are_positive=False,
                                                                          num_neighbors=args.num_neighbors,
                                                                          pos_src_node_ids=batch_src_node_ids,
                                                                          pos_dst_node_ids=batch_dst_node_ids)

                    batch_src_node_embeddings, batch_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                          dst_node_ids=batch_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times,
                                                                          edge_ids=batch_edge_ids,
                                                                          edges_are_positive=True,
                                                                          num_neighbors=args.num_neighbors)
                elif args.model_name in ['GraphMixer']:
                    batch_src_node_embeddings, batch_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                          dst_node_ids=batch_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times,
                                                                          num_neighbors=args.num_neighbors,
                                                                          time_gap=args.time_gap,
                                                                          edge_ids=batch_edge_ids)

                    batch_neg_src_node_embeddings, batch_neg_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_neg_src_node_ids,
                                                                          dst_node_ids=batch_neg_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times,
                                                                          num_neighbors=args.num_neighbors,
                                                                          time_gap=args.time_gap, 
                                                                          edge_ids=batch_edge_ids)
                elif args.model_name in ['FreeDyG']:
                    batch_src_node_embeddings, batch_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                          dst_node_ids=batch_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times)

                    batch_neg_src_node_embeddings, batch_neg_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_neg_src_node_ids,
                                                                          dst_node_ids=batch_neg_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times)
                elif args.model_name in ['DyGFormer']:
                    batch_src_node_embeddings, batch_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                          dst_node_ids=batch_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times)

                    batch_neg_src_node_embeddings, batch_neg_dst_node_embeddings = \
                        model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_neg_src_node_ids,
                                                                          dst_node_ids=batch_neg_dst_node_ids,
                                                                          node_interact_times=batch_node_interact_times)
                elif args.model_name in ['DyGMamba', 'DyGLA']:
                    # Unified batched pass across (src, dst, neg_src, neg_dst)
                    all_ids = np.concatenate([batch_src_node_ids, batch_dst_node_ids, batch_neg_src_node_ids, batch_neg_dst_node_ids])
                    all_times = np.concatenate([batch_node_interact_times, batch_node_interact_times, batch_node_interact_times, batch_node_interact_times])
                    
                    if args.model_name == 'DyGLA':
                        all_embeddings, all_combined = model[0].compute_node_temporal_embeddings(
                            all_ids, all_times, num_pair_blocks=2
                        )
                    else:
                        all_embeddings, all_combined = model[0].compute_node_temporal_embeddings(all_ids, all_times)
                    
                    B = len(batch_src_node_ids)
                    batch_src_node_embeddings = all_embeddings[0:B]
                    batch_dst_node_embeddings = all_embeddings[B:2*B]
                    batch_neg_src_node_embeddings = all_embeddings[2*B:3*B]
                    batch_neg_dst_node_embeddings = all_embeddings[3*B:4*B]

                else:
                    raise ValueError(f"Wrong value for model_name {args.model_name}!")

                positive_probabilities = model[1](input_1=batch_src_node_embeddings, input_2=batch_dst_node_embeddings).squeeze(dim=-1).sigmoid()
                negative_probabilities = model[1](input_1=batch_neg_src_node_embeddings, input_2=batch_neg_dst_node_embeddings).squeeze(dim=-1).sigmoid()

                predicts = torch.cat([positive_probabilities, negative_probabilities], dim=0)
                labels = torch.cat([torch.ones_like(positive_probabilities), torch.zeros_like(negative_probabilities)], dim=0)

                loss = loss_func(input=predicts, target=labels)

                train_losses.append(loss.item())
                train_metrics.append(get_link_prediction_metrics(predicts=predicts, labels=labels))

                # Stage memory update messages BEFORE optimizer.step() so edge_proj uses pre-step parameters
                # identically to evaluation (eliminates train/eval parameter-step skew).
                staged_dygla_mem = None
                if args.model_name == 'DyGLA' and not getattr(args, 'ablation_no_memory', False):
                    with torch.no_grad():
                        staged_dygla_mem = model[0].prepare_edge_memory_updates(
                            batch_src_node_ids, batch_dst_node_ids, batch_node_interact_times,
                            batch_edge_ids, all_combined[0:B], all_combined[B:2*B]
                        )

                optimizer.zero_grad()
                loss.backward()

                if (not verified_mem_grad) and epoch == 0 and args.model_name == 'DyGLA':
                    if (not getattr(args, 'ablation_no_memory', False)) and getattr(args, 'memory_grad_mode', 'differentiable') in ('differentiable', 'positive_associative'):
                        if model[0].memory_bank.q_proj.weight.grad is not None:
                            q_grad_norm = model[0].memory_bank.q_proj.weight.grad.norm().item()
                            k_g = model[0].memory_bank.k_proj.weight.grad
                            k_grad_norm = k_g.norm().item() if k_g is not None else 0.0
                            gate_g = model[0].memory_bank.selection_gate[0].weight.grad
                            gate_grad_norm = gate_g.norm().item() if gate_g is not None else 0.0
                            decay_g = model[0].memory_bank.decay_projector[0].weight.grad
                            decay_grad_norm = decay_g.norm().item() if decay_g is not None else 0.0
                            need_decay = getattr(args, 'log_time_decay', False)
                            need_partner = getattr(args, 'partner_mem_msg', False)
                            part_grad_norm = 0.0
                            if need_partner and hasattr(model[0].memory_bank, 'partner_proj') and model[0].memory_bank.partner_proj.weight.grad is not None:
                                part_grad_norm = model[0].memory_bank.partner_proj.weight.grad.norm().item()
                            if (
                                q_grad_norm > 0.0
                                and (k_grad_norm > 0.0 or getattr(args, 'ablation_1d_memory', False))
                                and ((not need_decay) or decay_grad_norm > 0.0)
                                and ((not need_partner) or part_grad_norm > 0.0)
                            ):
                                verified_mem_grad = True
                                extra_p = f", partner_proj={part_grad_norm:.6f}" if need_partner else ""
                                logger.info(f"[1-Step Differentiable Memory Verified] Epoch 1, Batch {batch_idx + 1} Task Gradients: "
                                            f"q_proj={q_grad_norm:.6f}, k_proj={k_grad_norm:.6f}, "
                                            f"selection_gate={gate_grad_norm:.6f}, decay_proj={decay_grad_norm:.6f}{extra_p}")

                optimizer.step()

                # Strictly Causal Memory Update for Positive Edges AFTER forward & backward of current batch
                if args.model_name == 'DyGLA' and staged_dygla_mem is not None:
                    model[0].memory_bank.update(*staged_dygla_mem)
                elif args.model_name == 'DyGMamba' and not getattr(args, 'ablation_no_memory', False):
                    b_src = torch.from_numpy(batch_src_node_ids).long().to(model[0].device)
                    b_dst = torch.from_numpy(batch_dst_node_ids).long().to(model[0].device)
                    current_times = torch.from_numpy(batch_node_interact_times).float().to(model[0].device)
                    delta_t_src = torch.clamp(current_times - model[0].memory_bank.node_last_updated[b_src], min=0.0)
                    delta_t_dst = torch.clamp(current_times - model[0].memory_bank.node_last_updated[b_dst], min=0.0)
                    edge_f = model[0].edge_raw_features[torch.from_numpy(batch_edge_ids).long()].to(model[0].device)
                    edge_proj = model[0].projection_layer['edge'](edge_f).detach()
                    b_both = torch.cat([b_src, b_dst], dim=0)
                    feat_both = torch.cat([all_combined[0:B].detach() + edge_proj, all_combined[B:2*B].detach() + edge_proj], dim=0)
                    dt_both = torch.cat([delta_t_src, delta_t_dst], dim=0)
                    model[0].memory_bank.update(b_both, feat_both, dt_both)

                if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
                    model[0].memory_bank.detach_memory_bank()

            _sync_device(args.device)
            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time
            args.epoch_times_list.append(epoch_duration)
            epoch_peak_memory = _get_peak_mem_gb(args.device)
            args.epoch_peak_mem_list.append(epoch_peak_memory)

            if getattr(args, 'benchmark_mode', False) and epoch == 1:
                logger.info(f'average pure training epoch time, {args.epoch_times_list[-1]:.2f} seconds')
                logger.info(f'average pure peak gpu memory, {args.epoch_peak_mem_list[-1]:.2f} GB')
                sys.exit(0)

            if args.time_consumption_test == True:
                logger.info(f"train epoch run time: {epoch_duration}")

            if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
                train_backup_memory_bank = model[0].memory_bank.backup_memory_bank()

            val_losses, val_metrics = evaluate_model_link_prediction(model_name=args.model_name,
                                                                     model=model,
                                                                     neighbor_sampler=full_neighbor_sampler,
                                                                     evaluate_idx_data_loader=val_idx_data_loader,
                                                                     evaluate_neg_edge_sampler=val_neg_edge_sampler,
                                                                     evaluate_data=val_data,
                                                                     loss_func=loss_func,
                                                                     num_neighbors=args.num_neighbors,
                                                                     time_gap=args.time_gap, logger=logger)

            if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
                val_backup_memory_bank = model[0].memory_bank.backup_memory_bank()
                model[0].memory_bank.reload_memory_bank(train_backup_memory_bank)

            new_node_val_losses, new_node_val_metrics = evaluate_model_link_prediction(model_name=args.model_name,
                                                                                       model=model,
                                                                                       neighbor_sampler=full_neighbor_sampler,
                                                                                       evaluate_idx_data_loader=new_node_val_idx_data_loader,
                                                                                       evaluate_neg_edge_sampler=new_node_val_neg_edge_sampler,
                                                                                       evaluate_data=new_node_val_data,
                                                                                       loss_func=loss_func,
                                                                                       num_neighbors=args.num_neighbors,
                                                                                       time_gap=args.time_gap, logger=logger)

            if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
                model[0].memory_bank.reload_memory_bank(val_backup_memory_bank)

            train_loss_mean = float(np.mean(train_losses))
            val_loss_mean = float(np.mean(val_losses))
            new_node_val_loss_mean = float(np.mean(new_node_val_losses))

            logger.info(f'Epoch: {epoch + 1}, learning rate: {optimizer.param_groups[0]["lr"]}, train loss: {train_loss_mean:.4f}')
            epoch_telemetry = {
                "epoch": epoch + 1,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(train_loss_mean, 6),
                "val_loss": round(val_loss_mean, 6),
                "new_node_val_loss": round(new_node_val_loss_mean, 6),
                "epoch_time_seconds": round(float(epoch_duration), 3),
                "peak_vram_gb": round(float(epoch_peak_memory), 4),
            }
            for metric_name in train_metrics[0].keys():
                m_val = float(np.mean([train_metric[metric_name] for train_metric in train_metrics]))
                logger.info(f'train {metric_name}, {m_val:.4f}')
                epoch_telemetry[f"train_{metric_name}"] = round(m_val, 6)
            logger.info(f'validate loss: {val_loss_mean:.4f}')
            for metric_name in val_metrics[0].keys():
                m_val = float(np.mean([val_metric[metric_name] for val_metric in val_metrics]))
                logger.info(f'validate {metric_name}, {m_val:.4f}')
                epoch_telemetry[f"val_{metric_name}"] = round(m_val, 6)
            logger.info(f'new node validate loss: {new_node_val_loss_mean:.4f}')
            for metric_name in new_node_val_metrics[0].keys():
                m_val = float(np.mean([new_node_val_metric[metric_name] for new_node_val_metric in new_node_val_metrics]))
                logger.info(f'new node validate {metric_name}, {m_val:.4f}')
                epoch_telemetry[f"new_node_val_{metric_name}"] = round(m_val, 6)
            telemetry_epochs.append(epoch_telemetry)

            # testing is performed strictly after training from the best validation checkpoint
            val_metric_indicator = []
            for metric_name in val_metrics[0].keys():
                val_metric_indicator.append((metric_name, np.mean([val_metric[metric_name] for val_metric in val_metrics]), True))
            early_stop = early_stopping.step(val_metric_indicator, model)

            if early_stop:
                args.actual_epochs = epoch + 1
                break
        
        if not hasattr(args, 'actual_epochs'):
            args.actual_epochs = args.num_epochs

        # load the best model
        early_stopping.load_checkpoint(model)

        # evaluate the best model
        logger.info(f'get final performance on dataset {args.dataset_name}...')

        if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
            val_losses, val_metrics = evaluate_model_link_prediction(model_name=args.model_name,
                                                                     model=model,
                                                                     neighbor_sampler=full_neighbor_sampler,
                                                                     evaluate_idx_data_loader=val_idx_data_loader,
                                                                     evaluate_neg_edge_sampler=val_neg_edge_sampler,
                                                                     evaluate_data=val_data,
                                                                     loss_func=loss_func,
                                                                     num_neighbors=args.num_neighbors,
                                                                     time_gap=args.time_gap, logger=logger)

            new_node_val_losses, new_node_val_metrics = evaluate_model_link_prediction(model_name=args.model_name,
                                                                                       model=model,
                                                                                       neighbor_sampler=full_neighbor_sampler,
                                                                                       evaluate_idx_data_loader=new_node_val_idx_data_loader,
                                                                                       evaluate_neg_edge_sampler=new_node_val_neg_edge_sampler,
                                                                                       evaluate_data=new_node_val_data,
                                                                                       loss_func=loss_func,
                                                                                       num_neighbors=args.num_neighbors,
                                                                                       time_gap=args.time_gap, logger=logger)

        if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
            val_backup_memory_bank = model[0].memory_bank.backup_memory_bank()

        test_losses, test_metrics = evaluate_model_link_prediction(model_name=args.model_name,
                                                                   model=model,
                                                                   neighbor_sampler=full_neighbor_sampler,
                                                                   evaluate_idx_data_loader=test_idx_data_loader,
                                                                   evaluate_neg_edge_sampler=test_neg_edge_sampler,
                                                                   evaluate_data=test_data,
                                                                   loss_func=loss_func,
                                                                   num_neighbors=args.num_neighbors,
                                                                   time_gap=args.time_gap, logger=logger)

        if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
            model[0].memory_bank.reload_memory_bank(val_backup_memory_bank)

        new_node_test_losses, new_node_test_metrics = evaluate_model_link_prediction(model_name=args.model_name,
                                                                                     model=model,
                                                                                     neighbor_sampler=full_neighbor_sampler,
                                                                                     evaluate_idx_data_loader=new_node_test_idx_data_loader,
                                                                                     evaluate_neg_edge_sampler=new_node_test_neg_edge_sampler,
                                                                                     evaluate_data=new_node_test_data,
                                                                                     loss_func=loss_func,
                                                                                     num_neighbors=args.num_neighbors,
                                                                                     time_gap=args.time_gap, logger=logger)
        val_metric_dict, new_node_val_metric_dict, test_metric_dict, new_node_test_metric_dict = {}, {}, {}, {}

        if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
            logger.info(f'validate loss: {np.mean(val_losses):.4f}')
            for metric_name in val_metrics[0].keys():
                average_val_metric = np.mean([val_metric[metric_name] for val_metric in val_metrics])
                logger.info(f'validate {metric_name}, {average_val_metric:.4f}')
                val_metric_dict[metric_name] = float(average_val_metric)

            logger.info(f'new node validate loss: {np.mean(new_node_val_losses):.4f}')
            for metric_name in new_node_val_metrics[0].keys():
                average_new_node_val_metric = np.mean([new_node_val_metric[metric_name] for new_node_val_metric in new_node_val_metrics])
                logger.info(f'new node validate {metric_name}, {average_new_node_val_metric:.4f}')
                new_node_val_metric_dict[metric_name] = float(average_new_node_val_metric)

        logger.info(f'test loss: {np.mean(test_losses):.4f}')
        for metric_name in test_metrics[0].keys():
            average_test_metric = np.mean([test_metric[metric_name] for test_metric in test_metrics])
            logger.info(f'test {metric_name}, {average_test_metric:.4f}')
            test_metric_dict[metric_name] = float(average_test_metric)

        logger.info(f'new node test loss: {np.mean(new_node_test_losses):.4f}')
        for metric_name in new_node_test_metrics[0].keys():
            average_new_node_test_metric = np.mean([new_node_test_metric[metric_name] for new_node_test_metric in new_node_test_metrics])
            logger.info(f'new node test {metric_name}, {average_new_node_test_metric:.4f}')
            new_node_test_metric_dict[metric_name] = float(average_new_node_test_metric)

        single_run_time = time.time() - run_start_time
        peak_memory = _get_peak_mem_gb(args.device)
        logger.info(f'Run {run + 1} cost {single_run_time:.2f} seconds.')
        logger.info(f'Run {run + 1} peak memory {peak_memory:.2f} GB.')
        training_times.append(single_run_time)
        peak_memories.append(peak_memory)

        if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
            val_metric_all_runs.append(val_metric_dict)
            new_node_val_metric_all_runs.append(new_node_val_metric_dict)
        test_metric_all_runs.append(test_metric_dict)
        new_node_test_metric_all_runs.append(new_node_test_metric_dict)

        if run < args.num_runs - 1:
            logger.removeHandler(fh)
            logger.removeHandler(fh_saved)
            logger.removeHandler(ch)

        save_result_folder = f"./saved_results/{args.model_name}/{args.dataset_name}"
        os.makedirs(save_result_folder, exist_ok=True)
        save_result_path = os.path.join(save_result_folder, f"{args.save_model_name}.json")
        save_telemetry_path = os.path.join(save_result_folder, f"{args.save_model_name}_telemetry.json")

        if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
            result_obj = {
                "validate metrics": {metric_name: f'{val_metric_dict[metric_name]:.4f}' for metric_name in val_metric_dict},
                "new node validate metrics": {metric_name: f'{new_node_val_metric_dict[metric_name]:.4f}' for metric_name in new_node_val_metric_dict},
                "test metrics": {metric_name: f'{test_metric_dict[metric_name]:.4f}' for metric_name in test_metric_dict},
                "new node test metrics": {metric_name: f'{new_node_test_metric_dict[metric_name]:.4f}' for metric_name in new_node_test_metric_dict}
            }
        else:
            result_obj = {
                "test metrics": {metric_name: f'{test_metric_dict[metric_name]:.4f}' for metric_name in test_metric_dict},
                "new node test metrics": {metric_name: f'{new_node_test_metric_dict[metric_name]:.4f}' for metric_name in new_node_test_metric_dict}
            }

        with open(save_result_path, 'w') as file:
            file.write(json.dumps(result_obj, indent=4))

        telemetry_payload = {
            "git_commit": get_git_commit_hash(),
            "model_name": args.model_name,
            "dataset_name": args.dataset_name,
            "negative_sample_strategy": args.negative_sample_strategy,
            "seed": args.seed,
            "device": str(args.device),
            "comments": ablation_tag,
            "memory_grad_mode": getattr(args, "memory_grad_mode", "differentiable"),
            "time_aware_co": getattr(args, "time_aware_co", False),
            "triadic_co": getattr(args, "triadic_co", False),
            "log_time_decay": getattr(args, "log_time_decay", False),
            "co_dropout": getattr(args, "co_dropout", 0.0),
            "causal_hard_neg_ratio": getattr(args, "causal_hard_neg_ratio", 0.0),
            "ego_last_scan": getattr(args, "ego_last_scan", False),
            "partner_mem_msg": getattr(args, "partner_mem_msg", False),
            "ablation_no_co_occurrence": getattr(args, "ablation_no_co_occurrence", False),
            "ablation_no_struct": getattr(args, "ablation_no_struct", False),
            "ablation_no_memory": getattr(args, "ablation_no_memory", False),
            "ablation_1d_memory": getattr(args, "ablation_1d_memory", False),
            "ablation_temporal_scanner": getattr(args, "ablation_temporal_scanner", "rwkv"),
            "channel_embedding_dim": args.channel_embedding_dim,
            "max_input_sequence_length": args.max_input_sequence_length,
            "num_neighbors": args.num_neighbors,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "dropout": args.dropout,
            "epochs_run": len(telemetry_epochs),
            "run_time_seconds": round(float(single_run_time), 3),
            "peak_vram_gb": round(float(peak_memory), 4),
            "test_metrics": test_metric_dict,
            "new_node_test_metrics": new_node_test_metric_dict,
            "epochs": telemetry_epochs,
        }
        with open(save_telemetry_path, 'w') as file:
            json.dump(telemetry_payload, file, indent=2)

        _clear_device_cache(args.device)

    def _safe_std(vals):
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    # store the average metrics at the log of the last run
    logger.info(f'metrics over {args.num_runs} runs:')
    logger.info(f'average training time, {np.mean(training_times):.2f} seconds')
    logger.info(f'average peak gpu memory, {np.mean(peak_memories):.2f} GB')

    if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
        for metric_name in val_metric_all_runs[0].keys():
            vals = [val_metric_single_run[metric_name] for val_metric_single_run in val_metric_all_runs]
            logger.info(f'validate {metric_name}, {vals}')
            logger.info(f'average validate {metric_name}, {np.mean(vals):.4f} ± {_safe_std(vals):.4f}')

        for metric_name in new_node_val_metric_all_runs[0].keys():
            vals = [new_node_val_metric_single_run[metric_name] for new_node_val_metric_single_run in new_node_val_metric_all_runs]
            logger.info(f'new node validate {metric_name}, {vals}')
            logger.info(f'average new node validate {metric_name}, {np.mean(vals):.4f} ± {_safe_std(vals):.4f}')

    for metric_name in test_metric_all_runs[0].keys():
        vals = [test_metric_single_run[metric_name] for test_metric_single_run in test_metric_all_runs]
        logger.info(f'test {metric_name}, {vals}')
        logger.info(f'average test {metric_name}, {np.mean(vals):.4f} ± {_safe_std(vals):.4f}')

    for metric_name in new_node_test_metric_all_runs[0].keys():
        vals = [new_node_test_metric_single_run[metric_name] for new_node_test_metric_single_run in new_node_test_metric_all_runs]
        logger.info(f'new node test {metric_name}, {vals}')
        logger.info(f'average new node test {metric_name}, {np.mean(vals):.4f} ± {_safe_std(vals):.4f}')

    ablation_str = getattr(args, 'comments', None) or 'default'
    csv_path = 'dygla_paper_results.csv'
    write_header = not os.path.exists(csv_path)
        
    with open(csv_path, 'a') as f:
        if write_header:
            f.write("Dataset,Model,Negative_Sampling,Ablation_Config,Batch_Size,Num_Neighbors,Seq_Len,Num_Layers,Num_Heads,LR,Time_Per_Epoch,Peak_Mem_Per_Epoch,Epochs_Run,Test_AP,Test_AUC,New_Test_AP,New_Test_AUC\n")
        
        def get_metric(metric_dict_list, metric_name):
            if not metric_dict_list or not metric_dict_list[0]: return 0.0
            vals = []
            for run in metric_dict_list:
                val = 0.0
                for k, v in run.items():
                    if metric_name == k:
                        val = float(v)
                        break
                    elif metric_name == 'average_precision' and ('ap' in k.lower() or 'precision' in k.lower()):
                        val = float(v)
                        break
                    elif metric_name == 'roc_auc' and ('auc' in k.lower() or 'roc' in k.lower()):
                        val = float(v)
                        break
                vals.append(val)
            return float(np.mean(vals))
            
        test_ap = get_metric(test_metric_all_runs, 'average_precision')
        test_auc = get_metric(test_metric_all_runs, 'roc_auc')
        new_test_ap = get_metric(new_node_test_metric_all_runs, 'average_precision')
        new_test_auc = get_metric(new_node_test_metric_all_runs, 'roc_auc')
        
        avg_time_per_epoch = np.mean(getattr(args, 'epoch_times_list', [0.0]))
        avg_peak_mem_per_epoch = np.mean(getattr(args, 'epoch_peak_mem_list', [0.0]))
        epochs_run = getattr(args, 'actual_epochs', args.num_epochs)
        
        neg_sampling = args.negative_sample_strategy
        
        f.write(f"{args.dataset_name},{args.model_name},{neg_sampling},{ablation_str},{args.batch_size},{args.num_neighbors},{args.max_input_sequence_length},{args.num_layers},{args.num_heads},{args.learning_rate},{avg_time_per_epoch:.2f},{avg_peak_mem_per_epoch:.2f},{epochs_run},{test_ap:.4f},{test_auc:.4f},{new_test_ap:.4f},{new_test_auc:.4f}\n")
    
    sys.exit()
