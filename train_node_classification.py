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

from models.TGAT import TGAT
from models.MemoryModel import MemoryModel, compute_src_dst_node_time_shifts
from models.CAWN import CAWN
from models.TCL import TCL
from models.GraphMixer import GraphMixer
from models.DyGFormer import DyGFormer
from models.modules import MergeLayer, MLPClassifier
from utils.utils import set_random_seed, convert_to_gpu, get_parameter_sizes, create_optimizer
from utils.utils import get_neighbor_sampler
from models.DyGLA import DyGLA
from evaluate_models_utils import evaluate_model_node_classification
from utils.metrics import get_node_classification_metrics
from utils.DataLoader import get_idx_data_loader, get_node_classification_data
from utils.EarlyStopping import EarlyStopping
from utils.load_configs import get_node_classification_args, ExperimentSetting


if __name__ == "__main__":

    warnings.filterwarnings('ignore')

    # get arguments
    args = get_node_classification_args()


    # get data for training, validation and testing
    node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data = \
        get_node_classification_data(dataset_name=args.dataset_name, val_ratio=args.val_ratio, test_ratio=args.test_ratio)

    # initialize training, validation and test neighbor samplers to retrieve temporal graph without leakage
    train_neighbor_sampler = get_neighbor_sampler(data=train_data, sample_neighbor_strategy=args.sample_neighbor_strategy,
                                                  time_scaling_factor=args.time_scaling_factor, seed=0)
    full_neighbor_sampler = get_neighbor_sampler(data=full_data, sample_neighbor_strategy=args.sample_neighbor_strategy,
                                                 time_scaling_factor=args.time_scaling_factor, seed=1)

    # get data loaders
    train_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(train_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)
    val_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(val_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)
    test_idx_data_loader = get_idx_data_loader(indices_list=list(range(len(test_data.src_node_ids))), batch_size=args.batch_size, shuffle=False)

    val_metric_all_runs, test_metric_all_runs = [], []

    explicit_seed = getattr(args, 'seed', None)
    run_indices = [explicit_seed] if explicit_seed is not None else list(range(args.num_runs))

    for run in run_indices:

        set_random_seed(seed=run)

        args.seed = run
        # args.load_model_name = f'{args.model_name}_seed{args.seed}'
        if args.load_model_name is None:
            args.load_model_name = f'{args.model_name}_seed{args.seed}' \
                if args.comments == None else f'{args.model_name}_seed{args.seed}_{args.comments}'
        
        args.save_model_name = f'node_classification_{args.model_name}_seed{args.seed}' \
            if args.comments == None else f'node_classification_{args.model_name}_seed{args.seed}_{args.comments}'

        # set up logger
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
        os.makedirs(f"./logs/{args.model_name}/{args.dataset_name}/{args.save_model_name}/", exist_ok=True)
        # create file handler that logs debug and higher level messages
        fh = logging.FileHandler(f"./logs/{args.model_name}/{args.dataset_name}/{args.save_model_name}/{str(time.time())}.log")
        fh.setLevel(logging.DEBUG)
        # create console handler with a higher log level
        ch = logging.StreamHandler()
        ch.setLevel(logging.WARNING)
        # create formatter and add it to the handlers
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        # add the handlers to logger
        logger.addHandler(fh)
        logger.addHandler(ch)

        run_start_time = time.time()
        logger.info(f"********** Run {run + 1} starts. **********")

        logger.info(f'configuration is {args}')

        # create model
        if args.model_name == 'TGAT':
            dynamic_backbone = TGAT(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=full_neighbor_sampler,
                                    time_feat_dim=args.time_feat_dim, num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout, device=args.device)
        elif args.model_name in ['JODIE', 'DyRep', 'TGN']:
            # four floats that represent the mean and standard deviation of source and destination node time shifts in the training data, which is used for JODIE
            src_node_mean_time_shift, src_node_std_time_shift, dst_node_mean_time_shift_dst, dst_node_std_time_shift = \
                compute_src_dst_node_time_shifts(train_data.src_node_ids, train_data.dst_node_ids, train_data.node_interact_times)
            dynamic_backbone = MemoryModel(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=full_neighbor_sampler,
                                           time_feat_dim=args.time_feat_dim, model_name=args.model_name, num_layers=args.num_layers, num_heads=args.num_heads,
                                           dropout=args.dropout, src_node_mean_time_shift=src_node_mean_time_shift, src_node_std_time_shift=src_node_std_time_shift,
                                           dst_node_mean_time_shift_dst=dst_node_mean_time_shift_dst, dst_node_std_time_shift=dst_node_std_time_shift, device=args.device)
        elif args.model_name == 'DyGLA':
            from models.DyGLA import DyGLA
            _dygla_kwargs = dict(
                ablation_no_co_occurrence=args.ablation_no_co_occurrence,
                ablation_no_struct=args.ablation_no_struct,
                ablation_1d_memory=args.ablation_1d_memory,
                ablation_no_memory=args.ablation_no_memory,
                memory_grad_mode=args.memory_grad_mode,
                time_aware_co=getattr(args, 'time_aware_co', False),
                triadic_co=getattr(args, 'triadic_co', False),
                log_time_decay=getattr(args, 'log_time_decay', False),
                co_dropout=getattr(args, 'co_dropout', 0.0),
                ego_last_scan=getattr(args, 'ego_last_scan', False),
                partner_mem_msg=getattr(args, 'partner_mem_msg', False),
                prune_threshold=args.prune_threshold,
                ablation_temporal_scanner=args.ablation_temporal_scanner,
            )
            if getattr(args, 'chunk_size', None) is not None:
                _dygla_kwargs['chunk_size'] = args.chunk_size
            if getattr(args, 'use_checkpoint', False):
                _dygla_kwargs['use_checkpoint'] = True
            dynamic_backbone = DyGLA(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=train_neighbor_sampler,
                                         time_feat_dim=args.time_feat_dim, channel_embedding_dim=args.channel_embedding_dim,
                                         num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout,
                                         max_input_sequence_length=args.max_input_sequence_length, device=args.device,
                                         **_dygla_kwargs)
        elif args.model_name == 'CAWN':
            dynamic_backbone = CAWN(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=full_neighbor_sampler,
                                    time_feat_dim=args.time_feat_dim, position_feat_dim=args.position_feat_dim, walk_length=args.walk_length,
                                    num_walk_heads=args.num_walk_heads, dropout=args.dropout, device=args.device)
        elif args.model_name == 'TCL':
            dynamic_backbone = TCL(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=full_neighbor_sampler,
                                   time_feat_dim=args.time_feat_dim, num_layers=args.num_layers, num_heads=args.num_heads,
                                   num_depths=args.num_neighbors + 1, dropout=args.dropout, device=args.device)
        elif args.model_name == 'GraphMixer':
            dynamic_backbone = GraphMixer(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=full_neighbor_sampler,
                                          time_feat_dim=args.time_feat_dim, num_tokens=args.num_neighbors, num_layers=args.num_layers, dropout=args.dropout, device=args.device)
        elif args.model_name == 'DyGFormer':
            dynamic_backbone = DyGFormer(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=full_neighbor_sampler,
                                         time_feat_dim=args.time_feat_dim, channel_embedding_dim=args.channel_embedding_dim, patch_size=args.patch_size,
                                         num_layers=args.num_layers, num_heads=args.num_heads, dropout=args.dropout,
                                         max_input_sequence_length=args.max_input_sequence_length, device=args.device,
                                         experiment_settings = None)
        elif args.model_name == 'DyGMamba':
            from mamba_ssm.models.config_mamba import MambaConfig
            from models.DyGMamba import DyGMamba
            config = MambaConfig()
            config.ssm_cfg = {"d_state": args.d_state, "d_conv": args.d_conv, "expand": args.expand} # "d_state": 16, "d_conv": 4, "expand": 2
            dynamic_backbone = DyGMamba(node_raw_features=node_raw_features, edge_raw_features=edge_raw_features, neighbor_sampler=full_neighbor_sampler,
                                         time_feat_dim=args.time_feat_dim, config=config, channel_embedding_dim=args.channel_embedding_dim, 
                                         patch_size=args.patch_size, num_layers=args.num_layers, dropout=args.dropout, 
                                         max_input_sequence_length=args.max_input_sequence_length, device=args.device, 
                                         experiment_settings=None, logger=logger)
        else:
            raise ValueError(f"Wrong value for model_name {args.model_name}!")
        head_in_dim = args.channel_embedding_dim if args.model_name == 'DyGLA' else node_raw_features.shape[1]
        link_predictor = MergeLayer(input_dim1=head_in_dim, input_dim2=head_in_dim,
                                    hidden_dim=head_in_dim, output_dim=1)
        model = nn.Sequential(dynamic_backbone, link_predictor)

        # load the saved model in the link prediction task
        load_model_path = f"./saved_models/{args.model_name}/{args.dataset_name}/{args.load_model_name}/{args.load_model_name}.pkl"
        if os.path.exists(load_model_path):
            logger.info(f"load model {load_model_path}")
            checkpoint = torch.load(load_model_path, map_location='cpu')
            
            # Extract only the backbone weights (prefix '0.') and fix renames
            backbone_state_dict = {}
            for key, value in checkpoint.items():
                if key.startswith('0.'):
                    new_key = key[2:] # remove '0.'
                    if new_key.startswith('encoders.'):
                        new_key = new_key.replace('encoders.', 'window_encoder.', 1)
                    backbone_state_dict[new_key] = value
            
            # Load into model[0] (the backbone) with strict=False to handle new or renamed layers
            load_msg = model[0].load_state_dict(backbone_state_dict, strict=False)
            logger.info(f"Backbone load results: {load_msg}")
        else:
            logger.warning(f"Could not find model at {load_model_path}, starting from random weights.")

        # create the model for the node classification task
        node_classifier = MLPClassifier(input_dim=head_in_dim, dropout=args.dropout)
        model = nn.Sequential(model[0], node_classifier)
        logger.info(f'model -> {model}')
        logger.info(f'model name: {args.model_name}, #parameters: {get_parameter_sizes(model) * 4} B, '
                    f'{get_parameter_sizes(model) * 4 / 1024} KB, {get_parameter_sizes(model) * 4 / 1024 / 1024} MB.')

        # Fine-tuning: Uniform LR to ensure backbone and head adapt together
        if getattr(args, 'fine_tune', False):
            logger.info("Fine-tuning ENABLED: Training backbone and head at same LR.")
            model[0].train()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.5)
        else:
            logger.info("Evaluation mode: backbone is FROZEN.")
            optimizer = create_optimizer(model=model[1], optimizer_name=args.optimizer, learning_rate=args.learning_rate, weight_decay=args.weight_decay)
            scheduler = None

        model = convert_to_gpu(model, device=args.device)
        # put the node raw messages of memory-based models on device
        if args.model_name in ['JODIE', 'DyRep', 'TGN']:
            for node_id, node_raw_messages in model[0].memory_bank.node_raw_messages.items():
                new_node_raw_messages = []
                for node_raw_message in node_raw_messages:
                    new_node_raw_messages.append((node_raw_message[0].to(args.device), node_raw_message[1]))
                model[0].memory_bank.node_raw_messages[node_id] = new_node_raw_messages

        save_model_folder = f"./saved_models/{args.model_name}/{args.dataset_name}/{args.save_model_name}/"
        shutil.rmtree(save_model_folder, ignore_errors=True)
        os.makedirs(save_model_folder, exist_ok=True)

        early_stopping = EarlyStopping(patience=args.patience, save_model_folder=save_model_folder,
                                       save_model_name=args.save_model_name, logger=logger, model_name=args.model_name)

        if getattr(args, 'fine_tune', False):
            # Optional class-imbalance dampened positive weight during end-to-end fine-tuning
            num_pos = np.sum(train_data.labels)
            num_neg = len(train_data.labels) - num_pos
            pos_weight_val = np.sqrt(num_neg / num_pos) * 1.25
            logger.info(f"Fine-tuning imbalance weighting: num_pos={num_pos}, num_neg={num_neg}, pos_weight={pos_weight_val:.2f}")
            pos_weight = torch.tensor([float(pos_weight_val)], dtype=torch.float32, device=args.device)
            loss_func = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='mean')
        else:
            # Standard frozen-backbone DyGLib protocol uses unweighted binary cross-entropy
            logger.info("Frozen-backbone evaluation: using unweighted BCEWithLogitsLoss.")
            loss_func = nn.BCEWithLogitsLoss(reduction='mean')

        best_val_memory_backup = None

        for epoch in range(args.num_epochs):
            if getattr(args, 'fine_tune', False):
                model[0].train()
            else:
                model[0].eval()
            model[1].train()
            if args.model_name in ['DyRep', 'TGAT', 'TGN', 'CAWN', 'TCL', 'GraphMixer', 'DyGFormer', 'DyGMamba', 'DyGLA']:
                # training process, set the training-only neighbor sampler
                model[0].set_neighbor_sampler(train_neighbor_sampler)
            if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
                # reinitialize memory of memory-based models at the start of each epoch
                model[0].memory_bank.__init_memory_bank__()

            # store train losses, trues and predicts
            train_total_loss, train_y_trues, train_y_predicts = 0.0, [], []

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
                batch_src_node_ids, batch_dst_node_ids, batch_node_interact_times, batch_edge_ids, batch_labels = \
                    train_data.src_node_ids[train_data_indices], train_data.dst_node_ids[train_data_indices], train_data.node_interact_times[train_data_indices], \
                    train_data.edge_ids[train_data_indices], train_data.labels[train_data_indices]

                grad_context = torch.enable_grad() if getattr(args, 'fine_tune', False) else torch.no_grad()
                dygla_combined = None

                with grad_context:
                    if args.model_name in ['TGAT', 'CAWN', 'TCL']:
                        batch_src_node_embeddings, batch_dst_node_embeddings = \
                            model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                              dst_node_ids=batch_dst_node_ids,
                                                                              node_interact_times=batch_node_interact_times,
                                                                              num_neighbors=args.num_neighbors)
                    elif args.model_name in ['JODIE', 'DyRep', 'TGN']:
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
                                                                              time_gap=args.time_gap)
                    elif args.model_name in ['DyGFormer']:
                        batch_src_node_embeddings, batch_dst_node_embeddings = \
                            model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                              dst_node_ids=batch_dst_node_ids,
                                                                              node_interact_times=batch_node_interact_times)
                    elif args.model_name in ['DyGMamba']:
                        batch_src_node_embeddings, batch_dst_node_embeddings = \
                            model[0].compute_src_dst_node_temporal_embeddings(src_node_ids=batch_src_node_ids,
                                                                            dst_node_ids=batch_dst_node_ids,
                                                                            node_interact_times=batch_node_interact_times,
                                                                            edge_ids=batch_edge_ids,
                                                                            edges_are_positive=True)
                    elif args.model_name in ['DyGLA']:
                        all_ids = np.concatenate([batch_src_node_ids, batch_dst_node_ids])
                        all_times = np.concatenate([batch_node_interact_times, batch_node_interact_times])
                        all_embeddings, dygla_combined = model[0].compute_node_temporal_embeddings(
                            all_ids, all_times, num_pair_blocks=1
                        )
                        B = len(batch_src_node_ids)
                        batch_src_node_embeddings = all_embeddings[:B]
                    else:
                        raise ValueError(f"Wrong value for model_name {args.model_name}!")

                predicts_logits = model[1](x=batch_src_node_embeddings).squeeze(dim=-1)
                predicts = predicts_logits.sigmoid()
                labels = torch.from_numpy(batch_labels).float().to(predicts.device)

                loss = loss_func(input=predicts_logits, target=labels)

                train_total_loss += loss.item()
                train_y_trues.append(labels.detach())
                train_y_predicts.append(predicts.detach())

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if args.model_name == 'DyGLA' and not getattr(args, 'ablation_no_memory', False):
                    B = len(batch_src_node_ids)
                    b_src = torch.from_numpy(batch_src_node_ids).long().to(model[0].device)
                    b_dst = torch.from_numpy(batch_dst_node_ids).long().to(model[0].device)
                    current_times = torch.from_numpy(batch_node_interact_times).float().to(model[0].device)
                    delta_t_src = torch.clamp(current_times - model[0].memory_bank.node_last_updated[b_src], min=0.0)
                    delta_t_dst = torch.clamp(current_times - model[0].memory_bank.node_last_updated[b_dst], min=0.0)
                    edge_f = model[0].edge_raw_features[torch.from_numpy(batch_edge_ids).long()].to(model[0].device)
                    edge_proj = model[0].projection_layer['edge'](edge_f).detach()
                    b_both = torch.cat([b_src, b_dst], dim=0)
                    feat_both = torch.cat([dygla_combined[:B].detach() + edge_proj, dygla_combined[B:].detach() + edge_proj], dim=0)
                    dt_both = torch.cat([delta_t_src, delta_t_dst], dim=0)
                    model[0].memory_bank.update(b_both, feat_both, dt_both)

                if args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']:
                    model[0].memory_bank.detach_memory_bank()

            if scheduler is not None:
                scheduler.step()

            train_total_loss /= (batch_idx + 1)
            train_y_trues = torch.cat(train_y_trues, dim=0)
            train_y_predicts = torch.cat(train_y_predicts, dim=0)

            train_metrics = get_node_classification_metrics(predicts=train_y_predicts, labels=train_y_trues)

            val_total_loss, val_metrics = evaluate_model_node_classification(model_name=args.model_name,
                                                                             model=model,
                                                                             neighbor_sampler=full_neighbor_sampler,
                                                                             evaluate_idx_data_loader=val_idx_data_loader,
                                                                             evaluate_data=val_data,
                                                                             loss_func=loss_func,
                                                                             num_neighbors=args.num_neighbors,
                                                                             time_gap=args.time_gap)
            val_mem_snapshot = model[0].memory_bank.backup_memory_bank() if args.model_name == 'DyGLA' else None

            logger.info(f'Epoch: {epoch + 1}, learning rate: {optimizer.param_groups[0]["lr"]}, train loss: {train_total_loss:.4f}')
            for metric_name in train_metrics.keys():
                logger.info(f'train {metric_name}, {train_metrics[metric_name]:.4f}')
            logger.info(f'validate loss: {val_total_loss:.4f}')
            for metric_name in val_metrics.keys():
                logger.info(f'validate {metric_name}, {val_metrics[metric_name]:.4f}')

            # select the best model strictly based on validation metrics
            val_metric_indicator = []
            for metric_name in val_metrics.keys():
                val_metric_indicator.append((metric_name, val_metrics[metric_name], True))
            early_stop = early_stopping.step(val_metric_indicator, model)
            if early_stopping.counter == 0 and val_mem_snapshot is not None:
                best_val_memory_backup = val_mem_snapshot

            if early_stop:
                break

        # load the best model and restore its post-validation memory state
        early_stopping.load_checkpoint(model)
        if args.model_name == 'DyGLA' and best_val_memory_backup is not None:
            model[0].memory_bank.reload_memory_bank(best_val_memory_backup)

        # evaluate the best model
        logger.info(f'get final performance on dataset {args.dataset_name}...')

        # the saved best model of memory-based models cannot perform validation since the stored memory has been updated by validation data
        if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
            val_total_loss, val_metrics = evaluate_model_node_classification(model_name=args.model_name,
                                                                             model=model,
                                                                             neighbor_sampler=full_neighbor_sampler,
                                                                             evaluate_idx_data_loader=val_idx_data_loader,
                                                                             evaluate_data=val_data,
                                                                             loss_func=loss_func,
                                                                             num_neighbors=args.num_neighbors,
                                                                             time_gap=args.time_gap)

        test_total_loss, test_metrics = evaluate_model_node_classification(model_name=args.model_name,
                                                                           model=model,
                                                                           neighbor_sampler=full_neighbor_sampler,
                                                                           evaluate_idx_data_loader=test_idx_data_loader,
                                                                           evaluate_data=test_data,
                                                                           loss_func=loss_func,
                                                                           num_neighbors=args.num_neighbors,
                                                                           time_gap=args.time_gap)

        # store the evaluation metrics at the current run
        val_metric_dict, test_metric_dict = {}, {}

        if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
            logger.info(f'validate loss: {val_total_loss:.4f}')
            for metric_name in val_metrics.keys():
                val_metric = val_metrics[metric_name]
                logger.info(f'validate {metric_name}, {val_metric:.4f}')
                val_metric_dict[metric_name] = val_metric

        logger.info(f'test loss: {test_total_loss:.4f}')
        for metric_name in test_metrics.keys():
            test_metric = test_metrics[metric_name]
            logger.info(f'test {metric_name}, {test_metric:.4f}')
            test_metric_dict[metric_name] = test_metric

        single_run_time = time.time() - run_start_time
        logger.info(f'Run {run + 1} cost {single_run_time:.2f} seconds.')

        if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
            val_metric_all_runs.append(val_metric_dict)
        test_metric_all_runs.append(test_metric_dict)

        # avoid the overlap of logs
        if run < args.num_runs - 1:
            logger.removeHandler(fh)
            logger.removeHandler(ch)

        # save model result
        if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
            result_json = {
                "validate metrics": {metric_name: f'{val_metric_dict[metric_name]:.4f}' for metric_name in val_metric_dict},
                "test metrics": {metric_name: f'{test_metric_dict[metric_name]:.4f}' for metric_name in test_metric_dict}
            }
        else:
            result_json = {
                "test metrics": {metric_name: f'{test_metric_dict[metric_name]:.4f}' for metric_name in test_metric_dict}
            }
        result_json = json.dumps(result_json, indent=4)

        save_result_folder = f"./saved_results/{args.model_name}/{args.dataset_name}"
        os.makedirs(save_result_folder, exist_ok=True)
        save_result_path = os.path.join(save_result_folder, f"{args.save_model_name}.json")

        with open(save_result_path, 'w') as file:
            file.write(result_json)

    # store the average metrics at the log of the last run
    n_completed = len(test_metric_all_runs)
    ddof = 1 if n_completed > 1 else 0
    logger.info(f'metrics over {n_completed} runs:')

    if not (args.model_name in ['JODIE', 'DyRep', 'TGN', 'DyGLA']):
        for metric_name in val_metric_all_runs[0].keys():
            logger.info(f'validate {metric_name}, {[val_metric_single_run[metric_name] for val_metric_single_run in val_metric_all_runs]}')
            logger.info(f'average validate {metric_name}, {np.mean([val_metric_single_run[metric_name] for val_metric_single_run in val_metric_all_runs]):.4f} '
                        f'± {np.std([val_metric_single_run[metric_name] for val_metric_single_run in val_metric_all_runs], ddof=ddof):.4f}')

    for metric_name in test_metric_all_runs[0].keys():
        logger.info(f'test {metric_name}, {[test_metric_single_run[metric_name] for test_metric_single_run in test_metric_all_runs]}')
        logger.info(f'average test {metric_name}, {np.mean([test_metric_single_run[metric_name] for test_metric_single_run in test_metric_all_runs]):.4f} '
                    f'± {np.std([test_metric_single_run[metric_name] for test_metric_single_run in test_metric_all_runs], ddof=ddof):.4f}')

    sys.exit()
