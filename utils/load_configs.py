from typing import *
import argparse
import sys
import torch


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {'false', 'f', '0', 'no', 'n'}:
        return False
    elif value.lower() in {'true', 't', '1', 'yes', 'y'}:
        return True
    raise ValueError(f'{value} is not a valid boolean value')


class ExperimentSetting:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __setattr__(self, key, value):
        self.__dict__[key] = value

    def __getattr__(self, item):
        return f"Attribute '{item}' not found."
    
    def __str__(self):
        attrs = [f"{key}={value}" for key, value in self.__dict__.items()]
        return f"Namespace({', '.join(attrs)})"
    
    def __repr__(self):
        attrs = [f"{key}={value}" for key, value in self.__dict__.items()]
        return f"Namespace({', '.join(attrs)})"


def get_explicit_cli_args(parser: argparse.ArgumentParser, argv: list):
    """
    collect the argparse destinations that were explicitly given on the command line,
    so preset configurations never silently overwrite what the user asked for
    :param parser: argparse.ArgumentParser, the parser holding the option definitions
    :param argv: list, the raw argument tokens (without the program name)
    :return: set of dest names
    """
    option_to_dest = {}
    for action in parser._actions:
        for option_string in action.option_strings:
            option_to_dest[option_string] = action.dest

    explicit = set()
    for token in argv or []:
        if not isinstance(token, str) or not token.startswith('-'):
            continue
        option_string = token.split('=', 1)[0]
        if option_string in option_to_dest:
            explicit.add(option_to_dest[option_string])
    return explicit


def get_link_prediction_args(is_evaluation: bool = False, args_list=None):
    """
    get the args for the link prediction task
    :param is_evaluation: boolean, whether in the evaluation process
    :return:
    """
    # arguments
    parser = argparse.ArgumentParser('Interface for the link prediction task')
    parser.add_argument('--dataset_name', type=str, help='dataset to be used', default='wikipedia',
                        choices=['wikipedia', 'reddit', 'mooc', 'lastfm', 'myket', 'enron', 'SocialEvo', 'uci', 'Flights', 'CanParl', 'USLegis', 'UNtrade', 'UNvote', 'Contacts'])
    parser.add_argument('--batch_size', type=int, default=200, help='batch size')
    parser.add_argument('--model_name', type=str, default='DyGFormer', help='name of the model, note that EdgeBank is only applicable for evaluation',
                        choices=['JODIE', 'DyRep', 'TGAT', 'TGN', 'CAWN', 'EdgeBank', 'TCL', 'GraphMixer', 'DyGFormer', 'DyGMamba', 'FreeDyG', 'DyGLA'])
    parser.add_argument('--gpu', type=int, default=0, help='number of gpu to use')
    parser.add_argument('--num_neighbors', type=int, default=20, help='number of neighbors to sample for each node') # for GraphMixer and TCL
    parser.add_argument('--sample_neighbor_strategy', type=str, default='recent', choices=['uniform', 'recent', 'time_interval_aware'], help='how to sample historical neighbors')
    parser.add_argument('--time_scaling_factor', default=1e-6, type=float, help='the hyperparameter that controls the sampling preference with time interval, '
                        'a large time_scaling_factor tends to sample more on recent links, 0.0 corresponds to uniform sampling, '
                        'it works when sample_neighbor_strategy == time_interval_aware')
    parser.add_argument('--num_walk_heads', type=int, default=8, help='number of heads used for the attention in walk encoder')
    parser.add_argument('--num_heads', type=int, default=2, help='number of heads used in attention layer')
    parser.add_argument('--num_layers', type=int, default=2, help='number of model layers')
    parser.add_argument('--walk_length', type=int, default=1, help='length of each random walk')
    parser.add_argument('--time_gap', type=int, default=2000, help='time gap for neighbors to compute node features')
    parser.add_argument('--time_feat_dim', type=int, default=100, help='dimension of the time embedding')
    parser.add_argument('--position_feat_dim', type=int, default=172, help='dimension of the position embedding')
    parser.add_argument('--edge_bank_memory_mode', type=str, default='unlimited_memory', help='how memory of EdgeBank works',
                        choices=['unlimited_memory', 'time_window_memory', 'repeat_threshold_memory'])
    parser.add_argument('--time_window_mode', type=str, default='fixed_proportion', help='how to select the time window size for time window memory',
                        choices=['fixed_proportion', 'repeat_interval'])
    parser.add_argument('--patch_size', type=int, default=1, help='patch size')
    parser.add_argument('--channel_embedding_dim', type=int, default=50, help='dimension of each channel embedding')
    parser.add_argument('--max_input_sequence_length', type=int, default=32, help='maximal length of the input sequence of each node')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout rate')
    parser.add_argument('--num_epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--optimizer', type=str, default='Adam', choices=['SGD', 'Adam', 'RMSprop'], help='name of optimizer')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='weight decay')
    parser.add_argument('--patience', type=int, default=20, help='patience for early stopping')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='ratio of validation set')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='ratio of test set')
    parser.add_argument('--num_runs', type=int, default=5, help='number of runs')
    parser.add_argument('--test_interval_epochs', type=int, default=10, help='how many epochs to perform testing once')
    parser.add_argument('--negative_sample_strategy', type=str, default='random', choices=['random', 'historical', 'inductive'],
                        help='strategy for the negative edge sampling')
    parser.add_argument('--load_best_configs', action='store_true', default=False, help='whether to load the best configurations')
    
    parser.add_argument('--comments', type=str, default=None, help='comments is the noticification to save model')
    parser.add_argument('--d_state', type=int, default=16, help='mamba state dimension')
    parser.add_argument('--d_conv', type=int, default=4, help='mamba conv1d kernel size')
    parser.add_argument('--expand', type=int, default=2, help='mamba hidden states expand')
    
    parser.add_argument('--time_consumption_test', type=str_to_bool, default=False, help='whether to print run time of each epoch')
    parser.add_argument('--benchmark_mode', action='store_true', help='Force 1 epoch for benchmarking.')
    
    # Architectural Ablation Flags
    parser.add_argument('--ablation', action='store_true', help='Run all ablation configurations automatically.')
    parser.add_argument('--ablation_no_co_occurrence', action='store_true', help='Turn off the Neighbor Co-occurrence Branch only.')
    parser.add_argument('--ablation_no_struct', action='store_true', help='Turn off the Structural Cross-Attention Branch only.')
    parser.add_argument('--ablation_no_memory', action='store_true', help='Turn off the Matrix Memory Bank completely.')
    parser.add_argument('--ablation_1d_memory', action='store_true', help='Flatten Matrix Memory back to JODIE/TGN 1D styling.')
    parser.add_argument('--ablation_temporal_scanner', type=str, default='rwkv', choices=['rwkv', 'rwkv_single', 'gru', 'none'], help='Replace RWKV Sequence Block.')
    parser.add_argument('--memory_grad_mode', type=str, default='positive_associative', choices=['positive_associative', 'differentiable', 'detached', 'frozen_reservoir'],
                        help='Memory updater training mode: positive_associative (default, unit-mean simplex key + associative S@q readout), differentiable (naive LayerNorm key), detached, or frozen_reservoir.')
    parser.add_argument('--time_aware_co', action='store_true', default=False,
                        help='Inject time-modulated co-occurrence into RWKV-6 with recency-weighted pooling (fixes static co-occurrence shortcut).')
    parser.add_argument('--triadic_co', action='store_true', default=False,
                        help='Ego-excluded triadic co-occurrence: counts strictly shared neighbors w in (N(u) cap N(v)) \\ {u,v}, eliminating direct-edge memorization.')
    parser.add_argument('--log_time_decay', action='store_true', default=False,
                        help='Power-law Ebbinghaus forgetting (1 + delta_t)^(-alpha) in MatrixMemory with first-interaction guard (fixes float32 underflow).')
    parser.add_argument('--co_dropout', type=float, default=0.0,
                        help='Pair-synchronized stochastic branch dropout on co-occurrence stream during training (prevents shortcut starvation).')
    parser.add_argument('--causal_hard_neg_ratio', type=float, default=0.0,
                        help='Fraction of training negatives mined causally from past train_data (< batch_start_time) to prevent static co-occurrence shortcutting.')
    parser.add_argument('--ego_last_scan', action='store_true', default=False,
                        help='Place ego query token (Delta t = 0) at the chronological end of the causal sequence scan instead of slot 0.')
    parser.add_argument('--partner_mem_msg', action='store_true', default=False,
                        help='Include live-differentiable counterpart node projection in MatrixMemory updates.')

    # Memory Efficiency Flags for DyGLA (long sequences / small GPUs)
    parser.add_argument('--chunk_size', type=int, default=None,
                        help='RWKV chunk size. Smaller = less VRAM (e.g. 32). Default: min(64, seq_len).')
    parser.add_argument('--use_checkpoint', action='store_true',
                        help='Enable gradient checkpointing in RWKV (trades speed for VRAM).')
                        
    # Adaptive Architecture Pruning (disabled by default for deterministic benchmarking)
    parser.add_argument('--prune_threshold', type=float, default=0.0,
                        help='Threshold for dropping structural/co-occurrence branches dynamically (default: 0.0 = disabled).')
    parser.add_argument('--force', action='store_true',
                        help='Re-run even if per-seed telemetry JSON already exists on disk.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional explicit seed index to run (e.g. --seed 1 runs only seed 1 in an isolated process).')


    try:
        args = parser.parse_args()
        args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else ('mps' if torch.backends.mps.is_available() else 'cpu')
        explicit_args = get_explicit_cli_args(parser, sys.argv[1:])
    except:
        args = parser.parse_args(args_list)
        args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else ('mps' if torch.backends.mps.is_available() else 'cpu')
        explicit_args = get_explicit_cli_args(parser, args_list)

    if args.model_name == 'EdgeBank':
        assert is_evaluation, 'EdgeBank is only applicable for evaluation!'

    if args.model_name == 'DyGLA':
        load_link_prediction_dygla(args=args, is_evaluation=is_evaluation, explicit_args=explicit_args)
    elif args.model_name in ['DyGMamba']:
        load_link_prediction_mamba(args=args, is_evaluation=is_evaluation, explicit_args=explicit_args)
    elif args.load_best_configs:
        load_link_prediction_best_configs(args=args)

    if getattr(args, 'benchmark_mode', False):
        args.num_epochs = 2

    return args


def load_link_prediction_dygla(args: argparse.Namespace, is_evaluation=False, explicit_args=None):
    """
    Paper presets for DyG-LA dynamic link prediction.
    Explicit CLI flags always take precedence.
    """
    explicit_args = explicit_args or set()

    def _set(name, value):
        if name not in explicit_args:
            setattr(args, name, value)

    _set('num_layers', 2)
    _set('num_heads', 8)
    _set('channel_embedding_dim', 128)
    _set('batch_size', 200)
    _set('learning_rate', 0.00005)
    _set('num_epochs', 100)
    _set('patience', 20)
    _set('dropout', 0.1)

    ds = args.dataset_name.lower()
    if ds == 'wikipedia':
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 100)
        _set('dropout', 0.2)
    elif ds == 'reddit':
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 100)
        _set('dropout', 0.2)
    elif ds == 'mooc':
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 32)
        _set('learning_rate', 0.0001)
    elif ds == 'lastfm':
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 32)
    elif ds == 'enron':
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 32)
    elif ds == 'uci':
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 100)
        _set('dropout', 0.2)
    elif ds == 'canparl':
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 32)
        _set('batch_size', 200)
    elif ds == 'untrade':
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 32)
    else:
        _set('max_input_sequence_length', 32)
        _set('num_neighbors', 32)


def load_link_prediction_mamba(args: argparse.Namespace, is_evaluation=False, explicit_args=None):
    """
    apply the built-in per-dataset presets for DyGMamba.

    Anything the user passed on the command line wins: these presets only fill in the
    values that were left unspecified. Without this guard the presets silently discarded
    every hyperparameter given by the caller (e.g. --num_epochs, --batch_size,
    --max_input_sequence_length), which made scripted sweeps run a completely different
    configuration from the one they requested.
    """
    explicit_args = explicit_args or set()

    def _set(name, value):
        if name not in explicit_args:
            setattr(args, name, value)

    _set('num_layers', 2)  # 4
    _set('batch_size', 200)  # 20
    _set('max_input_sequence_length', 1024)  # 1024
    _set('num_epochs', 200)

    if args.dataset_name in ['reddit']:
        _set('batch_size', 200)
        _set('max_input_sequence_length', 64)  # 64
        _set('num_epochs', 400)
        _set('patience', 40)
        if is_evaluation:
            _set('batch_size', 600)
    elif args.dataset_name in ['enron']:
        _set('max_input_sequence_length', 256)  # 256
        _set('batch_size', 30)  # 30
        _set('num_epochs', 200)
        _set('patience', 40)
        if is_evaluation:
            _set('batch_size', 200)
    elif args.dataset_name in ['SocialEvo']:
        _set('max_input_sequence_length', 64)  # 32
        _set('batch_size', 200)
        _set('num_epochs', 200)
        _set('patience', 40)
    elif args.dataset_name in ['USLegis']:
        _set('max_input_sequence_length', 272)  # 272
        _set('batch_size', 20)  # 200
        _set('patch_size', 8)
        _set('num_epochs', 200)  # 500
        _set('patience', 40)  # 40
        if is_evaluation:
            _set('batch_size', 40)
    elif args.dataset_name in ['UNtrade']:
        _set('max_input_sequence_length', 256)  # 256
        _set('batch_size', 100)
        _set('num_epochs', 200)
        _set('patience', 40)
        _set('patch_size', 8)
        if is_evaluation:
            _set('batch_size', 600)
    elif args.dataset_name in ['Contacts']:
        _set('max_input_sequence_length', 32)  # 32
        _set('batch_size', 200)
        _set('num_epochs', 500)
        _set('patience', 40)
    elif args.dataset_name in ['lastfm']:
        _set('max_input_sequence_length', 512)  # 512
        _set('patch_size', 16)
        _set('batch_size', 100)
        _set('num_epochs', 400)
        _set('patience', 40)
    elif args.dataset_name in ['CanParl']:
        _set('max_input_sequence_length', 2048)  # 2048
        _set('batch_size', 30)
        if is_evaluation:
            _set('batch_size', 150)
    elif args.dataset_name in ['mooc']:
        _set('max_input_sequence_length', 256)  # 2048
        _set('batch_size', 200)
    elif args.dataset_name in ['UNvote']:
        _set('max_input_sequence_length', 128)  # 128
        _set('batch_size', 200)
        _set('patch_size', 4)
        _set('num_epochs', 400)
        _set('patience', 40)
        if is_evaluation:
            _set('batch_size', 100)
            _set('max_input_sequence_length', 32)
    elif args.dataset_name in ['uci']:
        _set('max_input_sequence_length', 1024)  # 1024
        _set('batch_size', 20)  # 20
        _set('patience', 40)
        if is_evaluation:
            _set('batch_size', 1000)
    elif args.dataset_name in ['wikipedia']:
        _set('max_input_sequence_length', 64)  # 64
        _set('batch_size', 200)
        _set('num_epochs', 400)
        _set('patience', 40)
        if is_evaluation:
            _set('batch_size', 1000)
    else:
        _set('max_input_sequence_length', 32)

    if is_evaluation:
        _set('batch_size', 400)

    # if args.dataset_name in ['reddit', 'UNvote']:
    #     args.dropout = 0.2
    # elif args.dataset_name in ['enron', 'USLegis', 'UNtrade', 'Contacts']:
    #     args.dropout = 0.0
    # else:
    #     args.dropout = 0.1


def load_link_prediction_best_configs(args: argparse.Namespace):
    """
    load the best configurations for the link prediction task
    :param args: argparse.Namespace
    :return:
    """
    # model specific settings
    if args.model_name == 'TGAT':
        args.num_neighbors = 20
        args.num_layers = 2
        if args.dataset_name in ['enron', 'CanParl', 'UNvote']:
            args.dropout = 0.2
        else:
            args.dropout = 0.1
        if args.dataset_name in ['reddit', 'CanParl', 'UNtrade']:
            args.sample_neighbor_strategy = 'uniform'
        else:
            args.sample_neighbor_strategy = 'recent'
    elif args.model_name in ['JODIE', 'DyRep', 'TGN']:
        args.num_neighbors = 10
        args.num_layers = 1
        if args.model_name == 'JODIE':
            if args.dataset_name in ['mooc', 'USLegis']:
                args.dropout = 0.2
            elif args.dataset_name in ['lastfm']:
                args.dropout = 0.3
            elif args.dataset_name in ['uci', 'UNtrade']:
                args.dropout = 0.4
            elif args.dataset_name in ['CanParl']:
                args.dropout = 0.0
            else:
                args.dropout = 0.1
        elif args.model_name == 'DyRep':
            if args.dataset_name in ['mooc', 'lastfm', 'enron', 'uci', 'CanParl', 'USLegis', 'Contacts']:
                args.dropout = 0.0
            else:
                args.dropout = 0.1
        else:
            assert args.model_name == 'TGN'
            if args.dataset_name in ['mooc', 'UNtrade']:
                args.dropout = 0.2
            elif args.dataset_name in ['lastfm', 'CanParl']:
                args.dropout = 0.3
            elif args.dataset_name in ['enron', 'SocialEvo']:
                args.dropout = 0.0
            else:
                args.dropout = 0.1
        if args.model_name in ['TGN', 'DyRep']:
            if args.dataset_name in ['CanParl'] or (args.model_name == 'TGN' and args.dataset_name == 'UNvote'):
                args.sample_neighbor_strategy = 'uniform'
            else:
                args.sample_neighbor_strategy = 'recent'
    elif args.model_name == 'CAWN':
        args.time_scaling_factor = 1e-6
        if args.dataset_name in ['mooc', 'SocialEvo', 'uci', 'Flights', 'UNtrade', 'UNvote', 'Contacts']:
            args.num_neighbors = 64
        elif args.dataset_name in ['lastfm', 'CanParl']:
            args.num_neighbors = 128
        else:
            args.num_neighbors = 32
        if args.dataset_name in ['CanParl']:
            args.dropout = 0.0
        else:
            args.dropout = 0.1
        args.sample_neighbor_strategy = 'time_interval_aware'
    elif args.model_name == 'EdgeBank':
        if args.negative_sample_strategy == 'random':
            if args.dataset_name in ['wikipedia', 'reddit', 'uci', 'Flights']:
                args.edge_bank_memory_mode = 'unlimited_memory'
            elif args.dataset_name in ['mooc', 'lastfm', 'enron', 'CanParl', 'USLegis']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'fixed_proportion'
            elif args.dataset_name in ['UNtrade', 'UNvote', 'Contacts']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'repeat_interval'
            else:
                assert args.dataset_name == 'SocialEvo'
                args.edge_bank_memory_mode = 'repeat_threshold_memory'
        elif args.negative_sample_strategy == 'historical':
            if args.dataset_name in ['uci', 'CanParl', 'USLegis']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'fixed_proportion'
            elif args.dataset_name in ['mooc', 'lastfm', 'enron', 'UNtrade', 'UNvote', 'Contacts']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'repeat_interval'
            else:
                assert args.dataset_name in ['wikipedia', 'reddit', 'SocialEvo', 'Flights']
                args.edge_bank_memory_mode = 'repeat_threshold_memory'
        else:
            assert args.negative_sample_strategy == 'inductive'
            if args.dataset_name in ['USLegis']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'fixed_proportion'
            elif args.dataset_name in ['uci', 'UNvote']:
                args.edge_bank_memory_mode = 'time_window_memory'
                args.time_window_mode = 'repeat_interval'
            else:
                assert args.dataset_name in ['wikipedia', 'reddit', 'mooc', 'lastfm', 'myket', 'enron',
                                             'SocialEvo', 'Flights', 'CanParl', 'UNtrade', 'Contacts']
                args.edge_bank_memory_mode = 'repeat_threshold_memory'
    elif args.model_name == 'TCL':
        args.num_neighbors = 20
        args.num_layers = 2
        if args.dataset_name in ['SocialEvo', 'uci', 'UNtrade', 'UNvote', 'Contacts']:
            args.dropout = 0.0
        elif args.dataset_name in ['CanParl']:
            args.dropout = 0.2
        elif args.dataset_name in ['USLegis']:
            args.dropout = 0.3
        else:
            args.dropout = 0.1
        if args.dataset_name in ['reddit', 'CanParl', 'USLegis', 'UNtrade', 'UNvote']:
            args.sample_neighbor_strategy = 'uniform'
        else:
            args.sample_neighbor_strategy = 'recent'
    elif args.model_name == 'GraphMixer':
        args.num_layers = 2
        if args.dataset_name in ['wikipedia']:
            args.num_neighbors = 30
        elif args.dataset_name in ['reddit', 'lastfm']:
            args.num_neighbors = 10
        else:
            args.num_neighbors = 20
        if args.dataset_name in ['wikipedia', 'reddit', 'enron']:
            args.dropout = 0.5
        elif args.dataset_name in ['mooc', 'uci', 'USLegis']:
            args.dropout = 0.4
        elif args.dataset_name in ['lastfm', 'UNvote']:
            args.dropout = 0.0
        elif args.dataset_name in ['SocialEvo']:
            args.dropout = 0.3
        elif args.dataset_name in ['Flights', 'CanParl']:
            args.dropout = 0.2
        else:
            args.dropout = 0.1
        if args.dataset_name in ['CanParl', 'UNtrade', 'UNvote']:
            args.sample_neighbor_strategy = 'uniform'
        else:
            args.sample_neighbor_strategy = 'recent'
    elif args.model_name in ['DyGFormer']:
        args.num_layers = 2
        if args.dataset_name in ['reddit']:
            args.max_input_sequence_length = 64
            args.patch_size = 2
        elif args.dataset_name in ['mooc', 'enron', 'Flights', 'USLegis', 'UNtrade']:
            args.max_input_sequence_length = 256 # 256
            args.patch_size = 8
        elif args.dataset_name in ['lastfm']:
            args.max_input_sequence_length = 512
            args.patch_size = 16
        elif args.dataset_name in ['CanParl']:
            args.max_input_sequence_length = 2048
            args.patch_size = 64
        elif args.dataset_name in ['UNvote']:
            args.max_input_sequence_length = 128
            args.patch_size = 4
        else:
            args.max_input_sequence_length = 32
            args.patch_size = 1
        assert args.max_input_sequence_length % args.patch_size == 0
        if args.dataset_name in ['reddit', 'UNvote']:
            args.dropout = 0.2
        elif args.dataset_name in ['enron', 'USLegis', 'UNtrade', 'Contacts']:
            args.dropout = 0.0
        else:
            args.dropout = 0.1
    elif args.model_name in ['FreeDyG']:
        args.num_layers = 2
        if args.dataset_name in ['reddit']:
            args.max_input_sequence_length = 64
            args.patch_size = 2
        elif args.dataset_name in ['mooc', 'Flights', 'USLegis', 'UNtrade']:
            args.max_input_sequence_length = 256
            args.patch_size = 8
        elif args.dataset_name in ['enron']:
            args.max_input_sequence_length = 256
            args.patch_size = 8
            args.batch_size = 100
        elif args.dataset_name in ['lastfm']:
            args.max_input_sequence_length = 512
            args.patch_size = 16
        elif args.dataset_name in ['CanParl']:
            args.max_input_sequence_length = 1024 # 2048
            args.patch_size = 64
        elif args.dataset_name in ['UNvote']:
            args.max_input_sequence_length = 128
            args.patch_size = 4
        else:
            args.max_input_sequence_length = 32
            args.patch_size = 1
        assert args.max_input_sequence_length % args.patch_size == 0
        if args.dataset_name in ['reddit', 'UNvote']:
            args.dropout = 0.2
        elif args.dataset_name in ['enron', 'USLegis', 'UNtrade', 'Contacts']:
            args.dropout = 0.0
        else:
            args.dropout = 0.1
    elif args.model_name in ['DyGLA']:
        args.num_neighbors = 20
        args.num_layers = 2
        args.dropout = 0.1
        args.sample_neighbor_strategy = 'recent'
    else:
        raise ValueError(f"Wrong value for model_name {args.model_name}!")


def get_node_classification_args():
    """
    get the args for the node classification task
    :return:
    """
    # arguments
    parser = argparse.ArgumentParser('Interface for the node classification task')
    parser.add_argument('--dataset_name', type=str, help='dataset to be used', default='wikipedia', choices=['wikipedia', 'reddit', 'mooc'])
    parser.add_argument('--batch_size', type=int, default=200, help='batch size')
    parser.add_argument('--model_name', type=str, default='DyGFormer', help='name of the model',
                        choices=['JODIE', 'DyRep', 'TGAT', 'TGN', 'CAWN', 'TCL', 'GraphMixer', 'DyGFormer', 'DyGMamba', 'DyGLA'])
    parser.add_argument('--gpu', type=int, default=0, help='number of gpu to use')
    parser.add_argument('--num_neighbors', type=int, default=20, help='number of neighbors to sample for each node')
    parser.add_argument('--sample_neighbor_strategy', type=str, default='recent', choices=['uniform', 'recent', 'time_interval_aware'], help='how to sample historical neighbors')
    parser.add_argument('--time_scaling_factor', default=1e-6, type=float, help='the hyperparameter that controls the sampling preference with time interval, '
                        'a large time_scaling_factor tends to sample more on recent links, 0.0 corresponds to uniform sampling, '
                        'it works when sample_neighbor_strategy == time_interval_aware')
    parser.add_argument('--num_walk_heads', type=int, default=8, help='number of heads used for the attention in walk encoder')
    parser.add_argument('--num_heads', type=int, default=2, help='number of heads used in attention layer')
    parser.add_argument('--num_layers', type=int, default=2, help='number of model layers')
    parser.add_argument('--walk_length', type=int, default=1, help='length of each random walk')
    parser.add_argument('--time_gap', type=int, default=2000, help='time gap for neighbors to compute node features')
    parser.add_argument('--time_feat_dim', type=int, default=100, help='dimension of the time embedding')
    parser.add_argument('--position_feat_dim', type=int, default=172, help='dimension of the position embedding')
    parser.add_argument('--patch_size', type=int, default=1, help='patch size')
    parser.add_argument('--channel_embedding_dim', type=int, default=50, help='dimension of each channel embedding')
    parser.add_argument('--max_input_sequence_length', type=int, default=32, help='maximal length of the input sequence of each node')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout rate')
    parser.add_argument('--num_epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--optimizer', type=str, default='Adam', choices=['SGD', 'Adam', 'RMSprop'], help='name of optimizer')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='weight decay')
    parser.add_argument('--patience', type=int, default=20, help='patience for early stopping')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='ratio of validation set')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='ratio of test set')
    parser.add_argument('--num_runs', type=int, default=5, help='number of runs')
    parser.add_argument('--test_interval_epochs', type=int, default=10, help='how many epochs to perform testing once')
    parser.add_argument('--load_best_configs', action='store_true', default=False, help='whether to load the best configurations')
    
    parser.add_argument('--comments', type=str, default=None, help='comments is the noticification to save model')
    parser.add_argument('--fine_tune', action='store_true', help='whether to unfreeze the backbone and fine-tune it end-to-end')
    parser.add_argument('--load_model_name', type=str, default=None, help='name of the pre-trained model to load (defaults to backbone_seedX)')

    parser.add_argument('--d_state', type=int, default=16, help='mamba state dimension')
    parser.add_argument('--d_conv', type=int, default=4, help='mamba conv1d kernel size')
    parser.add_argument('--expand', type=int, default=2, help='mamba hidden states expand')
    parser.add_argument('--delta_t', type=float, default=1, help='the time span of each time slot, used when equal_time_slot is True')

    # Architectural Ablation Flags
    parser.add_argument('--ablation_no_co_occurrence', action='store_true', help='Turn off the Neighbor Co-occurrence Branch only.')
    parser.add_argument('--ablation_no_struct', action='store_true', help='Turn off the Structural Cross-Attention Branch only.')
    parser.add_argument('--ablation_no_memory', action='store_true', help='Turn off the Matrix Memory Bank completely.')
    parser.add_argument('--ablation_1d_memory', action='store_true', help='Flatten Matrix Memory back to JODIE/TGN 1D styling.')
    parser.add_argument('--ablation_temporal_scanner', type=str, default='rwkv', choices=['rwkv', 'rwkv_single', 'gru', 'none'], help='Replace RWKV Sequence Block.')
    parser.add_argument('--memory_grad_mode', type=str, default='positive_associative', choices=['positive_associative', 'differentiable', 'detached', 'frozen_reservoir'],
                        help='Memory updater training mode: positive_associative (default), differentiable, detached, or frozen_reservoir.')
    parser.add_argument('--time_aware_co', action='store_true', default=False,
                        help='Inject time-modulated co-occurrence into RWKV-6 with recency-weighted pooling.')
    parser.add_argument('--triadic_co', action='store_true', default=False,
                        help='Ego-excluded triadic co-occurrence over 1-hop neighbors.')
    parser.add_argument('--log_time_decay', action='store_true', default=False,
                        help='Power-law Ebbinghaus forgetting (1 + delta_t)^(-alpha) in MatrixMemory.')
    parser.add_argument('--co_dropout', type=float, default=0.0,
                        help='Pair-synchronized stochastic branch dropout on co-occurrence stream during training.')
    parser.add_argument('--ego_last_scan', action='store_true', default=False,
                        help='Place ego query token (Delta t = 0) at the chronological end of the causal sequence scan.')
    parser.add_argument('--partner_mem_msg', action='store_true', default=False,
                        help='Include live-differentiable counterpart node projection in MatrixMemory updates.')
    parser.add_argument('--chunk_size', type=int, default=None, help='RWKV chunk size. Default: min(64, seq_len).')
    parser.add_argument('--use_checkpoint', action='store_true', help='Enable gradient checkpointing in RWKV.')
    parser.add_argument('--prune_threshold', type=float, default=0.0, help='Threshold for dropping branches dynamically (default: 0.0 = disabled).')
    parser.add_argument('--no_fine_tune', action='store_true', help='Freeze backbone and train only the MLP classifier head.')
    parser.add_argument('--seed', type=int, default=None, help='Optional explicit seed index to run in an isolated process.')

    try:
        args = parser.parse_args()
        args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else ('mps' if torch.backends.mps.is_available() else 'cpu')
        explicit_args = get_explicit_cli_args(parser, sys.argv[1:])
    except:
        parser.print_help()
        sys.exit()

    assert args.dataset_name in ['wikipedia', 'reddit', 'mooc'], f'Wrong value for dataset_name {args.dataset_name}!'
    if args.model_name == 'DyGLA':
        load_node_classification_dygla(args=args, explicit_args=explicit_args)
    elif args.model_name == 'DyGMamba':
        load_node_classification_mamba(args=args)
    elif args.load_best_configs:
        load_node_classification_best_configs(args=args)

    if getattr(args, 'no_fine_tune', False):
        args.fine_tune = False

    return args


def load_node_classification_dygla(args: argparse.Namespace, explicit_args=None):
    """
    Paper presets for DyG-LA dynamic node classification (Table 6).
    Explicit CLI flags always take precedence.
    """
    explicit_args = explicit_args or set()

    def _set(name, value):
        if name not in explicit_args:
            setattr(args, name, value)

    _set('num_layers', 2)
    _set('num_heads', 8)
    _set('channel_embedding_dim', 128)
    _set('max_input_sequence_length', 128)
    _set('batch_size', 200)
    _set('num_neighbors', 64)
    _set('learning_rate', 0.00005)
    _set('dropout', 0.3)
    _set('weight_decay', 0.00001)
    _set('num_epochs', 120)
    _set('patience', 40)
    _set('fine_tune', True)
    if args.dataset_name == 'mooc':
        _set('num_runs', 1)


def load_node_classification_best_configs(args: argparse.Namespace):
    """
    load the best configurations for the node classification task
    :param args: argparse.Namespace
    :return:
    """
    # model specific settings
    if args.model_name == 'TGAT':
        args.num_neighbors = 20
        args.num_layers = 2
        args.dropout = 0.1
        if args.dataset_name in ['reddit']:
            args.sample_neighbor_strategy = 'uniform'
        else:
            args.sample_neighbor_strategy = 'recent'
    elif args.model_name in ['JODIE', 'DyRep', 'TGN']:
        args.num_neighbors = 10
        args.num_layers = 1
        args.dropout = 0.1
        args.sample_neighbor_strategy = 'recent'
    elif args.model_name == 'CAWN':
        args.time_scaling_factor = 1e-6
        args.num_neighbors = 32
        args.dropout = 0.1
        args.sample_neighbor_strategy = 'time_interval_aware'
    elif args.model_name == 'TCL':
        args.num_neighbors = 20
        args.num_layers = 2
        args.dropout = 0.1
        if args.dataset_name in ['reddit']:
            args.sample_neighbor_strategy = 'uniform'
        else:
            args.sample_neighbor_strategy = 'recent'
    elif args.model_name == 'GraphMixer':
        args.num_layers = 2
        if args.dataset_name in ['reddit']:
            args.num_neighbors = 10
        else:
            args.num_neighbors = 30
        args.dropout = 0.5
        args.sample_neighbor_strategy = 'recent'
    elif args.model_name == 'DyGFormer':
        args.num_layers = 2
        if args.dataset_name in ['reddit']:
            args.max_input_sequence_length = 64
            args.patch_size = 2
        else:
            args.max_input_sequence_length = 32
            args.patch_size = 1
        assert args.max_input_sequence_length % args.patch_size == 0
        if args.dataset_name in ['reddit']:
            args.dropout = 0.2
        else:
            args.dropout = 0.1
    elif args.model_name in ['DyGLA']:
        args.num_neighbors = 20
        args.num_layers = 2
        args.dropout = 0.1
        args.sample_neighbor_strategy = 'recent'
    else:
        raise ValueError(f"Wrong value for model_name {args.model_name}!")



def load_node_classification_mamba(args: argparse.Namespace, is_evaluation=False):
    args.num_layers = 2 # 4
    args.batch_size = 200 # 20
    args.max_input_sequence_length = 1024 # 1024
    args.num_runs = 5
        
    if args.dataset_name in ['reddit']:
        args.batch_size = 200
        args.max_input_sequence_length = 64 #64
        args.num_epochs = 400
        args.patience = 40
    elif args.dataset_name in ['mooc']:
        args.max_input_sequence_length = 2048 # 2048
        args.batch_size = 200
        args.num_epochs = 400
        args.patience = 40
        args.patch_size = 8
    elif args.dataset_name in ['wikipedia']:
        args.max_input_sequence_length = 64 # 64
        args.batch_size = 200
        args.num_epochs = 400
        args.patience = 40
    else:
        args.max_input_sequence_length = 32

    if is_evaluation:
        args.batch_size = 400


    # if args.dataset_name in ['reddit', 'UNvote']:
    #     args.dropout = 0.2
    # elif args.dataset_name in ['enron', 'USLegis', 'UNtrade', 'Contacts']:
    #     args.dropout = 0.0
    # else:
    #     args.dropout = 0.1