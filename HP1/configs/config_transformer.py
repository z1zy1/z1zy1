from ast import literal_eval
import copy
import yaml
import numpy as np
from utils.attr_dict import AttrDict

__C = AttrDict()
cfg = __C

# --------------------------------------------------------------------------- #
# general options
# --------------------------------------------------------------------------- #
__C.exp_dir = './experiments'
__C.exp_name = ''
__C.gpu_id= [0]
__C.experiment_group = ''
__C.description = ''
__C.tags = []

# --------------------------------------------------------------------------- #
# logger options
# --------------------------------------------------------------------------- #
__C.logger = AttrDict()
__C.logger.display_id = 2
__C.logger.display_winsize = 25
__C.logger.display_port = 8097

# --------------------------------------------------------------------------- #
# model options
# --------------------------------------------------------------------------- #
__C.model = AttrDict()
__C.model.type = ''
__C.model.enable_aux_mask = False
__C.model.use_aux_mask = False
__C.model.semantic_input_mode = 'none'
__C.model.num_mask_classes = 1
__C.model.num_semantic_classes = 0
__C.model.semantic_fusion_heads = 8
__C.model.semantic_fusion_dropout = 0.1
__C.model.semantic_fusion_gamma_init = 0.1
__C.model.semantic_fusion_gamma_max = 0.0
__C.model.semantic_fusion_norm_mode = 'legacy_post_norm'
__C.model.semantic_fusion_sparse_change_tokens = False
__C.model.semantic_fusion_reliability_gate = False
__C.model.semantic_fusion_reliability_gate_bias = -1.5
__C.model.semantic_fusion_global_token = False
__C.model.semantic_fusion_global_token_mode = 'all_mean'
__C.model.semantic_fusion_gate_whole_adapter = False
__C.model.semantic_fusion_fixed_nonempty_gate = False
__C.model.semantic_fusion_fixed_gate_value = 1.0
__C.model.semantic_fusion_dense_local_access = False
__C.model.semantic_fusion_detach_reliability_inputs = False
__C.model.semantic_fusion_visual_consistency_gate = False
__C.model.semantic_fusion_visual_fallback = False
__C.model.semantic_fusion_warmup_steps = 0

# Encoder
__C.model.encoder = AttrDict()
__C.model.encoder.type = 'base_encoder'
__C.model.encoder.input_dim = 1024
__C.model.encoder.dim = 512
__C.model.encoder.drop_prob = 0.5

# Change Detector
# __C.model.change_detector = AttrDict()
# __C.model.change_detector.type = 'None'
# __C.model.change_detector.input_dim = 2048
# __C.model.change_detector.dim = 128

# Transformer Encoder
__C.model.transformer_encoder = AttrDict()
__C.model.transformer_encoder.type = 'None'
__C.model.transformer_encoder.input_dim = 2048
__C.model.transformer_encoder.feat_dim = 1024 + 2
__C.model.transformer_encoder.emb_dim = 512
__C.model.transformer_encoder.att_dim = 512
__C.model.transformer_encoder.att_head = 8
__C.model.transformer_encoder.att_layer = 2
__C.model.transformer_encoder.dim = 128

# Transformer Decoder
__C.model.transformer_decoder = AttrDict()
__C.model.transformer_decoder.type = 'None'
__C.model.transformer_decoder.input_dim = 2048
__C.model.transformer_decoder.word_dim = 512
__C.model.transformer_decoder.att_dim = 512
__C.model.transformer_decoder.att_head = 8
__C.model.transformer_decoder.vocab_size = 76
__C.model.transformer_decoder.seq_length = 23
__C.model.transformer_decoder.att_layer = 2
__C.model.transformer_decoder.share_wd_cls_weight = True
__C.model.transformer_decoder.label_smoothing = 0.1
# for sampling
__C.model.transformer_decoder.decoding_constraint = 1
__C.model.transformer_decoder.beam_size = 1
__C.model.transformer_decoder.sample_max = 0 # whether to be greedy or sample from multinomial
__C.model.transformer_decoder.temperature = 1.0
__C.model.transformer_decoder.start_from = 'None'

# Localization
__C.model.localization = AttrDict()
__C.model.localization.input_dim = 2048
__C.model.localization.dim = 512

# Speaker
__C.model.speaker = AttrDict()
__C.model.speaker.type = 'attention'
__C.model.speaker.img_feat_size = 1024
__C.model.speaker.input_dim = 1024
__C.model.speaker.rnn_size = 512
__C.model.speaker.embed_input_dim = 4096
__C.model.speaker.embed_dim = 512
__C.model.speaker.att_hid_size = 512
__C.model.speaker.drop_prob_lm = 0.5
__C.model.speaker.word_embed_size = 300
__C.model.speaker.rnn_num_layers = 1 # currently only supports 1
__C.model.speaker.vocab_size = 60
__C.model.speaker.seq_length = 23 # set it to max_sequence
#__C.model.speaker.subj_seq_length = 6 # set it to max_sequence
#__C.model.speaker.change_seq_length = 6 # set it to max_sequence
# for sampling
__C.model.speaker.decoding_constraint = 1
__C.model.speaker.beam_size = 1
__C.model.speaker.sample_max = 0 # whether to be greedy or sample from multinomial
__C.model.speaker.temperature = 1.0
__C.model.speaker.start_from = 'None'


# --------------------------------------------------------------------------- #
# data options
# --------------------------------------------------------------------------- #
__C.data = AttrDict()

__C.data.dataset = 'rcc_dataset'
__C.data.data_root = ''
__C.data.num_workers = 8
__C.data.seed_workers = False
__C.data.isolate_loader_rng = False
__C.data.default_feature_dir = './data/features'
__C.data.semantic_feature_dir = './data/sc_features'
__C.data.nonsemantic_feature_dir = './data/nsc_features'
__C.data.default_img_dir = './data/images'
__C.data.semantic_img_dir = './data/sc_images'
__C.data.nonsemantic_img_dir = './data/nsc_images'
__C.data.default_phase = 'A'
__C.data.semantic_phase = 'B'
__C.data.pseudo_mask_root = ''
__C.data.pseudo_mask_phase = ''
__C.data.allow_missing_pseudo_mask = False
__C.data.use_change_mask = False
__C.data.mask_type = 'binary'
__C.data.num_mask_classes = 1
__C.data.mask_label_dir = ''
__C.data.mask_label_rgb_dir = ''
__C.data.use_semantic_maps = False
__C.data.semantic_map_root = ''
__C.data.semantic_before_phase = ''
__C.data.semantic_after_phase = ''
__C.data.semantic_diff_root = ''
__C.data.semantic_diff_phase = ''
__C.data.semantic_diff_only = False
__C.data.semantic_diff_binary = False
__C.data.semantic_diff_confidence_root = ''
__C.data.semantic_diff_confidence_phase = ''
__C.data.semantic_unknown_change_class = 6
__C.data.num_semantic_classes = 0
__C.data.eval_change_nochange_split = False
__C.data.caption_json = ''
__C.data.changeflag_json = ''
__C.data.return_dict = False
__C.data.eval_anno_path = ''
__C.data.vocab_json = './data/vocab.json'
__C.data.dep_vocab_json = './data/dep_vocab.json'
__C.data.change2neg_json = './data/change2neg_changes.json'
__C.data.splits_json = './data/splits.json'
__C.data.h5_label_file = './data/labels.h5'
__C.data.h5_ref_label_file = './data/ref_labels.h5'
__C.data.type_mapping_json = './data/type_mapping_v2.json'
__C.data.semantic_relation_cache = ''

__C.data.train = AttrDict()
__C.data.train.batch_size = 128
__C.data.train.seq_per_img = 1
__C.data.train.max_samples = None

__C.data.val = AttrDict()
__C.data.val.batch_size = 64
__C.data.val.seq_per_img = 5
__C.data.val.max_samples = None

__C.data.test = AttrDict()
__C.data.test.batch_size = 1
__C.data.test.seq_per_img = 5
__C.data.test.max_samples = None

# --------------------------------------------------------------------------- #
# training options
# --------------------------------------------------------------------------- #
__C.train = AttrDict()

__C.train.snapshot_interval = 1000
__C.train.save_interval = 0
__C.train.eval_interval = 0
__C.train.finetune_steps = 0
__C.train.finetune_decoder_only = False
__C.train.start_from = None
__C.train.max_iter = 10000
__C.train.total_steps = 0
__C.train.max_epochs = 0
__C.train.seed = 1111
__C.train.deterministic = None
__C.train.benchmark = None
__C.train.log_interval = 50
__C.train.scheduled_sampling_start = 1000000
__C.train.scheduled_sampling_increase_every = 5
__C.train.scheduled_sampling_increase_prob = 0.05
__C.train.scheduled_sampling_max_prob = 0.25

__C.train.kl_div_weight = 1.0

__C.train.optim = AttrDict()
__C.train.optim.type = 'sgdmom'
__C.train.optim.lr = 0.01
__C.train.optim.alpha = 0.9
__C.train.optim.beta = 0.999
__C.train.optim.weight_decay = 5e-4
__C.train.optim.step_size = 15 # decay lr after how many epochs
__C.train.optim.gamma = 0.1 # decay rate
__C.train.optim.epsilon = 1e-08
__C.train.optim.scheduler = 'step'
__C.train.optim.warmup_steps = 0
__C.train.optim.min_lr_ratio = 0.0
__C.train.optim.pretrained_lr_scale = 1.0
__C.train.hallucinate_per_iter = 2
__C.train.adapt_per_iter = 2
__C.train.keep_rate = 0.95
__C.train.grad_clip = 1.0
__C.train.lambda_mask = 0.0
__C.train.use_aux_mask = False
__C.train.use_mask_conf_filter = False
__C.train.mask_conf_threshold = 0.5
__C.train.mask_ignore_index = -1
__C.train.use_mask_warmup = False
__C.train.mask_warmup_steps = 0
__C.train.mask_loss_type = 'bce'
__C.train.mask_bce_dice_alpha = 0.5
__C.train.mask_dice_include_background = False
__C.train.use_weak_mask_prior = False
__C.train.mask_alpha = 0.2
__C.train.use_feature_reweight = False
__C.train.use_semantic_cross_attention = False
__C.train.use_semantic_hard_gate = False
__C.train.reweight_alpha = 0.2
__C.train.detach_reweight_mask = True
__C.train.use_semantic_aux = False
__C.train.use_aux_semantic = False
__C.train.lambda_semantic = 0.05
__C.train.use_semantic_warmup = False
__C.train.semantic_warmup_start = 3000
__C.train.semantic_warmup_end = 7000
__C.train.semantic_warmup_type = 'linear'
__C.train.use_aux_warmup = False
__C.train.aux_warmup_start_ratio = 0.30
__C.train.aux_warmup_end_ratio = 0.70
__C.train.semantic_decay_start_ratio = 0.70
__C.train.semantic_decay_final_ratio = 0.50
__C.train.semantic_late_start = False
__C.train.semantic_start_iter = 5000
__C.train.semantic_loss_type = 'multilabel_bce'
__C.train.semantic_ignore_index = -1
__C.train.semantic_dice_include_background = False
__C.train.semantic_tag_file = 'configs/semantic_tags/levir_cc_object_action_tags.txt'
__C.train.semantic_aux_dropout = 0.1
__C.train.semantic_normalize_synonyms = True
__C.train.use_semantic_detach = False
__C.train.use_semantic_partial_detach = False
__C.train.use_partial_detach = False
__C.train.semantic_detach_ratio = 0.5
__C.train.semantic_update_visual = True
__C.train.use_relation_aux = False
__C.train.lambda_obj = 0.05
__C.train.lambda_act = 0.05
__C.train.lambda_rel = 0.10
__C.train.relation_aux_dropout = 0.1
__C.train.semantic_warmup_steps = 1000
__C.train.semantic_threshold = 0.5
__C.train.use_content_word_weight = False
__C.train.use_content_word_weighted_ce = False
__C.train.content_word_weight = 1.5
__C.train.max_content_word_weight = 2.0
__C.train.normalize_content_word_weights = False
__C.train.content_word_token_ids = []
__C.train.paper_selection_mode = False
__C.train.selection_strategy = 'spice_constrained_balanced'
__C.train.protocol_id = 'legacy'
__C.train.followup_registration = ''
__C.train.followup_stage = ''
__C.train.followup_config_sha256 = ''
__C.train.validation_greedy = False
__C.train.init_checkpoint = ''


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #


def merge_cfg_from_file(cfg_filename):
    """Load a yaml config file and merge it into the global config."""
    with open(cfg_filename, 'r') as f:
        yaml_cfg = AttrDict(yaml.load(f,Loader=yaml.FullLoader))
    _merge_a_into_b(yaml_cfg, __C)


def merge_cfg_from_cfg(cfg_other):
    """Merge `cfg_other` into the global config."""
    _merge_a_into_b(cfg_other, __C)


def merge_cfg_from_list(cfg_list):
    """Merge config keys, values in a list (e.g., from command line) into the
    global config. For example, `cfg_list = ['TEST.NMS', 0.5]`.
    """
    assert len(cfg_list) % 2 == 0
    for full_key, v in zip(cfg_list[0::2], cfg_list[1::2]):
        key_list = full_key.split('.')
        d = __C
        for subkey in key_list[:-1]:
            assert subkey in d, 'Non-existent key: {}'.format(full_key)
            d = d[subkey]
        subkey = key_list[-1]
        if full_key=='train.protocol_id' and v=='a0_lsce_hp_r2_v1':raise ValueError('HP controller required')
        if full_key in ('train.lsce_arm','train.lsce_stage'):
            if v not in (('h','l1','l2','l3') if full_key.endswith('arm') else ('trial','formal')):
                raise ValueError(full_key)
            d[subkey]=v
            continue
        assert subkey in d, 'Non-existent key: {}'.format(full_key)
        value = _decode_cfg_value(v)
        value = _check_and_coerce_cfg_value_type(
            value, d[subkey], subkey, full_key
        )
        d[subkey] = value


def _merge_a_into_b(a, b, stack=None):
    """Merge config dictionary a into config dictionary b, clobbering the
    options in b whenever they are also specified in a.
    """
    assert isinstance(a, AttrDict), 'Argument `a` must be an AttrDict'
    assert isinstance(b, AttrDict), 'Argument `b` must be an AttrDict'

    for k, v_ in a.items():
        full_key = '.'.join(stack) + '.' + k if stack is not None else k
        # Optional only for the new protocol, so historical config keys stay unchanged.
        if full_key=='train.protocol_id' and v_=='a0_lsce_hp_r2_v1':raise ValueError('HP controller required')
        if full_key in ('train.lsce_arm','train.lsce_stage'):
            if v_ not in (('h','l1','l2','l3') if full_key.endswith('arm') else ('trial','formal')):
                raise ValueError(full_key)
            b[k]=v_
            continue
        if full_key in ('train.p0_arm','train.p0_stage'):
            from utils.semantic_controls import P0_ARMS
            if v_ not in (P0_ARMS if full_key.endswith('arm') else ('formal','trial','replay')):
                raise ValueError(full_key)
            b[k]=v_
            continue
        if full_key == 'train.a0_grid_group':
            from utils.semantic_controls import A0_GRID_GROUPS
            if not isinstance(v_, str) or v_ not in A0_GRID_GROUPS:
                raise ValueError('train.a0_grid_group must be a quoted two-character group')
            b[k] = v_
            continue
        # a must specify keys that are in b
        if k not in b:
            raise KeyError('Non-existent config key: {}'.format(full_key))

        v = copy.deepcopy(v_)
        v = _decode_cfg_value(v)
        v = _check_and_coerce_cfg_value_type(v, b[k], k, full_key)

        # Recursively merge dicts
        if isinstance(v, AttrDict):
            try:
                stack_push = [k] if stack is None else stack + [k]
                _merge_a_into_b(v, b[k], stack=stack_push)
            except BaseException:
                raise
        else:
            b[k] = v


def _decode_cfg_value(v):
    """Decodes a raw config value (e.g., from a yaml config files or command
    line argument) into a Python object.
    """
    # Configs parsed from raw yaml will contain dictionary keys that need to be
    # converted to AttrDict objects
    if isinstance(v, dict):
        return AttrDict(v)
    # All remaining processing is only applied to strings
    if not isinstance(v, str):
        return v
    # Try to interpret `v` as a:
    #   string, number, tuple, list, dict, boolean, or None
    try:
        v = literal_eval(v)
    # The following two excepts allow v to pass through when it represents a
    # string.
    #
    # Longer explanation:
    # The type of v is always a string (before calling literal_eval), but
    # sometimes it *represents* a string and other times a data structure, like
    # a list. In the case that v represents a string, what we got back from the
    # yaml parser is 'foo' *without quotes* (so, not '"foo"'). literal_eval is
    # ok with '"foo"', but will raise a ValueError if given 'foo'. In other
    # cases, like paths (v = 'foo/bar' and not v = '"foo/bar"'), literal_eval
    # will raise a SyntaxError.
    except ValueError:
        pass
    except SyntaxError:
        pass
    return v


def _check_and_coerce_cfg_value_type(value_a, value_b, key, full_key):
    """Checks that `value_a`, which is intended to replace `value_b` is of the
    right type. The type is correct if it matches exactly or is one of a few
    cases in which the type can be easily coerced.
    """
    # The types must match (with some exceptions)
    type_b = type(value_b)
    type_a = type(value_a)
    if type_a is type_b:
        return value_a
    if value_b is None:
        return value_a

    # Numeric CLI overrides often come from shell variables.  Treat int/float
    # pairs as compatible, especially for YAML values written as 0 but later
    # overridden by fractional loss weights such as 0.003.
    numeric_a = isinstance(value_a, (int, float)) and not isinstance(value_a, bool)
    numeric_b = isinstance(value_b, (int, float)) and not isinstance(value_b, bool)
    if numeric_a and numeric_b:
        if isinstance(value_b, float):
            return float(value_a)
        if isinstance(value_a, float):
            if value_a.is_integer():
                return int(value_a)
            if value_b == 0:
                return value_a
        return value_a

    # Exceptions: numpy arrays, strings, tuple<->list
    if isinstance(value_b, np.ndarray):
        value_a = np.array(value_a, dtype=value_b.dtype)
    elif isinstance(value_b, str):
        value_a = str(value_a)
    elif isinstance(value_a, tuple) and isinstance(value_b, list):
        value_a = list(value_a)
    elif isinstance(value_a, list) and isinstance(value_b, tuple):
        value_a = tuple(value_a)
    else:
        raise ValueError(
            'Type mismatch ({} vs. {}) with values ({} vs. {}) for config '
            'key: {}'.format(type_b, type_a, value_b, value_a, full_key)
        )
    return value_a
