"""Validation for the resolved CARD experiment configuration."""

from __future__ import annotations

import math


SEMANTIC_INPUT_MODES = {
    'none', 'aux', 'early_fusion', 'cross_attention', 'hard_gate', 'weak_coupled',
}
SEMANTIC_FUSION_NORM_MODES = {'legacy_post_norm', 'context_pre_norm'}
SEMANTIC_FUSION_GLOBAL_TOKEN_MODES = {'all_mean', 'changed_mean'}


def _finite_number(value, path, *, minimum=None, maximum=None):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError('%s must be numeric, got %r.' % (path, value))
    if not math.isfinite(numeric):
        raise ValueError('%s must be finite, got %r.' % (path, value))
    if minimum is not None and numeric < minimum:
        raise ValueError('%s must be >= %s, got %s.' % (path, minimum, numeric))
    if maximum is not None and numeric > maximum:
        raise ValueError('%s must be <= %s, got %s.' % (path, maximum, numeric))
    return numeric


def validate_resolved_config(cfg, *, phase='train'):
    """Fail early with clear messages while preserving all legacy defaults."""
    if not str(getattr(cfg, 'exp_name', '') or '').strip():
        raise ValueError('exp_name must be a non-empty string.')
    if not str(getattr(cfg.data, 'dataset', '') or '').strip():
        raise ValueError('data.dataset must be a non-empty string.')
    semantic_mode = str(getattr(cfg.model, 'semantic_input_mode', 'none')).lower()
    if semantic_mode not in SEMANTIC_INPUT_MODES:
        raise ValueError(
            'model.semantic_input_mode=%r is invalid; expected one of %s.'
            % (semantic_mode, sorted(SEMANTIC_INPUT_MODES))
        )
    if semantic_mode in ('early_fusion', 'cross_attention', 'hard_gate'):
        if int(getattr(cfg.data, 'num_semantic_classes', 0) or 0) <= 0:
            raise ValueError(
                'data.num_semantic_classes must be positive for semantic input mode %r.'
                % semantic_mode
            )
    if bool(getattr(cfg.data, 'semantic_diff_only', False)) and not str(
        getattr(cfg.data, 'semantic_diff_root', '') or ''
    ).strip():
        raise ValueError('data.semantic_diff_root is required when semantic_diff_only=True.')
    unknown_class = int(getattr(cfg.data, 'semantic_unknown_change_class', 0))
    semantic_classes = int(getattr(cfg.data, 'num_semantic_classes', 0) or 0)
    if bool(getattr(cfg.data, 'semantic_diff_binary', False)) and not (
        0 <= unknown_class < semantic_classes
    ):
        raise ValueError(
            'data.semantic_unknown_change_class must be in [0, num_semantic_classes) '
            'for binary semantic difference maps.'
        )
    _finite_number(
        getattr(cfg.model, 'semantic_fusion_gamma_init', 0.1),
        'model.semantic_fusion_gamma_init',
    )
    fixed_value = _finite_number(getattr(cfg.model, 'semantic_fusion_fixed_gate_value', 1.0),
                                 'model.semantic_fusion_fixed_gate_value', minimum=0.0, maximum=1.0)
    fixed_gate = bool(getattr(cfg.model, 'semantic_fusion_fixed_nonempty_gate', False))
    if fixed_value != 1.0 and not fixed_gate:
        raise ValueError('A constant gate value requires fixed_nonempty_gate.')
    if fixed_gate and not (getattr(cfg.model, 'semantic_fusion_reliability_gate', False)
                           and getattr(cfg.model, 'semantic_fusion_gate_whole_adapter', False)):
        raise ValueError('Fixed gate requires the whole adapter reliability gate.')
    if getattr(cfg.model, 'semantic_fusion_dense_local_access', False) and not getattr(
            cfg.model, 'semantic_fusion_sparse_change_tokens', False):
        raise ValueError('Dense local access requires the RSACA token path.')
    from utils.lsce_protocol import validate as validate_lsce
    if getattr(cfg.train,'protocol_id','')=='a0_lsce_hp_r2_v1':
        from utils.hp_protocol import validate
        validate(cfg,phase)
    else:
        validate_lsce(cfg,phase)
    from utils.semantic_controls import A0_GRID_GROUPS, A0_GRID_PROTOCOL, EXPLORATORY_NORM_PROTOCOL, FOLLOWUP_PROTOCOL
    from utils.semantic_controls import P0_PROTOCOL,P0_ARMS
    group = getattr(cfg.train, 'a0_grid_group', None)
    if getattr(cfg.train,'protocol_id','')==P0_PROTOCOL:
        if (getattr(cfg.train,'p0_arm',None) not in P0_ARMS or group is not None
                or getattr(cfg.train,'p0_stage',None) not in ('formal','trial','replay')
                or cfg.data.dataset not in ('second_cc','levir_mci')
                or not cfg.data.use_semantic_maps or not cfg.model.semantic_fusion_dense_local_access
                or cfg.data.semantic_diff_confidence_root or cfg.data.semantic_diff_binary
                or cfg.data.semantic_diff_only != (cfg.data.dataset=='levir_mci')
                or cfg.train.semantic_detach_ratio!=0.5 or cfg.train.init_checkpoint
                or (phase=='test' and cfg.train.p0_stage!='formal')):
            raise ValueError('P0 configuration mismatch')
    elif hasattr(cfg.train,'p0_arm') or hasattr(cfg.train,'p0_stage'):
        raise ValueError('P0 protocol required')
    if getattr(cfg.train, 'protocol_id', '') == A0_GRID_PROTOCOL:
        if (group not in A0_GRID_GROUPS or cfg.data.dataset not in ('second_cc', 'levir_mci')
                or not cfg.data.use_semantic_maps or not cfg.model.semantic_fusion_dense_local_access
                or cfg.data.semantic_diff_confidence_root or cfg.data.semantic_diff_binary
                or cfg.data.semantic_diff_only != (cfg.data.dataset == 'levir_mci')
                or cfg.train.semantic_detach_ratio != 0.5):
            raise ValueError('Invalid A0 grid experiment configuration')
    elif group is not None:
        raise ValueError('A0 grid group requires the dedicated protocol')
    if phase == 'test' and getattr(cfg.train, 'protocol_id', '') in (
        FOLLOWUP_PROTOCOL, EXPLORATORY_NORM_PROTOCOL,
    ):
        raise ValueError('Development protocol is validation-only; formal test is prohibited.')
    _finite_number(
        getattr(cfg.model, 'semantic_fusion_gamma_max', 0.0),
        'model.semantic_fusion_gamma_max',
        minimum=0.0,
    )
    fusion_norm_mode = str(
        getattr(cfg.model, 'semantic_fusion_norm_mode', 'legacy_post_norm')
    ).lower()
    if fusion_norm_mode not in SEMANTIC_FUSION_NORM_MODES:
        raise ValueError(
            'model.semantic_fusion_norm_mode=%r is invalid; expected one of %s.'
            % (fusion_norm_mode, sorted(SEMANTIC_FUSION_NORM_MODES))
        )
    global_token_mode = str(
        getattr(cfg.model, 'semantic_fusion_global_token_mode', 'all_mean')
    ).lower()
    if global_token_mode not in SEMANTIC_FUSION_GLOBAL_TOKEN_MODES:
        raise ValueError(
            'model.semantic_fusion_global_token_mode=%r is invalid; expected one of %s.'
            % (global_token_mode, sorted(SEMANTIC_FUSION_GLOBAL_TOKEN_MODES))
        )
    _finite_number(
        getattr(cfg.model, 'semantic_fusion_reliability_gate_bias', -1.5),
        'model.semantic_fusion_reliability_gate_bias',
    )
    _finite_number(
        getattr(cfg.train, 'semantic_detach_ratio', 0.0),
        'train.semantic_detach_ratio',
        minimum=0.0,
        maximum=1.0,
    )
    for name in ('lambda_mask', 'lambda_semantic'):
        _finite_number(getattr(cfg.train, name, 0.0), 'train.%s' % name, minimum=0.0)
    for name in ('aux_warmup_start_ratio', 'aux_warmup_end_ratio'):
        _finite_number(getattr(cfg.train, name, 0.0), 'train.%s' % name, minimum=0.0, maximum=1.0)
    start = float(getattr(cfg.train, 'aux_warmup_start_ratio', 0.0))
    end = float(getattr(cfg.train, 'aux_warmup_end_ratio', 0.0))
    if start > end:
        raise ValueError('train.aux_warmup_start_ratio may not exceed aux_warmup_end_ratio.')
    if phase == 'train':
        if int(getattr(cfg.train, 'max_iter', 0)) <= 0:
            raise ValueError('train.max_iter must be positive.')
        if int(getattr(cfg.train, 'snapshot_interval', 0)) <= 0:
            raise ValueError('train.snapshot_interval must be positive.')
    if bool(getattr(cfg.train, 'use_semantic_detach', False)) and bool(
        getattr(cfg.train, 'use_semantic_partial_detach', False)
    ):
        raise ValueError('Full semantic detach and partial detach cannot both be enabled.')
    return cfg
