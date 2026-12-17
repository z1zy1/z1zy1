import os
import sys
import errno
import json
import argparse
import time
import shutil
from pathlib import Path
import numpy as np
import torch
torch.backends.cudnn.enabled = False
import torch.nn as nn
import torch.nn.functional as F

from configs.config_transformer import cfg, merge_cfg_from_file
from configs.config_transformer import merge_cfg_from_list
from datasets.datasets import create_dataset
from models.CARD import CARD
from models.transformer_decoder import DynamicSpeaker
from utils.dataset_config import apply_dataset_cli_overrides
from utils.config_validation import validate_resolved_config
from utils.checkpointing import filter_compatible_state_dict, split_model_states
from utils.experiment_tracking import (
    append_jsonl,
    save_resolved_config,
    sync_wcsg_config_aliases,
    write_single_row_csv,
)
from utils.experiment_runtime import RunStateManager, StructuredMetricLogger
from utils.logger import Logger
from utils.seed import capture_rng_state, restore_rng_state, seeded_initialization, seed_everything
from utils.semantic_label import build_content_word_token_ids
from utils.semantic_warmup import get_effective_lambda_semantic
from utils.utils import AverageMeter, accuracy, set_mode, save_checkpoint, load_checkpoint, \
                        LanguageModelCriterion, decode_sequence, decode_sequence_transformer, decode_beams, \
                        build_optimizer, build_lr_scheduler, build_transfer_parameter_groups, coco_gen_format_save, one_hot_encode, \
                        EntropyLoss, LabelSmoothingLoss




BASELINE_EVAL = {
    "Bleu_4": 0.4375,
    "METEOR": 0.3377,
    "ROUGE_L": 0.6942,
    "CIDEr": 1.2299,
    "SPICE": 0.2607,
}


def parameter_summary(module):
    """Return stable parameter names, shapes, and hashes for run provenance."""
    import hashlib
    summary = {}
    for name, parameter in module.named_parameters():
        tensor = parameter.detach().cpu().contiguous().numpy().tobytes()
        summary[name] = {
            'shape': list(parameter.shape),
            'dtype': str(parameter.dtype),
            'sha256': hashlib.sha256(tensor).hexdigest(),
        }
    return summary


def align_mask_tensor(tensor, spatial_size, mode):
    if tensor is None:
        return None
    tensor = tensor.float()
    if tensor.shape[-2:] != spatial_size:
        if mode == 'nearest':
            tensor = F.interpolate(tensor, size=spatial_size, mode=mode)
        else:
            tensor = F.interpolate(tensor, size=spatial_size, mode=mode, align_corners=False)
    return tensor


def align_class_tensor(tensor, spatial_size):
    if tensor is None:
        return None
    if tensor.dim() == 4 and tensor.size(1) == 1:
        tensor = tensor[:, 0]
    if tensor.dim() != 3:
        raise ValueError('Expected class target [B,H,W], got %s' % (tuple(tensor.shape),))
    if tensor.shape[-2:] != spatial_size:
        tensor = F.interpolate(tensor.unsqueeze(1).float(), size=spatial_size, mode='nearest').squeeze(1)
    return tensor.long()


def compute_dice_loss(pred, target, valid_mask=None, eps=1e-6):
    if valid_mask is None:
        valid_mask = torch.ones_like(pred)
    pred = pred * valid_mask
    target = target * valid_mask
    intersection = (pred * target).sum(dim=(1, 2, 3))
    denominator = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice_score = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice_score.mean()


def compute_multiclass_dice_loss(logits, target, ignore_index=-1, include_background=False, eps=1e-6):
    target = align_class_tensor(target, logits.shape[-2:])
    num_classes = logits.size(1)
    valid = target != int(ignore_index)
    if valid.sum().item() == 0:
        return logits.sum() * 0.0
    safe_target = torch.where(valid, target.clamp(0, num_classes - 1), torch.zeros_like(target))
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(safe_target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    valid = valid.unsqueeze(1).float()
    probs = probs * valid
    one_hot = one_hot * valid
    start_class = 0 if include_background else 1
    if start_class >= num_classes:
        start_class = 0
    probs = probs[:, start_class:]
    one_hot = one_hot[:, start_class:]
    intersection = (probs * one_hot).sum(dim=(0, 2, 3))
    denominator = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def compute_mask_loss(pred, target, ignore_mask=None, loss_type='bce', bce_dice_alpha=0.5,
                      ignore_index=None, include_background=False):
    if pred is None or target is None:
        raise ValueError('compute_mask_loss requires prediction and target tensors.')
    if pred.size(1) > 1:
        target = align_class_tensor(target, pred.shape[-2:])
        ce = F.cross_entropy(pred, target, ignore_index=int(ignore_index), reduction='mean')
        if loss_type in ('ce', 'cross_entropy', 'multiclass_ce'):
            return ce
        if loss_type in ('ce_dice', 'bce_dice'):
            dice = compute_multiclass_dice_loss(
                pred, target, ignore_index=ignore_index, include_background=include_background
            )
            return bce_dice_alpha * ce + (1.0 - bce_dice_alpha) * dice
        raise ValueError('Unknown multiclass mask_loss_type: %s' % loss_type)

    target = align_mask_tensor(target, pred.shape[-2:], mode='nearest')
    valid_mask = torch.ones_like(target)
    if ignore_index is not None:
        valid_mask = valid_mask * (target != float(ignore_index)).float()
        target = torch.where(valid_mask > 0, target, torch.zeros_like(target))
    if ignore_mask is not None:
        ignore_mask = align_mask_tensor(ignore_mask, pred.shape[-2:], mode='nearest')
        valid_mask = valid_mask * (~ignore_mask.bool()).float()

    target = target.clamp(0.0, 1.0)
    pred_prob = torch.sigmoid(pred)
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    bce = bce * valid_mask
    valid_count = valid_mask.sum()
    if valid_count.item() == 0:
        bce_loss = pred.sum() * 0.0
    else:
        bce_loss = bce.sum() / valid_count

    if loss_type == 'bce':
        return bce_loss
    if loss_type == 'bce_dice':
        dice_loss = compute_dice_loss(pred_prob, target, valid_mask=valid_mask)
        return bce_dice_alpha * bce_loss + (1.0 - bce_dice_alpha) * dice_loss
    raise ValueError('Unknown mask_loss_type: %s' % loss_type)


def compute_dense_semantic_loss(logits, target, loss_type='ce', ignore_index=-1, include_background=False):
    if logits is None or target is None:
        raise ValueError('compute_dense_semantic_loss requires logits and target.')
    target = align_class_tensor(target, logits.shape[-2:])
    ce = F.cross_entropy(logits, target, ignore_index=int(ignore_index), reduction='mean')
    if loss_type in ('ce', 'cross_entropy', 'multiclass_ce', 'dense_ce'):
        return ce
    if loss_type in ('ce_dice', 'bce_dice'):
        dice = compute_multiclass_dice_loss(
            logits, target, ignore_index=ignore_index, include_background=include_background
        )
        return 0.5 * ce + 0.5 * dice
    raise ValueError('Unknown semantic_loss_type for dense target: %s' % loss_type)


def segmentation_metrics(logits, target, ignore_index=-1, positive_classes=None):
    if logits is None or target is None:
        return {}
    if logits.size(1) == 1:
        pred = (torch.sigmoid(logits) >= 0.5).long()[:, 0]
        target = align_mask_tensor(target, logits.shape[-2:], mode='nearest')[:, 0]
        valid = target != float(ignore_index)
        gold = (target > 0.5).long()
        classes = [1]
    else:
        pred = torch.argmax(logits, dim=1)
        target = align_class_tensor(target, logits.shape[-2:])
        valid = target != int(ignore_index)
        gold = target.long()
        if positive_classes is None:
            classes = list(range(1, logits.size(1))) or [0]
        else:
            classes = list(positive_classes)
    if valid.sum().item() == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'iou': 0.0, 'miou': 0.0}
    pred_pos = torch.zeros_like(pred, dtype=torch.bool)
    gold_pos = torch.zeros_like(gold, dtype=torch.bool)
    for cls_id in classes:
        pred_pos |= pred == int(cls_id)
        gold_pos |= gold == int(cls_id)
    pred_pos &= valid
    gold_pos &= valid
    tp = (pred_pos & gold_pos).sum().item()
    fp = (pred_pos & (~gold_pos) & valid).sum().item()
    fn = ((~pred_pos) & gold_pos & valid).sum().item()
    precision = tp / float(tp + fp) if (tp + fp) else 0.0
    recall = tp / float(tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / float(precision + recall) if (precision + recall) else 0.0
    iou = tp / float(tp + fp + fn) if (tp + fp + fn) else 0.0
    ious = []
    for cls_id in classes:
        cls_pred = (pred == int(cls_id)) & valid
        cls_gold = (gold == int(cls_id)) & valid
        union = (cls_pred | cls_gold).sum().item()
        if union:
            ious.append(((cls_pred & cls_gold).sum().item()) / float(union))
    miou = float(np.mean(ious)) if ious else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1, 'iou': iou, 'miou': miou}

def get_effective_lambda_mask(cfg, global_step):
    if not cfg.model.enable_aux_mask:
        return 0.0
    if cfg.train.lambda_mask <= 0:
        return 0.0
    if not cfg.train.use_mask_warmup:
        return cfg.train.lambda_mask
    if cfg.train.mask_warmup_steps <= 0:
        return cfg.train.lambda_mask
    return cfg.train.lambda_mask * min(1.0, float(global_step) / float(cfg.train.mask_warmup_steps))


def get_aux_weights(progress, lmask, lsem, warmup_start=0.3, warmup_end=0.7,
                    sem_decay_start=0.7, sem_decay_final_ratio=0.5):
    progress = max(0.0, min(1.0, float(progress)))
    if progress < warmup_start:
        return 0.0, 0.0

    if progress < warmup_end:
        denom = max(1e-8, warmup_end - warmup_start)
        ratio = (progress - warmup_start) / denom
        return lmask * ratio, lsem * ratio

    lambda_mask = lmask
    if progress >= sem_decay_start:
        decay_ratio = (progress - sem_decay_start) / max(1e-8, 1.0 - sem_decay_start)
        final_lsem = lsem * sem_decay_final_ratio
        lambda_sem = lsem * (1.0 - decay_ratio) + final_lsem * decay_ratio
    else:
        lambda_sem = lsem
    return lambda_mask, lambda_sem


def compute_balanced_score(metrics, baseline=BASELINE_EVAL):
    return (
        0.25 * (float(metrics.get('CIDEr', 0.0)) / baseline['CIDEr'])
        + 0.25 * (float(metrics.get('SPICE', 0.0)) / baseline['SPICE'])
        + 0.20 * (float(metrics.get('Bleu_4', 0.0)) / baseline['Bleu_4'])
        + 0.15 * (float(metrics.get('METEOR', 0.0)) / baseline['METEOR'])
        + 0.15 * (float(metrics.get('ROUGE_L', 0.0)) / baseline['ROUGE_L'])
    )


def metrics_all_above_baseline(metrics, baseline=BASELINE_EVAL):
    return all(float(metrics.get(metric, -float('inf'))) > value for metric, value in baseline.items())


def evaluate_caption_metrics_if_available(cfg, result_json_path):
    anno_path = getattr(cfg.data, 'eval_anno_path', '')
    if not anno_path:
        return None
    if not os.path.exists(anno_path):
        print('Warning: data.eval_anno_path does not exist, skipping training-time metrics: %s' % anno_path)
        return None
    try:
        from utils.eval_utils_spot import score_generation
    except Exception as exc:
        print('Warning: could not import COCO evaluation tools, skipping training-time metrics: %s' % exc)
        return None
    try:
        metrics = score_generation(anno_path, result_json_path)
    except Exception as exc:
        print('Warning: training-time caption evaluation failed: %s' % exc)
        return None
    metrics = dict(metrics)
    metrics['balanced_score'] = compute_balanced_score(metrics)
    metrics['all_above_baseline'] = metrics_all_above_baseline(metrics)
    return metrics


def _safe_update_best_checkpoint_alias(output_dir, snapshot_path, alias_name):
    output_dir = os.path.abspath(output_dir)
    snapshot_path = os.path.abspath(snapshot_path)
    alias_path = os.path.join(output_dir, alias_name)
    pointer_path = alias_path + '.txt'
    os.makedirs(output_dir, exist_ok=True)
    with open(pointer_path, 'w', encoding='utf-8') as f:
        f.write(os.path.normpath(snapshot_path) + '\n')

    if os.path.lexists(alias_path):
        try:
            if os.path.samefile(alias_path, snapshot_path):
                return
        except OSError:
            pass
        try:
            os.unlink(alias_path)
        except OSError as exc:
            print('Warning: could not remove old checkpoint alias %s: %s' % (alias_path, exc))
            return

    try:
        os.link(snapshot_path, alias_path)
        return
    except OSError as link_exc:
        try:
            rel_snapshot = os.path.relpath(snapshot_path, os.path.dirname(alias_path))
            os.symlink(rel_snapshot, alias_path)
            return
        except OSError as symlink_exc:
            try:
                shutil.copy2(snapshot_path, alias_path)
            except OSError as copy_exc:
                if getattr(copy_exc, 'errno', None) == errno.ENOSPC:
                    print(
                        'Warning: no space left to copy %s; kept pointer file %s instead.'
                        % (alias_name, pointer_path)
                    )
                else:
                    print(
                        'Warning: could not create checkpoint alias %s via hardlink (%s), symlink (%s), or copy (%s). '
                        'Kept pointer file %s.'
                        % (alias_name, link_exc, symlink_exc, copy_exc, pointer_path)
                    )
                try:
                    if os.path.lexists(alias_path):
                        os.unlink(alias_path)
                except OSError:
                    pass


def update_best_training_checkpoints(output_dir, snapshot_path, metrics, best_records, create_aliases=True):
    if metrics is None:
        return

    cider = float(metrics.get('CIDEr', -float('inf')))
    if cider > best_records['cider']['score']:
        best_records['cider'] = {'score': cider, 'snapshot': snapshot_path}
        if create_aliases:
            _safe_update_best_checkpoint_alias(output_dir, snapshot_path, 'best_cider.pth')

    spice = float(metrics.get('SPICE', -float('inf')))
    if spice > best_records['spice']['score']:
        best_records['spice'] = {'score': spice, 'snapshot': snapshot_path}
        if create_aliases:
            _safe_update_best_checkpoint_alias(output_dir, snapshot_path, 'best_spice.pth')

    balanced_score = float(metrics.get('balanced_score', -float('inf')))
    all_above = bool(metrics.get('all_above_baseline', False))
    best_balanced = best_records['balanced']
    should_update_balanced = (
        (all_above and not best_balanced['all_above_baseline'])
        or (all_above == best_balanced['all_above_baseline'] and balanced_score > best_balanced['score'])
    )
    if should_update_balanced:
        best_records['balanced'] = {
            'score': balanced_score,
            'snapshot': snapshot_path,
            'all_above_baseline': all_above,
        }
        if create_aliases:
            _safe_update_best_checkpoint_alias(output_dir, snapshot_path, 'best_balanced.pth')

    record_path = os.path.join(output_dir, 'best_training_checkpoints.json')
    with open(record_path, 'w', encoding='utf-8') as f:
        json.dump(best_records, f, indent=2)

def get_warmup_lambda(target_lambda, global_step, warmup_steps):
    if target_lambda <= 0:
        return 0.0
    if warmup_steps <= 0:
        return target_lambda
    return target_lambda * min(1.0, float(global_step) / float(warmup_steps))


def grad_norm(parameters):
    total_sq = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        param_norm = p.grad.detach().float().norm(2).item()
        total_sq += param_norm * param_norm
    return total_sq ** 0.5


def set_requires_grad(parameters, requires_grad):
    previous = []
    for p in parameters:
        previous.append(p.requires_grad)
        p.requires_grad_(requires_grad)
    return previous


def restore_requires_grad(parameters, previous):
    for p, requires_grad in zip(parameters, previous):
        p.requires_grad_(requires_grad)


def move_semantic_targets_to_device(semantic_targets, device):
    if semantic_targets is None:
        return None
    return {
        key: value.to(device).float()
        for key, value in semantic_targets.items()
    }


def update_micro_f1_counts(counts, logits, targets, threshold):
    preds = torch.sigmoid(logits) >= threshold
    gold = targets >= 0.5
    counts['tp'] += (preds & gold).sum().item()
    counts['fp'] += (preds & (~gold)).sum().item()
    counts['fn'] += ((~preds) & gold).sum().item()


def micro_f1_from_counts(counts):
    denom = 2 * counts['tp'] + counts['fp'] + counts['fn']
    if denom == 0:
        return 0.0
    return 2.0 * counts['tp'] / float(denom)


def is_content_word_weighted_ce_enabled(cfg):
    return bool(
        getattr(cfg.train, 'use_content_word_weight', False)
        or getattr(cfg.train, 'use_content_word_weighted_ce', False)
    )


def load_pretrained_checkpoint_compat(change_detector, speaker, checkpoint_path):
    if not checkpoint_path:
        return None, None
    checkpoint = load_checkpoint(checkpoint_path)
    change_state, speaker_state = split_model_states(checkpoint)

    def load_matching(module, source_state, label):
        compatible, skipped_unknown, skipped_shape = filter_compatible_state_dict(
            source_state, module.state_dict()
        )
        result = module.load_state_dict(compatible, strict=False)
        print(
            'Init checkpoint %s: loaded=%d skipped_unknown=%d skipped_shape=%d'
            % (label, len(compatible), len(skipped_unknown), len(skipped_shape))
        )
        if skipped_unknown:
            print('Init checkpoint %s unknown keys: %s' % (label, skipped_unknown))
        if skipped_shape:
            print('Init checkpoint %s shape mismatches: %s' % (label, skipped_shape))
        return result

    change_result = load_matching(change_detector, change_state, 'CARD')
    speaker_result = load_matching(speaker, speaker_state, 'speaker')
    print('Loaded init_checkpoint: %s' % checkpoint_path)
    if change_result.missing_keys or change_result.unexpected_keys:
        print('Init checkpoint CARD compatibility: missing=%s unexpected=%s' % (change_result.missing_keys, change_result.unexpected_keys))
    if speaker_result.missing_keys or speaker_result.unexpected_keys:
        print('Init checkpoint speaker compatibility: missing=%s unexpected=%s' % (speaker_result.missing_keys, speaker_result.unexpected_keys))
    return change_result, speaker_result

def apply_cli_overrides(args, cfg):
    apply_dataset_cli_overrides(args, cfg)
    if args.model is not None:
        cfg.model.type = args.model
        if args.model == 'card':
            cfg.model.enable_aux_mask = False
            cfg.model.use_aux_mask = False
            cfg.train.use_aux_mask = False
            cfg.train.use_semantic_aux = False
            cfg.train.use_aux_semantic = False
            cfg.train.use_semantic_cross_attention = False
            cfg.train.use_semantic_hard_gate = False
            cfg.train.use_feature_reweight = False
            cfg.model.semantic_input_mode = 'none'
    if args.paper_selection_mode:
        cfg.train.paper_selection_mode = True
    if args.output_dir is not None:
        output_dir = os.path.normpath(args.output_dir)
        exp_dir, exp_name = os.path.split(output_dir)
        if not exp_name:
            raise ValueError('--output_dir must point to an experiment directory, not a root directory.')
        if args.exp_name is not None and args.exp_name != exp_name:
            raise ValueError(
                '--exp_name (%s) must match the basename of --output_dir (%s).'
                % (args.exp_name, exp_name)
            )
        cfg.exp_dir = exp_dir or '.'
        cfg.exp_name = exp_name
    elif args.exp_name is not None:
        cfg.exp_name = args.exp_name
    if args.use_mask_aux or args.use_aux_mask:
        cfg.model.enable_aux_mask = True
    if args.use_relation_aux:
        cfg.train.use_relation_aux = True
    if args.use_semantic_aux or args.use_aux_semantic:
        cfg.train.use_semantic_aux = True
    if args.use_semantic_detach:
        cfg.train.use_semantic_detach = True
    if args.use_semantic_partial_detach:
        cfg.train.use_semantic_partial_detach = True
    if args.semantic_update_visual:
        cfg.train.semantic_update_visual = True
    if args.no_semantic_update_visual:
        cfg.train.semantic_update_visual = False
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.finetune_decoder_only:
        cfg.train.finetune_decoder_only = True
    if args.debug_semantic_detach:
        cfg.train.use_semantic_aux = True
        cfg.train.use_semantic_detach = True
        cfg.train.log_interval = 1
        cfg.train.max_iter = min(cfg.train.max_iter, 2)
        cfg.train.snapshot_interval = max(cfg.train.snapshot_interval, cfg.train.max_iter + 1)
    if cfg.train.use_semantic_detach and cfg.train.use_semantic_partial_detach:
        raise ValueError('use_semantic_detach and use_semantic_partial_detach cannot both be True')
    if args.lambda_obj is not None:
        cfg.train.lambda_obj = args.lambda_obj
    if args.lambda_act is not None:
        cfg.train.lambda_act = args.lambda_act
    if args.lambda_rel is not None:
        cfg.train.lambda_rel = args.lambda_rel
    if args.relation_aux_dropout is not None:
        cfg.train.relation_aux_dropout = args.relation_aux_dropout
    if args.semantic_warmup_steps is not None:
        cfg.train.semantic_warmup_steps = args.semantic_warmup_steps
    if args.lambda_semantic is not None:
        cfg.train.lambda_semantic = args.lambda_semantic
    if args.use_semantic_warmup:
        cfg.train.use_semantic_warmup = True
    if args.semantic_warmup_start is not None:
        cfg.train.semantic_warmup_start = args.semantic_warmup_start
    if args.semantic_warmup_end is not None:
        cfg.train.semantic_warmup_end = args.semantic_warmup_end
    if args.semantic_warmup_type is not None:
        cfg.train.semantic_warmup_type = args.semantic_warmup_type
    if args.use_aux_warmup:
        cfg.train.use_aux_warmup = True
    if args.aux_warmup_start_ratio is not None:
        cfg.train.aux_warmup_start_ratio = args.aux_warmup_start_ratio
    if args.aux_warmup_end_ratio is not None:
        cfg.train.aux_warmup_end_ratio = args.aux_warmup_end_ratio
    if args.semantic_decay_start_ratio is not None:
        cfg.train.semantic_decay_start_ratio = args.semantic_decay_start_ratio
    if args.semantic_decay_final_ratio is not None:
        cfg.train.semantic_decay_final_ratio = args.semantic_decay_final_ratio
    if args.semantic_detach_ratio is not None:
        cfg.train.semantic_detach_ratio = args.semantic_detach_ratio
    if args.semantic_late_start:
        cfg.train.semantic_late_start = True
    if args.semantic_start_iter is not None:
        cfg.train.semantic_start_iter = args.semantic_start_iter
    if args.semantic_threshold is not None:
        cfg.train.semantic_threshold = args.semantic_threshold
    if args.use_content_word_weight:
        cfg.train.use_content_word_weight = True
        if hasattr(cfg.train, 'use_content_word_weighted_ce'):
            cfg.train.use_content_word_weighted_ce = True
    if args.content_word_weight is not None:
        cfg.train.content_word_weight = args.content_word_weight
    if args.max_content_word_weight is not None:
        cfg.train.max_content_word_weight = args.max_content_word_weight
    if args.normalize_content_word_weights:
        cfg.train.normalize_content_word_weights = True
    if args.use_weak_mask_prior:
        cfg.train.use_weak_mask_prior = True
    if args.mask_alpha is not None:
        cfg.train.mask_alpha = args.mask_alpha
    if args.lambda_mask is not None:
        cfg.train.lambda_mask = args.lambda_mask
    if args.lmask is not None:
        cfg.train.lambda_mask = args.lmask
    if args.lsem is not None:
        cfg.train.lambda_semantic = args.lsem
    if args.use_feature_reweight:
        cfg.train.use_feature_reweight = True
    if getattr(args, 'no_feature_reweight', False):
        cfg.train.use_feature_reweight = False
    if getattr(args, 'no_semantic_hard_gate', False):
        cfg.train.use_semantic_hard_gate = False
        if str(getattr(cfg.model, 'semantic_input_mode', 'none')).lower() == 'hard_gate':
            cfg.model.semantic_input_mode = 'none'
    if args.init_checkpoint is not None:
        cfg.train.init_checkpoint = args.init_checkpoint
    if getattr(args, 'use_semantic_cross_attention', False):
        cfg.train.use_semantic_cross_attention = True
        cfg.model.semantic_input_mode = 'cross_attention'
    if getattr(args, 'use_semantic_hard_gate', False):
        cfg.train.use_semantic_hard_gate = True
        cfg.model.semantic_input_mode = 'hard_gate'
    if args.reweight_alpha is not None:
        cfg.train.reweight_alpha = args.reweight_alpha
    if args.detach_reweight_mask:
        cfg.train.detach_reweight_mask = True
    if args.mask_loss_type is not None:
        cfg.train.mask_loss_type = args.mask_loss_type
    if args.semantic_loss_type is not None:
        cfg.train.semantic_loss_type = args.semantic_loss_type
    if args.mask_warmup_steps is not None:
        cfg.train.mask_warmup_steps = args.mask_warmup_steps
        if args.mask_warmup_steps > 0:
            cfg.train.use_mask_warmup = True
    if args.max_iter is not None:
        cfg.train.max_iter = args.max_iter
    if args.snapshot_interval is not None:
        cfg.train.snapshot_interval = args.snapshot_interval
    if args.finetune_steps is not None:
        cfg.train.finetune_steps = args.finetune_steps
    if args.save_interval is not None:
        cfg.train.save_interval = args.save_interval
    if args.eval_interval is not None:
        cfg.train.eval_interval = args.eval_interval
    if getattr(cfg.train, 'use_content_word_weighted_ce', False):
        cfg.train.use_content_word_weight = True


def _positive_int(value, default=0):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def apply_train_step_aliases(cfg):
    """Normalize fine-tune step aliases before tracking and training."""
    finetune_steps = _positive_int(getattr(cfg.train, 'finetune_steps', 0))
    total_steps = _positive_int(getattr(cfg.train, 'total_steps', 0))
    if finetune_steps:
        cfg.train.max_iter = finetune_steps
        cfg.train.total_steps = finetune_steps
    elif total_steps:
        cfg.train.max_iter = total_steps
        cfg.train.total_steps = total_steps
    else:
        cfg.train.total_steps = int(cfg.train.max_iter)

    save_interval = _positive_int(getattr(cfg.train, 'save_interval', 0))
    eval_interval = _positive_int(getattr(cfg.train, 'eval_interval', 0))
    snapshot_interval = _positive_int(getattr(cfg.train, 'snapshot_interval', 0), default=int(cfg.train.max_iter))
    if save_interval and eval_interval and save_interval != eval_interval:
        print(
            'Warning: train.save_interval (%d) and train.eval_interval (%d) differ; '
            'this training loop saves and evaluates the same snapshots, so using the smaller interval.'
            % (save_interval, eval_interval)
        )
        snapshot_interval = min(save_interval, eval_interval)
    elif save_interval:
        snapshot_interval = save_interval
    elif eval_interval:
        snapshot_interval = eval_interval
    cfg.train.snapshot_interval = snapshot_interval
    cfg.train.save_interval = save_interval or snapshot_interval
    cfg.train.eval_interval = eval_interval or snapshot_interval

    if int(cfg.train.max_iter) <= 0:
        raise ValueError('train.max_iter must be positive after applying finetune_steps/total_steps aliases.')
    if int(cfg.train.snapshot_interval) <= 0:
        raise ValueError('train.snapshot_interval must be positive after applying save/eval interval aliases.')


def unpack_batch(batch):
    if isinstance(batch, dict):
        return batch
    if len(batch) < 8:
        raise ValueError('Unexpected batch size: %d' % len(batch))
    data = {
        'feature_before': batch[0],
        'feature_after': batch[1],
        'caption_tokens': batch[2],
        'labels_with_ignore': batch[3],
        'caption_mask': batch[4],
        'image_before': batch[5],
        'image_after': batch[6],
        'mask': batch[7],
        'semantic_labels': batch[8] if len(batch) > 8 else None,
        'semantic_targets': batch[9] if len(batch) > 9 else None,
        'semantic_dense': batch[10] if len(batch) > 10 else None,
        'semantic_before': batch[11] if len(batch) > 11 else None,
        'semantic_after': batch[12] if len(batch) > 12 else None,
        'semantic_diff': batch[13] if len(batch) > 13 else None,
        'changeflag': batch[14] if len(batch) > 14 else None,
        'image_id': batch[15] if len(batch) > 15 else None,
        'semantic_confidence': batch[16] if len(batch) > 16 else None,
        'grid_counts': batch[17] if len(batch) > 17 else None,
    }
    return data


def move_optional_tensor(value, device, dtype=None):
    if value is None:
        return None
    value = value.to(device)
    return value.to(dtype=dtype) if dtype is not None else value

def unpack_change_detector_output(outputs):
    relation_aux_logits = None
    if len(outputs) == 6:
        encoder_output, con_loss, ind_loss, att1, att2, mask_pred = outputs
        semantic_logits = None
    elif len(outputs) == 7:
        encoder_output, con_loss, ind_loss, att1, att2, mask_pred, semantic_logits = outputs
    elif len(outputs) == 8:
        encoder_output, con_loss, ind_loss, att1, att2, mask_pred, semantic_logits, relation_aux_logits = outputs
    else:
        raise ValueError('Unexpected CARD output size: %d' % len(outputs))
    return encoder_output, con_loss, ind_loss, att1, att2, mask_pred, semantic_logits, relation_aux_logits

# Load config
parser = argparse.ArgumentParser()
parser.add_argument('--cfg', required=True)
parser.add_argument('--visualize', action='store_true')
parser.add_argument('--visualize_every', type=int, default=10)
parser.add_argument('--exp_name', type=str, default=None)
parser.add_argument('--output_dir', type=str, default=None)
parser.add_argument('--dataset', type=str, default=None)
parser.add_argument('--model', type=str, default=None, choices=['card', 'sgc_card'])
parser.add_argument('--data_root', type=str, default=None)
parser.add_argument('--levir_mci_root', type=str, default=None)
parser.add_argument('--second_cc_root', type=str, default=None)
parser.add_argument('--feature_root', type=str, default=None)
parser.add_argument('--use_change_mask', action='store_true')
parser.add_argument('--mask_type', type=str, default=None, choices=['binary', 'multiclass'])
parser.add_argument('--num_mask_classes', type=int, default=None)
parser.add_argument('--use_semantic_maps', action='store_true')
parser.add_argument('--semantic_input_mode', type=str, default=None, choices=['none', 'aux', 'early_fusion', 'cross_attention', 'hard_gate', 'weak_coupled'])
parser.add_argument('--num_semantic_classes', type=int, default=None)
parser.add_argument('--semantic_map_root', type=str, default=None)
parser.add_argument('--semantic_before_phase', type=str, default=None)
parser.add_argument('--semantic_after_phase', type=str, default=None)
parser.add_argument('--semantic_diff_root', type=str, default=None)
parser.add_argument('--semantic_diff_phase', type=str, default=None)
parser.add_argument('--semantic_diff_only', action='store_true')
parser.add_argument('--semantic_diff_binary', action='store_true')
parser.add_argument('--eval_change_nochange_split', action='store_true')
parser.add_argument('--paper_selection_mode', action='store_true')
parser.add_argument('--use_aux_mask', action='store_true')
parser.add_argument('--use_aux_semantic', action='store_true')
parser.add_argument('--use_mask_aux', action='store_true')
parser.add_argument('--use_relation_aux', action='store_true')
parser.add_argument('--use_semantic_aux', action='store_true')
parser.add_argument('--use_semantic_detach', action='store_true')
parser.add_argument('--use_semantic_partial_detach', action='store_true')
parser.add_argument('--semantic_detach_ratio', type=float, default=None)
parser.add_argument('--semantic_update_visual', action='store_true')
parser.add_argument('--no_semantic_update_visual', action='store_true')
parser.add_argument('--debug_semantic_detach', action='store_true')
parser.add_argument('--seed', type=int, default=None)
parser.add_argument('--finetune_decoder_only', action='store_true')
parser.add_argument('--lambda_obj', type=float, default=None)
parser.add_argument('--lambda_act', type=float, default=None)
parser.add_argument('--lambda_rel', type=float, default=None)
parser.add_argument('--relation_aux_dropout', type=float, default=None)
parser.add_argument('--semantic_warmup_steps', type=int, default=None)
parser.add_argument('--lambda_semantic', type=float, default=None)
parser.add_argument('--lsem', type=float, default=None)
parser.add_argument('--use_semantic_warmup', action='store_true')
parser.add_argument('--semantic_warmup_start', type=int, default=None)
parser.add_argument('--semantic_warmup_end', type=int, default=None)
parser.add_argument('--semantic_warmup_type', type=str, default=None)
parser.add_argument('--use_aux_warmup', action='store_true')
parser.add_argument('--aux_warmup_start_ratio', type=float, default=None)
parser.add_argument('--aux_warmup_end_ratio', type=float, default=None)
parser.add_argument('--semantic_decay_start_ratio', type=float, default=None)
parser.add_argument('--semantic_decay_final_ratio', type=float, default=None)
parser.add_argument('--semantic_late_start', action='store_true')
parser.add_argument('--semantic_start_iter', type=int, default=None)
parser.add_argument('--semantic_threshold', type=float, default=None)
parser.add_argument('--use_content_word_weight', action='store_true')
parser.add_argument('--content_word_weight', type=float, default=None)
parser.add_argument('--max_content_word_weight', type=float, default=None)
parser.add_argument('--normalize_content_word_weights', action='store_true')
parser.add_argument('--use_weak_mask_prior', action='store_true')
parser.add_argument('--mask_alpha', type=float, default=None)
parser.add_argument('--lambda_mask', type=float, default=None)
parser.add_argument('--lmask', type=float, default=None)
parser.add_argument('--use_feature_reweight', action='store_true')
parser.add_argument('--no_feature_reweight', action='store_true')
parser.add_argument('--use_semantic_cross_attention', action='store_true')
parser.add_argument('--use_semantic_hard_gate', action='store_true')
parser.add_argument('--no_semantic_hard_gate', action='store_true')
parser.add_argument('--init_checkpoint', type=str, default=None)
parser.add_argument('--reweight_alpha', type=float, default=None)
parser.add_argument('--detach_reweight_mask', action='store_true')
parser.add_argument('--mask_loss_type', type=str, default=None)
parser.add_argument('--semantic_loss_type', type=str, default=None)
parser.add_argument('--mask_warmup_steps', type=int, default=None)
parser.add_argument('--max_iter', type=int, default=None)
parser.add_argument('--snapshot_interval', type=int, default=None)
parser.add_argument('--finetune_steps', type=int, default=None)
parser.add_argument('--save_interval', type=int, default=None)
parser.add_argument('--eval_interval', type=int, default=None)
parser.add_argument('opts', nargs=argparse.REMAINDER)
args = parser.parse_args()
merge_cfg_from_file(args.cfg)
from utils.a0_p0_protocol import reject_legacy
import sys
reject_legacy(cfg,*sys.argv[1:])
from utils.vis_utils import visualize_att
if args.opts:
    merge_cfg_from_list(args.opts)
apply_cli_overrides(args, cfg)
sync_wcsg_config_aliases(cfg)
apply_train_step_aliases(cfg)
reject_legacy(cfg,*sys.argv[1:])
validate_resolved_config(cfg, phase='train')
from utils.semantic_controls import A0_GRID_PROTOCOL, A0_GRID_TRIAL, CONTROL_PROTOCOLS, FOLLOWUP_PROTOCOL, SUPPLEMENT_PROTOCOLS
a0_grid = cfg.train.protocol_id == A0_GRID_PROTOCOL
a0_trial = a0_grid and Path(cfg.exp_dir).resolve().parents[1].name == A0_GRID_TRIAL
if str(getattr(cfg.train, 'protocol_id', 'legacy')) == FOLLOWUP_PROTOCOL:
    from utils.semantic_followup import validate_training_registration
    validate_training_registration(cfg)
if cfg.train.protocol_id in SUPPLEMENT_PROTOCOLS:
    from utils.rsaca_supplement import validate_training
    validate_training(Path(__file__).resolve().parent, cfg, args.output_dir)
if str(getattr(cfg.train, 'protocol_id', 'legacy')) in CONTROL_PROTOCOLS:
    if os.path.exists(os.path.join(cfg.exp_dir, '..', 'frozen.json')):
        raise ValueError('Semantic controls are frozen; further training is forbidden')

# Device configuration
use_cuda = torch.cuda.is_available()
gpu_ids = cfg.gpu_id
torch.backends.cudnn.enabled = False
if use_cuda:
    default_gpu_device = gpu_ids[0]
    torch.cuda.set_device(default_gpu_device)
    device = torch.device("cuda", default_gpu_device)
else:
    default_gpu_device = None
    device = torch.device("cpu")

# Experiment configuration
exp_dir = cfg.exp_dir
exp_name = cfg.exp_name
if not os.path.exists(exp_dir):
    os.makedirs(exp_dir)

output_dir = os.path.join(exp_dir, exp_name)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

cfg_file_save = os.path.join(output_dir, 'cfg.json')
json.dump(cfg, open(cfg_file_save, 'w'))

sample_dir = os.path.join(output_dir, 'eval_gen_samples')
if not os.path.exists(sample_dir):
    os.makedirs(sample_dir)
sample_subdir_format = '%s_samples_%d'

sent_dir = os.path.join(output_dir, 'eval_sents')
if not os.path.exists(sent_dir):
    os.makedirs(sent_dir)
sent_subdir_format = '%s_sents_%d'

snapshot_dir = os.path.join(output_dir, 'snapshots')
if not os.path.exists(snapshot_dir):
    os.makedirs(snapshot_dir)
snapshot_file_format = '%s_checkpoint_%d.pt'

train_logger = Logger(cfg, output_dir, is_train=True)
val_logger = Logger(cfg, output_dir, is_train=False)
tracking_info = save_resolved_config(output_dir, cfg, args=args, phase='train', log_path=train_logger.log_name)
structured_metrics = StructuredMetricLogger(output_dir)
run_state = RunStateManager(
    output_dir,
    experiment_name=exp_name,
    dataset=str(cfg.data.dataset),
    seed=int(cfg.train.seed),
)
run_state.install_failure_hooks()
run_state.start()
training_wall_start = time.time()
train_jsonl_path = os.path.join(output_dir, 'train_log.jsonl')
open(train_jsonl_path, 'a', encoding='utf-8').close()
val_metrics_csv_path = os.path.join(output_dir, 'val_metrics.csv')
if not os.path.exists(val_metrics_csv_path):
    write_single_row_csv(
        val_metrics_csv_path,
        {'iter': '', 'snapshot_path': '', 'Bleu_1': '', 'Bleu_2': '', 'Bleu_3': '', 'Bleu_4': '', 'METEOR': '', 'ROUGE_L': '', 'CIDEr': '', 'SPICE': '', 'balanced_score': '', 'ALL_ABOVE_BASELINE': ''},
        fieldnames=['iter', 'snapshot_path', 'Bleu_1', 'Bleu_2', 'Bleu_3', 'Bleu_4', 'METEOR', 'ROUGE_L', 'CIDEr', 'SPICE', 'balanced_score', 'ALL_ABOVE_BASELINE'],
    )

seed_info = seed_everything(
    cfg.train.seed,
    deterministic=getattr(cfg.train, 'deterministic', None),
    benchmark=getattr(cfg.train, 'benchmark', None),
)

if not cfg.model.enable_aux_mask:
    experiment_mode = 'baseline'
elif cfg.train.use_mask_conf_filter:
    experiment_mode = 'aux_mask + conf_filter'
else:
    experiment_mode = 'aux_mask'
if cfg.train.use_semantic_aux:
    experiment_mode += ' + semantic_aux'
if cfg.train.use_relation_aux:
    experiment_mode += ' + relation_aux'
if is_content_word_weighted_ce_enabled(cfg):
    experiment_mode += ' + content_word_weight'
if cfg.train.use_weak_mask_prior:
    experiment_mode += ' + weak_mask_prior'
if cfg.train.use_feature_reweight:
    experiment_mode += ' + feature_reweight'
if cfg.train.use_aux_warmup:
    experiment_mode += ' + aux_warmup'

# Data loading part
train_dataset, train_loader = create_dataset(cfg, 'train')
val_dataset, val_loader = create_dataset(cfg, 'val')
train_size = len(train_dataset)
val_size = len(val_dataset)
num_semantic_tags = train_dataset.get_num_semantic_tags() if hasattr(train_dataset, 'get_num_semantic_tags') else 0
num_relation_objects = train_dataset.get_num_relation_objects() if hasattr(train_dataset, 'get_num_relation_objects') else 0
num_relation_actions = train_dataset.get_num_relation_actions() if hasattr(train_dataset, 'get_num_relation_actions') else 0

if cfg.train.use_semantic_aux:
    dense_semantic_aux = cfg.train.semantic_loss_type != 'multilabel_bce'
    if dense_semantic_aux:
        if cfg.train.semantic_loss_type not in ('ce', 'ce_dice'):
            raise ValueError('Unknown semantic_loss_type: %s' % cfg.train.semantic_loss_type)
        if int(getattr(cfg.model, 'num_semantic_classes', 0) or 0) <= 0:
            print('Warning: dense semantic auxiliary branch requested but model.num_semantic_classes <= 0; loss_semantic will be 0.')
            cfg.train.use_semantic_aux = False
        else:
            print('Semantic auxiliary branch enabled.')
            print('Semantic supervision type: dense semantic map %s.' % cfg.train.semantic_loss_type)
            print('Number of semantic dense classes: %d' % cfg.model.num_semantic_classes)
    else:
        if num_semantic_tags <= 0:
            raise ValueError('Semantic auxiliary branch is enabled but no semantic tags were loaded.')
        print('Semantic auxiliary branch enabled.')
        print('Semantic supervision type: object/action multi-label BCE.')
        print('Number of semantic tags: %d' % num_semantic_tags)
        print('Semantic tag file: %s' % cfg.train.semantic_tag_file)
    print('lambda_semantic: %s' % cfg.train.lambda_semantic)
    print('use_semantic_detach: %s' % cfg.train.use_semantic_detach)
    print('use_semantic_partial_detach: %s' % cfg.train.use_semantic_partial_detach)
    print('semantic_detach_ratio: %s' % cfg.train.semantic_detach_ratio)
    print('semantic_update_visual: %s' % cfg.train.semantic_update_visual)
    print(
        'Semantic warmup: enabled=%s start=%s end=%s type=%s.'
        % (
            cfg.train.use_semantic_warmup,
            cfg.train.semantic_warmup_start,
            cfg.train.semantic_warmup_end,
            cfg.train.semantic_warmup_type,
        )
    )
    print(
        'Aux warmup: enabled=%s start_ratio=%s end_ratio=%s sem_decay_start_ratio=%s sem_decay_final_ratio=%s.'
        % (
            cfg.train.use_aux_warmup,
            cfg.train.aux_warmup_start_ratio,
            cfg.train.aux_warmup_end_ratio,
            cfg.train.semantic_decay_start_ratio,
            cfg.train.semantic_decay_final_ratio,
        )
    )
    print(
        'Semantic late start: enabled=%s start_iter=%s.'
        % (cfg.train.semantic_late_start, cfg.train.semantic_start_iter)
    )
    print('Relation auxiliary loss: %s.' % ('enabled' if cfg.train.use_relation_aux else 'disabled'))
    print(
        'Content word weighted CE: %s.'
        % ('enabled' if is_content_word_weighted_ce_enabled(cfg) else 'disabled')
    )
    if hasattr(train_dataset, 'get_semantic_label_stats'):
        semantic_label_stats = train_dataset.get_semantic_label_stats()
        if semantic_label_stats is not None:
            print(
                'Semantic label check: samples=%d all_zero_samples=%d avg_positive_tags=%.4f'
                % (
                    semantic_label_stats['total_samples'],
                    semantic_label_stats['all_zero_samples'],
                    semantic_label_stats['avg_positive_tags'],
                )
            )

if cfg.train.use_relation_aux:
    if num_relation_objects <= 0 or num_relation_actions <= 0:
        raise ValueError('Relation auxiliary branch is enabled but the dataset does not expose object/action vocab sizes.')
    print('Relation auxiliary branch enabled.')
    print('Number of relation objects: %d' % num_relation_objects)
    print('Number of relation actions: %d' % num_relation_actions)

# Keep decoder vocabulary / max length aligned with dataset preprocessing outputs.
cfg.model.transformer_decoder.vocab_size = train_dataset.get_vocab_size()
cfg.model.transformer_decoder.seq_length = train_dataset.get_max_seq_length()
if is_content_word_weighted_ce_enabled(cfg):
    cfg.train.content_word_token_ids = build_content_word_token_ids(train_dataset.get_word_to_idx())
    print('Content word weighted CE enabled. Token ids: %s' % cfg.train.content_word_token_ids)
else:
    cfg.train.content_word_token_ids = []

from utils.semantic_controls import PROTOCOL as CONTROLS_PROTOCOL, P1_PROTOCOLS, build_control_models

# Create model. P1 gives public modules independent initialization streams;
# legacy runs retain their historical constructor behavior.
if cfg.train.protocol_id in CONTROL_PROTOCOLS:
    change_detector, speaker = build_control_models(cfg, CARD, DynamicSpeaker)
    # Vocabulary and sequence length are now the actual dataset values.
    with open(os.path.join(output_dir, 'actual_model_config.json'), 'w', encoding='utf-8') as handle:
        json.dump(cfg, handle, indent=2, sort_keys=True)
elif str(getattr(cfg.train, 'protocol_id', 'legacy')) == 'p1_rsaca_20260913':
    with seeded_initialization(int(cfg.train.seed) + 1001):
        change_detector = CARD(cfg)
else:
    change_detector = CARD(cfg)
change_detector.to(device)

if cfg.train.protocol_id in CONTROL_PROTOCOLS:
    pass  # Already constructed in an isolated stream and explicitly paired.
elif str(getattr(cfg.train, 'protocol_id', 'legacy')) == 'p1_rsaca_20260913':
    with seeded_initialization(int(cfg.train.seed) + 2001):
        speaker = DynamicSpeaker(cfg)
else:
    speaker = DynamicSpeaker(cfg)
speaker.to(device)

if str(getattr(cfg.train, 'protocol_id', 'legacy')) in P1_PROTOCOLS:
    with open(os.path.join(output_dir, 'initial_parameter_summary.json'), 'w', encoding='utf-8') as handle:
        json.dump({
            'protocol_id': str(cfg.train.protocol_id),
            'seed': int(cfg.train.seed),
            'change_detector': parameter_summary(change_detector),
            'speaker': parameter_summary(speaker),
        }, handle, indent=2, sort_keys=True)

if str(getattr(cfg.train, 'protocol_id', 'legacy')) == FOLLOWUP_PROTOCOL:
    from utils.semantic_followup import validate_initialization_registration
    with open(os.path.join(output_dir, 'initial_parameter_summary.json'), encoding='utf-8') as handle:
        validate_initialization_registration(cfg, json.load(handle))

finetune_decoder_only = bool(getattr(cfg.train, 'finetune_decoder_only', False))
init_checkpoint = str(getattr(cfg.train, 'init_checkpoint', '') or '')
if finetune_decoder_only and not init_checkpoint:
    raise ValueError('train.finetune_decoder_only requires train.init_checkpoint')
if init_checkpoint:
    change_load, speaker_load = load_pretrained_checkpoint_compat(
        change_detector, speaker, init_checkpoint
    )
    if finetune_decoder_only:
        mismatches = {
            'change_detector_missing': list(change_load.missing_keys),
            'change_detector_unexpected': list(change_load.unexpected_keys),
            'speaker_missing': list(speaker_load.missing_keys),
            'speaker_unexpected': list(speaker_load.unexpected_keys),
        }
        if any(mismatches.values()):
            raise ValueError(
                'Decoder-only fine-tuning requires an architecture-exact init checkpoint: %s'
                % mismatches
            )
else:
    change_load = None
    speaker_load = None

if finetune_decoder_only:
    set_requires_grad(change_detector.parameters(), False)
    set_requires_grad(speaker.parameters(), True)
    print('Decoder-only fine-tuning enabled: CARD/change detector is frozen in eval mode.')

print(change_detector)
print(speaker)

experiment_summary = [
    'Experiment Summary:',
    f'  exp_name: {exp_name}',
    f'  mode: {experiment_mode}',
    f'  seed: {cfg.train.seed}',
    f'  data.dataset: {cfg.data.dataset}',
    f'  default_feature_dir: {cfg.data.default_feature_dir}',
    f'  semantic_feature_dir: {cfg.data.semantic_feature_dir}',
    f'  default_img_dir: {cfg.data.default_img_dir}',
    f'  semantic_img_dir: {cfg.data.semantic_img_dir}',
    f'  default_phase: {cfg.data.default_phase}',
    f'  semantic_phase: {cfg.data.semantic_phase}',
    f'  enable_aux_mask: {cfg.model.enable_aux_mask}',
    f'  lambda_mask: {cfg.train.lambda_mask}',
    f'  use_mask_conf_filter: {cfg.train.use_mask_conf_filter}',
    f'  mask_conf_threshold: {cfg.train.mask_conf_threshold}',
    f'  use_mask_warmup: {cfg.train.use_mask_warmup}',
    f'  mask_warmup_steps: {cfg.train.mask_warmup_steps}',
    f'  mask_loss_type: {cfg.train.mask_loss_type}',
    f'  mask_bce_dice_alpha: {cfg.train.mask_bce_dice_alpha}',
    f'  mask_ignore_index: {cfg.train.mask_ignore_index}',
    f'  use_weak_mask_prior: {cfg.train.use_weak_mask_prior}',
    f'  mask_alpha: {cfg.train.mask_alpha}',
    f'  use_feature_reweight: {cfg.train.use_feature_reweight}',
    f'  use_semantic_cross_attention: {cfg.train.use_semantic_cross_attention}',
    f'  use_semantic_hard_gate: {cfg.train.use_semantic_hard_gate}',
    f'  reweight_alpha: {cfg.train.reweight_alpha}',
    f'  pseudo_mask_root: {cfg.data.pseudo_mask_root}',
    f'  eval_anno_path: {cfg.data.eval_anno_path}',
    f'  use_semantic_aux: {cfg.train.use_semantic_aux}',
    f'  lambda_semantic: {cfg.train.lambda_semantic}',
    f'  use_semantic_detach: {cfg.train.use_semantic_detach}',
    f'  use_semantic_partial_detach: {cfg.train.use_semantic_partial_detach}',
    f'  semantic_detach_ratio: {cfg.train.semantic_detach_ratio}',
    f'  semantic_update_visual: {cfg.train.semantic_update_visual}',
    f'  use_semantic_warmup: {cfg.train.use_semantic_warmup}',
    f'  semantic_warmup_start: {cfg.train.semantic_warmup_start}',
    f'  semantic_warmup_end: {cfg.train.semantic_warmup_end}',
    f'  semantic_warmup_type: {cfg.train.semantic_warmup_type}',
    f'  use_aux_warmup: {cfg.train.use_aux_warmup}',
    f'  aux_warmup_start_ratio: {cfg.train.aux_warmup_start_ratio}',
    f'  aux_warmup_end_ratio: {cfg.train.aux_warmup_end_ratio}',
    f'  selection_strategy: {cfg.train.selection_strategy}',
    f'  lr_scheduler: {cfg.train.optim.scheduler}',
    f'  lr_warmup_steps: {cfg.train.optim.warmup_steps}',
    f'  min_lr_ratio: {cfg.train.optim.min_lr_ratio}',
    f'  pretrained_lr_scale: {cfg.train.optim.pretrained_lr_scale}',
    f'  init_checkpoint: {cfg.train.init_checkpoint}',
    f'  finetune_steps: {cfg.train.finetune_steps}',
    f'  finetune_decoder_only: {finetune_decoder_only}',
    f'  max_iter: {cfg.train.max_iter}',
    f'  save_interval: {cfg.train.save_interval}',
    f'  eval_interval: {cfg.train.eval_interval}',
    f'  snapshot_interval: {cfg.train.snapshot_interval}',
    f'  semantic_decay_start_ratio: {cfg.train.semantic_decay_start_ratio}',
    f'  semantic_decay_final_ratio: {cfg.train.semantic_decay_final_ratio}',
    f'  semantic_late_start: {cfg.train.semantic_late_start}',
    f'  semantic_start_iter: {cfg.train.semantic_start_iter}',
    f'  semantic_loss_type: {cfg.train.semantic_loss_type}',
    f'  semantic_tag_file: {cfg.train.semantic_tag_file}',
    f'  semantic_aux_dropout: {cfg.train.semantic_aux_dropout}',
    f'  semantic_normalize_synonyms: {cfg.train.semantic_normalize_synonyms}',
    f'  num_semantic_tags: {num_semantic_tags}',
    f'  use_relation_aux: {cfg.train.use_relation_aux}',
    f'  lambda_obj: {cfg.train.lambda_obj}',
    f'  lambda_act: {cfg.train.lambda_act}',
    f'  lambda_rel: {cfg.train.lambda_rel}',
    f'  relation_aux_dropout: {cfg.train.relation_aux_dropout}',
    f'  semantic_warmup_steps: {cfg.train.semantic_warmup_steps}',
    f'  semantic_threshold: {cfg.train.semantic_threshold}',
    f'  num_relation_objects: {num_relation_objects}',
    f'  num_relation_actions: {num_relation_actions}',
    f'  use_content_word_weight: {cfg.train.use_content_word_weight}',
    f'  use_content_word_weighted_ce: {cfg.train.use_content_word_weighted_ce}',
    f'  content_word_weight: {cfg.train.content_word_weight}',
    f'  max_content_word_weight: {cfg.train.max_content_word_weight}',
    f'  normalize_content_word_weights: {cfg.train.normalize_content_word_weights}',
    f'  content_word_token_count: {len(cfg.train.content_word_token_ids)}',
]
for line in experiment_summary:
    print(line)

with open(os.path.join(output_dir, 'model_print'), 'w') as f:
    print(change_detector, file=f)
    print(speaker, file=f)
    for line in experiment_summary:
        print(line, file=f)

all_params = [
    parameter
    for parameter in list(change_detector.parameters()) + list(speaker.parameters())
    if parameter.requires_grad
]
if not all_params:
    raise ValueError('No trainable parameters remain after applying fine-tune freeze settings.')
total_parameter_count = sum(
    parameter.numel()
    for parameter in list(change_detector.parameters()) + list(speaker.parameters())
)
trainable_parameter_count = sum(parameter.numel() for parameter in all_params)
with open(os.path.join(output_dir, 'model_summary.txt'), 'w', encoding='utf-8') as f:
    f.write('total_parameters=%d\n' % total_parameter_count)
    f.write('trainable_parameters=%d\n' % trainable_parameter_count)
    f.write('device=%s\n' % device)
    f.write('seed=%d\n' % int(cfg.train.seed))
    f.write('seed_info=%s\n' % json.dumps(seed_info, ensure_ascii=False, sort_keys=True))
    f.write('\nCARD\n%s\n\nDynamicSpeaker\n%s\n' % (change_detector, speaker))
run_state.update(
    experiment_group=str(getattr(cfg, 'experiment_group', '') or ''),
    description=str(getattr(cfg, 'description', '') or ''),
    tags=list(getattr(cfg, 'tags', []) or []),
    model_name=str(getattr(cfg.model, 'type', '') or 'card'),
    train_samples=train_size,
    val_samples=val_size,
    total_parameters=total_parameter_count,
    trainable_parameters=trainable_parameter_count,
    device=str(device),
)
optimizer_params, lr_group_summary = build_transfer_parameter_groups(
    change_detector,
    speaker,
    cfg,
    init_checkpoint,
    change_missing=change_load.missing_keys if change_load is not None else (),
    speaker_missing=speaker_load.missing_keys if speaker_load is not None else (),
)
optimizer = build_optimizer(optimizer_params, cfg)
scheduler_cfg = cfg
if a0_trial:
    from copy import deepcopy
    scheduler_cfg = deepcopy(cfg)
    scheduler_cfg.train.max_iter = scheduler_cfg.train.total_steps = 10000
lr_scheduler, scheduler_step_per_iteration = build_lr_scheduler(optimizer, scheduler_cfg)
if a0_trial:
    from utils.a0_grid_trial import TechnicalTrial
    trial_audit = TechnicalTrial(change_detector, speaker, device)
print('LR parameter groups: %s' % json.dumps(lr_group_summary, sort_keys=True))
semantic_loss_func = nn.BCEWithLogitsLoss() if cfg.train.use_semantic_aux else None
relation_loss_func = nn.BCEWithLogitsLoss() if cfg.train.use_relation_aux else None

# Train loop
t = 0
epoch = 0
printed_binary_mask_warning = False
best_training_records = {
    'cider': {'score': -float('inf'), 'snapshot': None},
    'spice': {'score': -float('inf'), 'snapshot': None},
    'balanced': {'score': -float('inf'), 'snapshot': None, 'all_above_baseline': False},
}

if finetune_decoder_only:
    set_mode('eval', [change_detector])
    set_mode('train', [speaker])
else:
    set_mode('train', [change_detector, speaker])

while t < cfg.train.max_iter:
    epoch += 1
    print('Starting epoch %d' % epoch)

    speaker_loss_avg = AverageMeter()
    constraint_loss_avg = AverageMeter()
    total_loss_avg = AverageMeter()
    if epoch > cfg.train.scheduled_sampling_start and cfg.train.scheduled_sampling_start >= 0:
        frac = (epoch - cfg.train.scheduled_sampling_start) // cfg.train.scheduled_sampling_increase_every
        ss_prob_prev = ss_prob
        ss_prob = min(cfg.train.scheduled_sampling_increase_prob * frac,
                      cfg.train.scheduled_sampling_max_prob)
        speaker.ss_prob = ss_prob
        if ss_prob_prev != ss_prob:
            print('Updating scheduled sampling rate: %.4f -> %.4f' % (ss_prob_prev, ss_prob))
    for i, batch in enumerate(train_loader):
        iter_start_time = time.time()

        batch_data = unpack_batch(batch)
        d_feats = batch_data['feature_before']
        sc_feats = batch_data['feature_after']
        labels = batch_data['caption_tokens']
        labels_with_ignore = batch_data['labels_with_ignore']
        masks = batch_data['caption_mask']
        pseudo_masks = batch_data.get('mask')
        semantic_labels = batch_data.get('semantic_labels')
        semantic_targets = batch_data.get('semantic_targets')
        semantic_dense = batch_data.get('semantic_dense')
        semantic_before = batch_data.get('semantic_before')
        semantic_after = batch_data.get('semantic_after')
        semantic_diff = batch_data.get('semantic_diff')
        semantic_confidence = batch_data.get('semantic_confidence')

        batch_size = d_feats.size(0)
        labels = labels.squeeze(1)
        labels_with_ignore = labels_with_ignore.squeeze(1)

        masks = masks.squeeze(1).float()

        d_feats, sc_feats = d_feats.to(device), sc_feats.to(device)

        labels, labels_with_ignore, masks = labels.to(device), labels_with_ignore.to(device), masks.to(device)
        if pseudo_masks is not None:
            pseudo_masks = pseudo_masks.to(device)
            if pseudo_masks.dtype != torch.long:
                pseudo_masks = pseudo_masks.float()
        if semantic_labels is not None:
            semantic_labels = semantic_labels.to(device).float()
        if semantic_dense is not None:
            semantic_dense = semantic_dense.to(device).long()
        semantic_before = move_optional_tensor(semantic_before, device, dtype=torch.long)
        semantic_after = move_optional_tensor(semantic_after, device, dtype=torch.long)
        semantic_diff = move_optional_tensor(semantic_diff, device, dtype=torch.long)
        semantic_confidence = move_optional_tensor(semantic_confidence, device, dtype=torch.float32)

        if hasattr(change_detector, 'set_global_step'):
            change_detector.set_global_step(t)
        semantic_targets = move_semantic_targets_to_device(semantic_targets, device)

        optimizer.zero_grad()

        change_outputs = change_detector(
            d_feats,
            sc_feats,
            semantic_before=semantic_before,
            semantic_after=semantic_after,
            semantic_diff=semantic_diff,
            semantic_confidence=semantic_confidence,
            grid_counts=move_optional_tensor(batch_data.get('grid_counts'), device),
        )
        encoder_output, con_loss, ind_loss, _, _, mask_pred, semantic_logits, relation_aux_logits = unpack_change_detector_output(change_outputs)

        loss_pos, _, att_pos = speaker._forward(encoder_output,
                                                labels, masks, labels_with_ignore=labels_with_ignore)

        cap_loss = loss_pos
        cap_loss_val = cap_loss.item()
        con_loss_val = con_loss.item()
        ind_loss_val = ind_loss.item()
        mask_loss = None
        mask_loss_val = 0.0
        weighted_mask_loss_val = 0.0
        semantic_loss = None
        semantic_loss_val = 0.0
        effective_lambda_semantic = 0.0
        weighted_semantic_loss_val = 0.0
        object_loss = None
        action_loss = None
        relation_loss = None
        object_loss_val = 0.0
        action_loss_val = 0.0
        relation_loss_val = 0.0
        object_pos_count = 0.0
        action_pos_count = 0.0
        relation_pos_count = 0.0
        current_iter = t + 1
        aux_progress = float(current_iter) / float(max(1, cfg.train.max_iter))
        if cfg.train.use_aux_warmup:
            effective_lambda_mask, effective_lambda_semantic = get_aux_weights(
                aux_progress,
                cfg.train.lambda_mask,
                cfg.train.lambda_semantic,
                warmup_start=cfg.train.aux_warmup_start_ratio,
                warmup_end=cfg.train.aux_warmup_end_ratio,
                sem_decay_start=cfg.train.semantic_decay_start_ratio,
                sem_decay_final_ratio=cfg.train.semantic_decay_final_ratio,
            )
            if not cfg.model.enable_aux_mask:
                effective_lambda_mask = 0.0
            if not cfg.train.use_semantic_aux:
                effective_lambda_semantic = 0.0
        else:
            effective_lambda_mask = get_effective_lambda_mask(cfg, current_iter)
            effective_lambda_semantic = (
                get_effective_lambda_semantic(
                    current_iter,
                    cfg.train.lambda_semantic,
                    cfg.train.use_semantic_warmup,
                    cfg.train.semantic_warmup_start,
                    cfg.train.semantic_warmup_end,
                    cfg.train.semantic_warmup_type,
                    cfg.train.semantic_late_start,
                    cfg.train.semantic_start_iter,
                )
                if cfg.train.use_semantic_aux
                else 0.0
            )
        mask_metric_values = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'iou': 0.0, 'miou': 0.0}
        semantic_metric_values = {'miou': 0.0}
        if cfg.model.enable_aux_mask and cfg.train.lambda_mask > 0:
            if pseudo_masks is None or mask_pred is None:
                if not printed_binary_mask_warning:
                    print('Warning: mask auxiliary loss requested but mask label or prediction is missing; loss_mask=0 for missing batches.')
                    printed_binary_mask_warning = True
                mask_loss = mask_pred.sum() * 0.0 if mask_pred is not None else cap_loss * 0.0
            else:
                ignore_mask = None
                if mask_pred.size(1) == 1 and cfg.train.use_mask_conf_filter:
                    if not printed_binary_mask_warning:
                        valid_for_binary_check = pseudo_masks
                        if cfg.train.mask_ignore_index is not None:
                            valid_for_binary_check = pseudo_masks[pseudo_masks != float(cfg.train.mask_ignore_index)]
                        if valid_for_binary_check.numel() > 0:
                            is_binary_mask = bool(torch.all((valid_for_binary_check == 0) | (valid_for_binary_check == 1)).item())
                            if is_binary_mask:
                                print('Warning: pseudo masks appear binary. mask_conf_threshold has little effect unless masks store soft confidence values.')
                        printed_binary_mask_warning = True
                    confidence = torch.maximum(pseudo_masks.float(), 1.0 - pseudo_masks.float())
                    ignore_mask = confidence < cfg.train.mask_conf_threshold
                mask_loss = compute_mask_loss(
                    mask_pred,
                    pseudo_masks,
                    ignore_mask=ignore_mask,
                    loss_type=cfg.train.mask_loss_type,
                    bce_dice_alpha=cfg.train.mask_bce_dice_alpha,
                    ignore_index=cfg.train.mask_ignore_index,
                    include_background=getattr(cfg.train, 'mask_dice_include_background', False),
                )
                with torch.no_grad():
                    mask_metric_values = segmentation_metrics(
                        mask_pred.detach(), pseudo_masks.detach(), ignore_index=cfg.train.mask_ignore_index
                    )
            mask_loss_val = mask_loss.item()
            weighted_mask_loss_val = effective_lambda_mask * mask_loss_val
        if cfg.train.use_semantic_aux:
            if semantic_logits is None:
                semantic_loss = cap_loss * 0.0
            elif semantic_logits.dim() == 4:
                if semantic_dense is None:
                    print('Warning: dense semantic auxiliary loss requested but semantic target is missing; loss_sem=0 for this batch.')
                    semantic_loss = semantic_logits.sum() * 0.0
                else:
                    semantic_loss = compute_dense_semantic_loss(
                        semantic_logits,
                        semantic_dense,
                        loss_type=cfg.train.semantic_loss_type,
                        ignore_index=getattr(cfg.train, 'semantic_ignore_index', -1),
                        include_background=getattr(cfg.train, 'semantic_dice_include_background', False),
                    )
                    with torch.no_grad():
                        semantic_metric_values = segmentation_metrics(
                            semantic_logits.detach(),
                            semantic_dense.detach(),
                            ignore_index=getattr(cfg.train, 'semantic_ignore_index', -1),
                        )
            elif semantic_labels is None:
                semantic_loss = semantic_logits.sum() * 0.0
            else:
                if semantic_logits.shape != semantic_labels.shape:
                    raise ValueError(
                        'semantic_logits shape %s does not match semantic_labels shape %s.'
                        % (tuple(semantic_logits.shape), tuple(semantic_labels.shape))
                    )
                semantic_loss = semantic_loss_func(semantic_logits, semantic_labels.float())
            semantic_loss_val = semantic_loss.item()
            weighted_semantic_loss_val = effective_lambda_semantic * semantic_loss_val

        lambda_obj_current = get_warmup_lambda(cfg.train.lambda_obj, t, cfg.train.semantic_warmup_steps)
        lambda_act_current = get_warmup_lambda(cfg.train.lambda_act, t, cfg.train.semantic_warmup_steps)
        lambda_rel_current = get_warmup_lambda(cfg.train.lambda_rel, t, cfg.train.semantic_warmup_steps)
        if cfg.train.use_relation_aux:
            if semantic_targets is None:
                raise ValueError('Relation semantic targets are required when train.use_relation_aux is enabled.')
            if relation_aux_logits is None:
                raise ValueError('CARD did not return relation_aux_logits while train.use_relation_aux is enabled.')
            for key in ('objects', 'actions', 'relations'):
                if key not in semantic_targets or key not in relation_aux_logits:
                    raise ValueError('Missing relation auxiliary key: %s' % key)
                if relation_aux_logits[key].shape != semantic_targets[key].shape:
                    raise ValueError(
                        'relation_aux_logits[%s] shape %s does not match semantic_targets[%s] shape %s.'
                        % (key, tuple(relation_aux_logits[key].shape), key, tuple(semantic_targets[key].shape))
                    )
            object_loss = relation_loss_func(relation_aux_logits['objects'], semantic_targets['objects'])
            action_loss = relation_loss_func(relation_aux_logits['actions'], semantic_targets['actions'])
            relation_loss = relation_loss_func(relation_aux_logits['relations'], semantic_targets['relations'])
            object_loss_val = object_loss.item()
            action_loss_val = action_loss.item()
            relation_loss_val = relation_loss.item()
            object_pos_count = semantic_targets['objects'].sum().item()
            action_pos_count = semantic_targets['actions'].sum().item()
            relation_pos_count = semantic_targets['relations'].sum().item()

        main_loss = cap_loss + 0.001 * con_loss + 0.001 * ind_loss
        if mask_loss is not None:
            main_loss = main_loss + effective_lambda_mask * mask_loss
        if object_loss is not None:
            main_loss = main_loss + lambda_obj_current * object_loss
        if action_loss is not None:
            main_loss = main_loss + lambda_act_current * action_loss
        if relation_loss is not None:
            main_loss = main_loss + lambda_rel_current * relation_loss

        weighted_semantic_loss = None
        if semantic_loss is not None:
            weighted_semantic_loss = effective_lambda_semantic * semantic_loss

        total_loss = main_loss
        if weighted_semantic_loss is not None:
            total_loss = total_loss + weighted_semantic_loss

        total_loss_val = total_loss.item()
        main_loss_val = main_loss.item()

        speaker_loss_avg.update(cap_loss_val, 2 * batch_size)
        constraint_loss_avg.update(con_loss_val + ind_loss_val, 2 * batch_size)
        total_loss_avg.update(total_loss_val, 2 * batch_size)

        stats = {}

        stats['lr'] = optimizer.param_groups[0]['lr']
        for param_group in optimizer.param_groups:
            group_name = param_group.get('group_name')
            if group_name:
                stats['lr_' + group_name] = param_group['lr']
        stats['aux_progress'] = aux_progress
        stats['cap_loss'] = cap_loss_val
        stats['loss_cap'] = cap_loss_val
        stats['loss_caption'] = cap_loss_val
        stats['avg_cap_loss'] = speaker_loss_avg.avg
        stats['con_loss'] = con_loss_val
        stats['ind_loss'] = ind_loss_val
        stats['loss_card_con'] = con_loss_val
        stats['loss_card_ind'] = ind_loss_val
        stats['avg_constraint_loss'] = constraint_loss_avg.avg
        stats['lambda_mask'] = cfg.train.lambda_mask
        stats['use_mask_aux'] = float(cfg.model.enable_aux_mask)
        stats['effective_lambda_mask'] = effective_lambda_mask
        stats['lambda_mask_t'] = effective_lambda_mask
        stats['lambda_semantic'] = cfg.train.lambda_semantic
        stats['effective_lambda_semantic'] = effective_lambda_semantic
        stats['lambda_sem_t'] = effective_lambda_semantic
        stats['use_aux_warmup'] = float(cfg.train.use_aux_warmup)
        stats['use_semantic_warmup'] = float(cfg.train.use_semantic_warmup)
        stats['semantic_warmup_start'] = cfg.train.semantic_warmup_start
        stats['semantic_warmup_end'] = cfg.train.semantic_warmup_end
        stats['semantic_late_start'] = float(cfg.train.semantic_late_start)
        stats['semantic_start_iter'] = cfg.train.semantic_start_iter
        stats['num_semantic_tags'] = num_semantic_tags
        stats['use_semantic_aux'] = float(cfg.train.use_semantic_aux)
        stats['use_semantic_detach'] = float(cfg.train.use_semantic_detach)
        stats['use_semantic_partial_detach'] = float(cfg.train.use_semantic_partial_detach)
        stats['semantic_detach_ratio'] = cfg.train.semantic_detach_ratio
        stats['semantic_update_visual'] = float(cfg.train.semantic_update_visual)
        stats['use_feature_reweight'] = float(cfg.train.use_feature_reweight)
        stats['reweight_alpha'] = cfg.train.reweight_alpha
        stats['loss_mask'] = mask_loss_val
        stats['weighted_mask_loss'] = weighted_mask_loss_val
        stats['loss_semantic'] = semantic_loss_val
        stats['loss_sem'] = semantic_loss_val
        stats['weighted_semantic_loss'] = weighted_semantic_loss_val
        stats['mask_precision'] = mask_metric_values.get('precision', 0.0)
        stats['mask_recall'] = mask_metric_values.get('recall', 0.0)
        stats['mask_f1'] = mask_metric_values.get('f1', 0.0)
        stats['mask_iou'] = mask_metric_values.get('iou', 0.0)
        stats['mask_miou'] = mask_metric_values.get('miou', 0.0)
        stats['semantic_miou'] = semantic_metric_values.get('miou', 0.0)
        semantic_debug_info = getattr(change_detector, 'semantic_detach_debug', {})
        for debug_key in (
            'semantic_input_requires_grad',
            'diff_features_requires_grad',
            'caption_input_requires_grad',
            'semantic_logits_requires_grad',
            'semantic_branch_depends_on_decoder',
            'feature_reweight_enabled',
        ):
            stats[debug_key] = semantic_debug_info.get(debug_key, 0.0)
        stats['caption_decoder_grad_from_semantic_blocked'] = 0.0
        stats['semantic_head_grad_norm'] = 0.0
        stats['decoder_grad_norm_after_main_loss'] = 0.0
        stats['decoder_grad_norm_after_semantic_loss'] = 0.0
        stats['main_loss'] = main_loss_val
        stats['total_loss'] = total_loss_val
        stats['loss_total'] = total_loss_val
        stats['avg_total_loss'] = total_loss_avg.avg
        if cfg.model.enable_aux_mask and cfg.train.lambda_mask > 0:
            stats['mask_loss'] = mask_loss_val
        if cfg.train.use_relation_aux:
            stats['loss_obj'] = object_loss_val
            stats['loss_act'] = action_loss_val
            stats['loss_rel'] = relation_loss_val
            stats['lambda_obj_current'] = lambda_obj_current
            stats['lambda_act_current'] = lambda_act_current
            stats['lambda_rel_current'] = lambda_rel_current
            stats['object_pos_count'] = object_pos_count
            stats['action_pos_count'] = action_pos_count
            stats['relation_pos_count'] = relation_pos_count

        #results, sample_logprobs = model(d_feats, q_feats, labels, cfg=cfg, mode='sample')
        if finetune_decoder_only:
            # Auxiliary heads belong to the frozen change detector. Keep their
            # losses for monitoring, but backpropagate only the loss containing
            # the trainable speaker path; a standalone frozen auxiliary loss
            # has no grad_fn and would fail on backward().
            main_loss.backward()
            decoder_grad_after_main = grad_norm(speaker.parameters())
            stats['decoder_grad_norm_after_main_loss'] = decoder_grad_after_main
            stats['decoder_grad_norm_after_semantic_loss'] = decoder_grad_after_main
            stats['caption_decoder_grad_from_semantic_blocked'] = 1.0
        elif cfg.train.use_semantic_partial_detach and weighted_semantic_loss is not None:
            main_loss.backward(retain_graph=True)
            decoder_grad_after_main = grad_norm(speaker.parameters())
            speaker_requires_grad = set_requires_grad(speaker.parameters(), False)
            try:
                weighted_semantic_loss.backward()
            finally:
                restore_requires_grad(speaker.parameters(), speaker_requires_grad)
            decoder_grad_after_semantic = grad_norm(speaker.parameters())
            stats['decoder_grad_norm_after_main_loss'] = decoder_grad_after_main
            stats['decoder_grad_norm_after_semantic_loss'] = decoder_grad_after_semantic
            stats['caption_decoder_grad_from_semantic_blocked'] = float(
                abs(decoder_grad_after_semantic - decoder_grad_after_main) <= 1e-12
            )
        else:
            total_loss.backward()
            decoder_grad_after_main = grad_norm(speaker.parameters())
            stats['decoder_grad_norm_after_main_loss'] = decoder_grad_after_main
            stats['decoder_grad_norm_after_semantic_loss'] = decoder_grad_after_main
            stats['caption_decoder_grad_from_semantic_blocked'] = float(
                not cfg.train.use_semantic_aux
                or semantic_debug_info.get('semantic_branch_depends_on_decoder', 0.0) == 0.0
            )
        if getattr(change_detector, 'semantic_head', None) is not None:
            stats['semantic_head_grad_norm'] = grad_norm(change_detector.semantic_head.parameters())
        if getattr(change_detector, 'semantic_dense_head', None) is not None:
            stats['semantic_head_grad_norm'] = grad_norm(change_detector.semantic_dense_head.parameters())
        if cfg.train.grad_clip != -1.0:  # enable, -1 == disable
            nn.utils.clip_grad_norm_(change_detector.parameters(), cfg.train.grad_clip)
            nn.utils.clip_grad_norm_(speaker.parameters(), cfg.train.grad_clip)

        if a0_trial:
            trial_audit.update(t + 1, cfg.train.optim.warmup_steps, int(d_feats.size(0)),
                               cfg.data.train.batch_size, total_loss_val)
        optimizer.step()
        if scheduler_step_per_iteration:
            lr_scheduler.step()

        iter_end_time = time.time() - iter_start_time

        t += 1

        if t % cfg.train.log_interval == 0:
            train_logger.print_current_stats(epoch, i, t, stats, iter_end_time)
            append_jsonl(train_jsonl_path, {'epoch': epoch, 'iter': t, **stats})
            structured_metrics.log(
                'train',
                stats,
                epoch=epoch,
                global_step=t,
                step=i,
                duration_seconds=iter_end_time,
            )
            train_logger.plot_current_stats(
                epoch,
                float(i * batch_size) / train_size, stats, 'loss')

        if t % cfg.train.snapshot_interval == 0 or t >= cfg.train.max_iter:
            speaker_state = speaker.state_dict()
            chg_det_state = change_detector.state_dict()
            checkpoint = {
                'change_detector_state': chg_det_state,
                'speaker_state': speaker_state,
                'model_cfg': cfg,
                'global_step': t,
            }
            save_path = os.path.abspath(os.path.join(
                snapshot_dir, snapshot_file_format % (exp_name, t)))
            is_p1_protocol = str(getattr(cfg.train, 'protocol_id', 'legacy')) in P1_PROTOCOLS
            save_checkpoint(
                checkpoint,
                save_path,
                immutable=is_p1_protocol,
                write_checksum=is_p1_protocol,
                expected_step=t if is_p1_protocol else None,
            )

            print('Running eval at iter %d' % t)
            set_mode('eval', [change_detector, speaker])
            validation_rng_state = capture_rng_state() if str(getattr(cfg.train, 'protocol_id', 'legacy')) in P1_PROTOCOLS else None
            with torch.no_grad():
                test_iter_start_time = time.time()

                idx_to_word = train_dataset.get_idx_to_word()

                if args.visualize:
                    sample_subdir_path = sample_subdir_format % (exp_name, t)
                    sample_save_dir = os.path.join(sample_dir, sample_subdir_path)
                    if not os.path.exists(sample_save_dir):
                        os.makedirs(sample_save_dir)
                sent_subdir_path = sent_subdir_format % (exp_name, t)
                sent_save_dir = os.path.join(sent_dir, sent_subdir_path)
                if not os.path.exists(sent_save_dir):
                    os.makedirs(sent_save_dir)

                result_sents_pos = {}
                if a0_grid:
                    from utils.a0_grid_protocol import diagnostic_rows
                    a0_diagnostics = {}
                val_f1_counts = {
                    'objects': {'tp': 0, 'fp': 0, 'fn': 0},
                    'actions': {'tp': 0, 'fp': 0, 'fn': 0},
                    'relations': {'tp': 0, 'fp': 0, 'fn': 0},
                }
                for val_i, val_batch in enumerate(val_loader):
                    val_data = unpack_batch(val_batch)
                    d_feats = val_data['feature_before']
                    sc_feats = val_data['feature_after']
                    labels = val_data['caption_tokens']
                    labels_with_ignore = val_data['labels_with_ignore']
                    masks = val_data['caption_mask']
                    d_img_paths = val_data['image_before']
                    semantic_targets = val_data.get('semantic_targets')
                    semantic_before = val_data.get('semantic_before')
                    semantic_after = val_data.get('semantic_after')
                    semantic_diff = val_data.get('semantic_diff')
                    semantic_confidence = val_data.get('semantic_confidence')

                    val_batch_size = d_feats.size(0)

                    d_feats, sc_feats = d_feats.to(device), sc_feats.to(device)

                    labels, labels_with_ignore, masks = labels.to(device), labels_with_ignore.to(device), masks.to(device)
                    semantic_before = move_optional_tensor(semantic_before, device, dtype=torch.long)
                    semantic_after = move_optional_tensor(semantic_after, device, dtype=torch.long)
                    semantic_diff = move_optional_tensor(semantic_diff, device, dtype=torch.long)
                    semantic_confidence = move_optional_tensor(semantic_confidence, device, dtype=torch.float32)
                    if hasattr(change_detector, 'set_global_step'):
                        change_detector.set_global_step(t)
                    semantic_targets = move_semantic_targets_to_device(semantic_targets, device)


                    change_outputs = change_detector(
                        d_feats,
                        sc_feats,
                        semantic_before=semantic_before,
                        semantic_after=semantic_after,
                        semantic_diff=semantic_diff,
                        semantic_confidence=semantic_confidence,
                        grid_counts=move_optional_tensor(val_data.get('grid_counts'), device),
                    )

                    if a0_grid:
                        a0_diagnostics.update(diagnostic_rows(
                            change_detector.semantic_cross_fusion,
                            [os.path.basename(path) for path in d_img_paths]))
                    encoder_output, _, _, att1, att2, _, _, relation_aux_logits = unpack_change_detector_output(change_outputs)
                    if cfg.train.use_relation_aux:
                        if relation_aux_logits is None or semantic_targets is None:
                            raise ValueError('Relation auxiliary validation requires logits and semantic targets.')
                        threshold = cfg.train.semantic_threshold
                        update_micro_f1_counts(val_f1_counts['objects'], relation_aux_logits['objects'], semantic_targets['objects'], threshold)
                        update_micro_f1_counts(val_f1_counts['actions'], relation_aux_logits['actions'], semantic_targets['actions'], threshold)
                        update_micro_f1_counts(val_f1_counts['relations'], relation_aux_logits['relations'], semantic_targets['relations'], threshold)


                    speaker_output_pos, _ = speaker.sample(
                        encoder_output,
                        sample_max=1 if bool(getattr(cfg.train, 'validation_greedy', False)) else 0,
                    )

                    gen_sents_pos = decode_sequence_transformer(idx_to_word, speaker_output_pos[:, 1:]) # no start

                    for val_j in range(speaker_output_pos.size(0)):
                        gts = decode_sequence_transformer(idx_to_word, labels[val_j][:, 1:])

                        sent_pos = gen_sents_pos[val_j]

                        image_id = os.path.basename(d_img_paths[val_j])
                        if cfg.train.protocol_id in SUPPLEMENT_PROTOCOLS and image_id in result_sents_pos:
                            raise ValueError('Duplicate validation sample ID: '+image_id)
                        result_sents_pos[image_id] = sent_pos

                        message = '%s results:\n' % d_img_paths[val_j]
                        message += '\t' + sent_pos + '\n'
                        message += '----------<GROUND TRUTHS>----------\n'
                        for gt in gts:
                            message += gt + '\n'
                        message += '===================================\n'
                        print(message)

                test_iter_end_time = time.time() - test_iter_start_time
                result_save_path_pos = os.path.join(sent_save_dir, 'sc_results.json')
                coco_gen_format_save(result_sents_pos, result_save_path_pos)
                if a0_grid:
                    from utils.semantic_control_audit import write as write_grid
                    if set(a0_diagnostics) != set(result_sents_pos):
                        raise ValueError('A0 validation diagnostics lack prediction IDs')
                    write_grid(Path(sent_save_dir)/'a0_grid_diagnostics.json', a0_diagnostics, immutable=True)
                if cfg.train.protocol_id in CONTROL_PROTOCOLS:
                    from utils.semantic_control_audit import read as read_evidence, write as write_evidence, prediction_identity
                    expected_ids = [os.path.basename(val_dataset.idx_to_filename[str(index)])
                                    for index in val_dataset.split_idxs]
                    identity = prediction_identity(result_save_path_pos, cfg.data.eval_anno_path, expected_ids)
                    identity.update(prediction=os.path.abspath(result_save_path_pos),
                                    reference=os.path.abspath(cfg.data.eval_anno_path))
                    identity_path = os.path.join(output_dir, 'validation_prediction_identity.json')
                    identities = read_evidence(identity_path) if os.path.exists(identity_path) else {}
                    if str(t) in identities:
                        raise ValueError('Duplicate controls validation step')
                    identities[str(t)] = identity
                    write_evidence(identity_path, identities)
                val_stats = {}
                if cfg.train.use_relation_aux:
                    val_stats.update({
                        'object_f1': micro_f1_from_counts(val_f1_counts['objects']),
                        'action_f1': micro_f1_from_counts(val_f1_counts['actions']),
                        'relation_f1': micro_f1_from_counts(val_f1_counts['relations']),
                    })

                caption_metrics = evaluate_caption_metrics_if_available(cfg, result_save_path_pos)
                if caption_metrics is not None:
                    metrics_save_path = os.path.join(sent_save_dir, 'metrics.json')
                    with open(metrics_save_path, 'w', encoding='utf-8') as f:
                        json.dump(caption_metrics, f, indent=2)
                    for metric_name in ('Bleu_1', 'Bleu_2', 'Bleu_3', 'Bleu_4', 'METEOR', 'ROUGE_L', 'CIDEr', 'SPICE'):
                        if metric_name in caption_metrics:
                            val_stats[metric_name] = float(caption_metrics[metric_name])
                    val_stats['balanced_score'] = float(caption_metrics['balanced_score'])
                    val_stats['ALL_ABOVE_BASELINE'] = float(caption_metrics['all_above_baseline'])
                    update_best_training_checkpoints(
                        output_dir,
                        save_path,
                        caption_metrics,
                        best_training_records,
                        create_aliases=not is_p1_protocol,
                    )
                    csv_row = {'iter': t, 'snapshot_path': save_path}
                    csv_row.update({key: val_stats.get(key, '') for key in ('Bleu_1', 'Bleu_2', 'Bleu_3', 'Bleu_4', 'METEOR', 'ROUGE_L', 'CIDEr', 'SPICE', 'balanced_score', 'ALL_ABOVE_BASELINE')})
                    write_single_row_csv(
                        val_metrics_csv_path,
                        csv_row,
                        fieldnames=['iter', 'snapshot_path', 'Bleu_1', 'Bleu_2', 'Bleu_3', 'Bleu_4', 'METEOR', 'ROUGE_L', 'CIDEr', 'SPICE', 'balanced_score', 'ALL_ABOVE_BASELINE'],
                        append=True,
                    )

                if val_stats:
                    val_logger.print_current_stats(epoch, 0, t, val_stats, test_iter_end_time)
                    structured_metrics.log(
                        'val',
                        val_stats,
                        epoch=epoch,
                        global_step=t,
                        step=0,
                        duration_seconds=test_iter_end_time,
                    )

            if validation_rng_state is not None:
                restore_rng_state(validation_rng_state)
            if a0_trial:
                trial_audit.validation(a0_diagnostics, validation_rng_state, capture_rng_state())
            if finetune_decoder_only:
                set_mode('eval', [change_detector])
                set_mode('train', [speaker])
            else:
                set_mode('train', [change_detector, speaker])

        if t >= cfg.train.max_iter:
            break
    if not scheduler_step_per_iteration:
        lr_scheduler.step()

if a0_trial:
    from utils.semantic_control_audit import write as write_grid
    write_grid(Path(output_dir)/'a0_trial_receipt.json', trial_audit.report(), immutable=True)

run_state.complete(
    final_epoch=epoch,
    final_global_step=t,
    total_training_seconds=time.time() - training_wall_start,
    checkpoint_selection_deferred=True,
    selection_metric=str(cfg.train.selection_strategy),
    training_best_records=best_training_records,
)
