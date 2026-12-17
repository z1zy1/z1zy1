import json
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.nn.init import xavier_uniform_

from utils.semantic_label import ACTION_VOCAB, OBJECT_VOCAB
from utils.semantic_tags import read_semantic_tags


class CrossTransformer(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_head, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

    def forward(self, input1, input2):
        attn_output, attn_weight = self.attention(input1, input2, input2)
        output = input1 + self.dropout1(attn_output)
        output = self.norm1(output)
        return output, attn_weight


class AuxMaskHead(nn.Module):
    def __init__(self, input_dim, out_channels=1):
        super().__init__()
        hidden_dim = max(input_dim // 2, 1)
        self.net = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, int(out_channels), kernel_size=1)
        )

    def forward(self, x):
        return self.net(x)


class DenseSemanticHead(nn.Module):
    def __init__(self, input_dim, out_channels):
        super().__init__()
        hidden_dim = max(input_dim // 2, 1)
        self.net = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, int(out_channels), kernel_size=1),
        )

    def forward(self, x):
        return self.net(x)


class SemanticAuxHead(nn.Module):
    def __init__(self, input_dim, num_semantic_tags, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_semantic_tags),
        )

    def _pool(self, x):
        if x.dim() == 3:
            return x.mean(dim=1)
        if x.dim() == 4:
            return F.adaptive_avg_pool2d(x, output_size=1).flatten(1)
        raise ValueError('SemanticAuxHead expects [B, N, D] or [B, D, H, W], got %s' % (tuple(x.shape),))

    def forward(self, x):
        return self.net(self._pool(x))


class RelationAuxiliaryHead(nn.Module):
    def __init__(self, input_dim, num_objects, num_actions, dropout=0.1):
        super().__init__()
        self.num_objects = num_objects
        self.num_actions = num_actions
        self.proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.object_classifier = nn.Linear(input_dim, num_objects)
        self.action_classifier = nn.Linear(input_dim, num_actions)
        self.relation_classifier = nn.Linear(input_dim, num_actions * num_objects)

    def _pool(self, x):
        if x.dim() == 3:
            return x.mean(dim=1)
        if x.dim() == 4:
            return x.mean(dim=(2, 3))
        raise ValueError('RelationAuxiliaryHead expects [B, N, D] or [B, D, H, W], got %s' % (tuple(x.shape),))

    def forward(self, x):
        pooled = self._pool(x)
        hidden = self.proj(pooled)
        relation_logits = self.relation_classifier(hidden)
        relation_logits = relation_logits.view(-1, self.num_actions, self.num_objects)
        return {
            'objects': self.object_classifier(hidden),
            'actions': self.action_classifier(hidden),
            'relations': relation_logits,
        }


def partial_detach_feature(feat, detach_ratio: float):
    if detach_ratio <= 0:
        return feat
    if detach_ratio >= 1:
        return feat.detach()
    return feat.detach() * detach_ratio + feat * (1.0 - detach_ratio)


def reweight_feature_with_mask(feat, mask_logits, alpha: float, spatial_size=None, detach_mask=True):
    if mask_logits is None or alpha <= 0:
        return feat
    if mask_logits.dim() != 4:
        raise ValueError(
            'Feature reweight expects mask logits with shape [B, C, H, W], got %s.'
            % (tuple(mask_logits.shape),)
        )

    if mask_logits.size(1) == 1:
        mask_prob = torch.sigmoid(mask_logits)
    else:
        probs = F.softmax(mask_logits, dim=1)
        mask_prob = 1.0 - probs[:, :1, :, :]
    if detach_mask:
        mask_prob = mask_prob.detach()
    if feat.dim() == 3:
        batch_size, num_tokens, _ = feat.shape
        if mask_prob.size(0) != batch_size:
            raise ValueError(
                'Feature reweight batch mismatch: feat=%s mask=%s.'
                % (tuple(feat.shape), tuple(mask_logits.shape))
            )
        if spatial_size is not None:
            expected_tokens = int(spatial_size[0]) * int(spatial_size[1])
            if num_tokens != expected_tokens:
                raise ValueError(
                    'Feature reweight token count %d does not match spatial size %s.'
                    % (num_tokens, spatial_size)
                )
            if mask_prob.shape[-2:] != spatial_size:
                mask_prob = F.interpolate(mask_prob, size=spatial_size, mode='bilinear', align_corners=False)
        mask_tokens = mask_prob.flatten(2).transpose(1, 2)
        if mask_tokens.size(1) != num_tokens:
            raise ValueError(
                'Feature reweight mask token count %d does not match feat token count %d.'
                % (mask_tokens.size(1), num_tokens)
            )
        return feat * (1.0 + float(alpha) * mask_tokens)

    if feat.dim() == 4:
        batch_size, _, height, width = feat.shape
        if mask_prob.size(0) != batch_size:
            raise ValueError(
                'Feature reweight batch mismatch: feat=%s mask=%s.'
                % (tuple(feat.shape), tuple(mask_logits.shape))
            )
        if mask_prob.shape[-2:] != (height, width):
            mask_prob = F.interpolate(mask_prob, size=(height, width), mode='bilinear', align_corners=False)
        return feat * (1.0 + float(alpha) * mask_prob)

    raise ValueError('Feature reweight expects [B, N, C] or [B, C, H, W], got %s.' % (tuple(feat.shape),))


def semantic_map_to_tokens(semantic_map, embedding, spatial_size, ignore_index=-1):
    if semantic_map is None or embedding is None:
        return None
    if semantic_map.dim() == 4 and semantic_map.size(1) == 1:
        semantic_map = semantic_map[:, 0]
    if semantic_map.dim() != 3:
        raise ValueError('semantic_map_to_tokens expects [B, H, W], got %s.' % (tuple(semantic_map.shape),))
    semantic_map = semantic_map.long()
    valid = semantic_map != int(ignore_index)
    semantic_map = torch.where(valid, semantic_map, torch.zeros_like(semantic_map))
    semantic_map = semantic_map.clamp(0, embedding.num_embeddings - 1)
    if semantic_map.shape[-2:] != spatial_size:
        semantic_map = F.interpolate(
            semantic_map.unsqueeze(1).float(), size=spatial_size, mode='nearest'
        ).squeeze(1).long()
    return embedding(semantic_map).flatten(1, 2)


def semantic_gate_from_map(semantic_map, spatial_size, ignore_index=-1):
    if semantic_map is None:
        return None
    if semantic_map.dim() == 4 and semantic_map.size(1) == 1:
        semantic_map = semantic_map[:, 0]
    gate = (semantic_map != 0) & (semantic_map != int(ignore_index))
    gate = gate.float().unsqueeze(1)
    if gate.shape[-2:] != spatial_size:
        gate = F.interpolate(gate, size=spatial_size, mode='nearest')
    return gate.flatten(2).transpose(1, 2)


class SemanticCrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim, num_semantic_classes, num_heads=8, dropout=0.1,
                 gamma_init=0.1, gamma_max=0.0, ignore_index=-1,
                 norm_mode='legacy_post_norm', use_sparse_change_tokens=False,
                 use_reliability_gate=False, reliability_gate_bias=-1.5,
                 use_global_semantic_token=False, global_token_mode='all_mean',
                 gate_whole_adapter=False, use_visual_consistency_gate=False,
                 use_visual_fallback=False, fusion_warmup_steps=0,
                 detach_reliability_inputs=False, fixed_nonempty_gate=False,
                 fixed_gate_value=1.0, dense_local_access=False):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_semantic_classes = max(1, int(num_semantic_classes))
        self.ignore_index = int(ignore_index)
        self.class_embedding = nn.Embedding(self.num_semantic_classes, self.embed_dim)
        self.prob_projection = nn.Conv2d(self.num_semantic_classes, self.embed_dim, kernel_size=1)
        self.diff_projection = nn.Linear(self.embed_dim * 3, self.embed_dim)
        self.attention = nn.MultiheadAttention(self.embed_dim, int(num_heads), dropout=dropout)
        self.norm = nn.LayerNorm(self.embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.gamma_max = max(0.0, float(gamma_max))
        self.norm_mode = str(norm_mode).lower()
        self.use_sparse_change_tokens = bool(use_sparse_change_tokens)
        self.use_reliability_gate = bool(use_reliability_gate)
        self.use_global_semantic_token = bool(use_global_semantic_token)
        self.global_token_mode = str(global_token_mode).lower()
        self.gate_whole_adapter = bool(gate_whole_adapter)
        self.fixed_nonempty_gate = bool(fixed_nonempty_gate)
        self.fixed_gate_value = float(fixed_gate_value)
        if not math.isfinite(self.fixed_gate_value) or not 0 <= self.fixed_gate_value <= 1:
            raise ValueError('Fixed gate value must be finite and in [0, 1]')
        if self.fixed_gate_value != 1.0 and not self.fixed_nonempty_gate:
            raise ValueError('A constant gate value requires fixed_nonempty_gate')
        self.dense_local_access = bool(dense_local_access)
        if self.dense_local_access and not self.use_sparse_change_tokens:
            raise ValueError('Dense local access requires the RSACA token path')
        if self.fixed_nonempty_gate and not (use_reliability_gate and gate_whole_adapter):
            raise ValueError('Fixed gate requires the whole adapter reliability gate')
        self.detach_reliability_inputs = bool(detach_reliability_inputs)
        self.use_visual_consistency_gate = bool(use_visual_consistency_gate)
        self.use_visual_fallback = bool(use_visual_fallback)
        self.fusion_warmup_steps = max(0, int(fusion_warmup_steps))
        if self.norm_mode not in ('legacy_post_norm', 'context_pre_norm'):
            raise ValueError('Unknown semantic fusion norm mode: %s.' % self.norm_mode)
        if self.global_token_mode not in ('all_mean', 'changed_mean'):
            raise ValueError('Unknown semantic global token mode: %s.' % self.global_token_mode)
        # These parameters are activated only by the V1 adapter switches.
        self.fallback_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim)) if self.use_sparse_change_tokens else None
        if self.use_reliability_gate:
            gate_input_dim = self.embed_dim * 2 + 1
            if self.use_visual_consistency_gate:
                # coverage, confidence quality and visual-semantic agreement
                gate_input_dim += 2
            self.reliability_gate = nn.Sequential(
                nn.Linear(gate_input_dim, self.embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.embed_dim, 1),
            )
            nn.init.constant_(self.reliability_gate[-1].bias, float(reliability_gate_bias))
        else:
            self.reliability_gate = None
        self.a0_grid_group = None
        self.p0_arm = None
        self.p0_diagnostics = False
        self.lsce_arm = None
        self.lsce_diagnostics = False
        self.grid_diagnostics = None
        self.last_attention = None
        self.last_reliability_gate = None
        self.last_change_coverage = None
        self.last_semantic_quality = None

    @staticmethod
    def _infer_spatial_size(num_tokens):
        side = int(math.sqrt(num_tokens))
        if side * side == num_tokens:
            return side, side
        return 1, int(num_tokens)

    def _match_prob_channels(self, sem):
        expected = self.num_semantic_classes
        channels = sem.size(1)
        if channels == expected:
            return sem
        if channels > expected:
            return sem[:, :expected]
        pad = sem.new_zeros(sem.size(0), expected - channels, sem.size(2), sem.size(3))
        return torch.cat([sem, pad], dim=1)

    def _encode_semantic(self, sem, spatial_size):
        if sem is None:
            return None
        if sem.dim() == 4 and sem.size(1) == 1:
            sem = sem[:, 0]
        if sem.dim() == 3:
            # Class-id maps must be resized before embedding; embedding a 256x256
            # map to 512 channels can allocate several GiB during SECOND-CC eval.
            sem = sem.long()
            if sem.shape[-2:] != spatial_size:
                sem = F.interpolate(
                    sem.unsqueeze(1).float(), size=spatial_size, mode='nearest'
                ).squeeze(1).long()
            valid = sem != self.ignore_index
            sem = torch.where(valid, sem, torch.zeros_like(sem))
            sem = sem.clamp(0, self.num_semantic_classes - 1)
            feat = self.class_embedding(sem).permute(0, 3, 1, 2).contiguous()
        elif sem.dim() == 4:
            sem = sem.float()
            if sem.shape[-2:] != spatial_size:
                sem = F.interpolate(sem, size=spatial_size, mode='bilinear', align_corners=False)
            sem = self._match_prob_channels(sem)
            feat = self.prob_projection(sem)
        else:
            raise ValueError('SemanticCrossAttentionFusion expects semantic maps [B,H,W] or [B,C,H,W], got %s.' % (tuple(sem.shape),))
        return feat.flatten(2).transpose(1, 2).contiguous()

    def _class_ids_and_valid(self, sem, spatial_size):
        if sem is None:
            return None, None
        if sem.dim() == 4 and sem.size(1) == 1:
            sem = sem[:, 0]
        elif sem.dim() == 4:
            sem = sem.argmax(dim=1)
        if sem.dim() != 3:
            raise ValueError(
                'Semantic change mask expects [B,H,W] or [B,C,H,W], got %s.'
                % (tuple(sem.shape),)
            )
        sem = sem.long()
        if sem.shape[-2:] != spatial_size:
            sem = F.interpolate(
                sem.unsqueeze(1).float(), size=spatial_size, mode='nearest'
            ).squeeze(1).long()
        valid = sem != self.ignore_index
        sem = torch.where(valid, sem, torch.zeros_like(sem))
        sem = sem.clamp(0, self.num_semantic_classes - 1)
        return sem, valid

    def _change_token_mask(self, sem_before, sem_after, spatial_size, diff_only):
        before_ids, before_valid = self._class_ids_and_valid(sem_before, spatial_size)
        after_ids, after_valid = self._class_ids_and_valid(sem_after, spatial_size)
        if before_ids is None or after_ids is None:
            return None
        valid = before_valid & after_valid
        if diff_only:
            changed = after_ids != 0
        else:
            changed = before_ids != after_ids
        return (valid & changed).flatten(1)

    def _sparse_semantic_context(self, query, sem_diff_feat, change_mask, change_weights=None,
                                 local_valid_mask=None):
        # A learned fallback keeps attention well-defined for no-change images;
        # key_padding_mask excludes every unchanged semantic location.
        batch_size = query.size(0)
        if change_weights is None:
            change_weights = change_mask.float()
        else:
            change_weights = change_weights.float() * change_mask.float()
        fallback = self.fallback_token.expand(batch_size, -1, -1)
        # Confidence scales changed tokens without changing the unchanged-token
        # padding rule. A hard mask alone cannot distinguish a noisy pseudo-mask
        # pixel from a reliable semantic label.
        key_values = [sem_diff_feat * change_weights.unsqueeze(-1)]
        padding_masks = [~change_mask]
        position = None
        if self.dense_local_access:
            # Only local access changes: global/fallback tokens, coverage and
            # gate summaries keep the original RSACA definitions. Unchanged
            # local tokens must retain their values rather than becoming zero.
            local_weights = torch.where(change_mask, change_weights, torch.ones_like(change_weights))
            key_values = [sem_diff_feat * local_weights.unsqueeze(-1)]
            if local_valid_mask is None:
                raise ValueError('Dense local access requires a valid-location mask')
            padding_masks = [~local_valid_mask]
            if self.lsce_arm in ('l3','hp') or self.p0_arm in ('grid_pos', 'rn101_pos'):
                from models.semantic_resnet import coordinates
                position = coordinates(query.device).to(sem_diff_feat.dtype) * local_valid_mask.unsqueeze(-1)
                key_values[0] = key_values[0] + position
        if self.use_global_semantic_token:
            # Preserve context without letting the unchanged background dilute
            # the signal from the semantic locations selected by sparse attention.
            if self.global_token_mode == 'changed_mean':
                weights = change_weights.unsqueeze(-1)
                global_token = (sem_diff_feat * weights).sum(dim=1, keepdim=True)
                global_token = global_token / change_weights.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
            else:
                global_token = sem_diff_feat.mean(dim=1, keepdim=True)
            key_values.append(global_token)
            padding_masks.append(torch.zeros(batch_size, 1, dtype=torch.bool, device=query.device))
        key_values.append(fallback)
        padding_masks.append(torch.zeros(batch_size, 1, dtype=torch.bool, device=query.device))
        key_value = torch.cat(key_values, dim=1)
        padding_mask = torch.cat(padding_masks, dim=1)
        query_t = query.transpose(0, 1).contiguous()
        key_value_t = key_value.transpose(0, 1).contiguous()
        sem_context_t, attn = self.attention(
            query_t, key_value_t, key_value_t,
            key_padding_mask=padding_mask, need_weights=True,
        )
        if (self.p0_arm and self.p0_diagnostics) or (self.lsce_arm and self.lsce_diagnostics):
            from models.semantic_resnet import diagnostics
            diagnostics(self, query, sem_diff_feat, padding_mask, key_value, position, sem_context_t, attn)
        coverage = change_weights.mean(dim=1, keepdim=True)
        semantic_summary = (
            sem_diff_feat * change_weights.unsqueeze(-1)
        ).sum(dim=1) / change_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        quality = change_weights.sum(dim=1, keepdim=True) / change_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        return sem_context_t.transpose(0, 1).contiguous(), attn, coverage, semantic_summary, quality

    def _grid_paths(self, nearest, counts, local_valid, change_mask, detach_ratio):
        from utils.a0_grid_counts import CLASSES

        if (counts is None or counts.ndim != 3 or counts.dtype not in (torch.int32, torch.int64)
                or counts.shape[:2] != nearest.shape[:2] or nearest.size(1) != 196):
            raise ValueError('A0 grid fusion requires aligned 14x14 integer counts')
        classes = CLASSES['levir_mci'] if counts.size(2) == 3 else CLASSES['second_cc']
        after = torch.arange(classes, device=nearest.device)
        if counts.size(2) == 3:
            before = torch.zeros_like(after)
        elif counts.size(2) == 36:
            before = after.repeat_interleave(classes)
            after = after.repeat(classes)
        else:
            raise ValueError('Unexpected semantic count width')
        emb_b, emb_a = self.class_embedding(before), self.class_embedding(after)
        table = self.diff_projection(torch.cat((emb_b, emb_a, (emb_a - emb_b).abs()), dim=-1))
        table = partial_detach_feature(table, detach_ratio)
        valid = counts.sum(dim=-1)
        changed = counts * (before != after).to(counts.dtype)
        by_pair = changed.sum(dim=1)
        total = valid.sum(dim=1, keepdim=True)
        changed_total = by_pair.sum(dim=1, keepdim=True)
        # Projected table already contains one bias per pair. Weights sum to one.
        weights = counts.float() / valid.clamp_min(1).unsqueeze(-1).float()
        area = torch.matmul(weights, table.float()).to(nearest.dtype)
        area = torch.where((valid > 0).unsqueeze(-1), area, nearest)
        area_coverage = changed_total.float() / total.clamp_min(1).float()
        area_summary = torch.matmul(
            by_pair.float() / changed_total.clamp_min(1).float(), table.float()).to(nearest.dtype)
        change_per_cell = changed.sum(dim=-1)
        self.grid_diagnostics = {
            'valid_pixels': total.detach().flatten(),
            'changed_pixels': changed_total.detach().flatten(),
            'nearest_coverage': change_mask.float().mean(dim=1).detach(),
            'raw_coverage': area_coverage.detach().flatten(),
            'left_invalid_cells': ((valid > 0) & ~local_valid).sum(dim=1).detach(),
            'left_invalid_change_pixels': (change_per_cell * ~local_valid).sum(dim=1).detach(),
            'missed_cell_change_pixels': (change_per_cell * ~change_mask).sum(dim=1).detach(),
            'max_pair_cell_share': (changed.float() / valid.clamp_min(1).unsqueeze(-1)).max(dim=1)[0].detach(),
            'nearest_pair_presence': None,
            'original_pair_present': (by_pair > 0).detach(),
            'global_delta_norm': (area.mean(1) - nearest.mean(1)).norm(dim=1).detach(),
        }
        return area, area_coverage, area_summary

    def forward(self, diff_feat, sem_before=None, sem_after=None, spatial_size=None,
                detach_ratio=0.0, semantic_diff=None, semantic_confidence=None,
                global_step=None, grid_counts=None, semantic_pixels=None, subgrid_counts=None):
        input_was_4d = diff_feat.dim() == 4
        if input_was_4d:
            batch_size, channels, height, width = diff_feat.shape
            spatial_size = spatial_size or (height, width)
            query = diff_feat.flatten(2).transpose(1, 2).contiguous()
        elif diff_feat.dim() == 3:
            batch_size, num_tokens, channels = diff_feat.shape
            spatial_size = spatial_size or self._infer_spatial_size(num_tokens)
            query = diff_feat
            height, width = spatial_size
        else:
            raise ValueError('SemanticCrossAttentionFusion expects diff_feat [B,N,D] or [B,D,H,W], got %s.' % (tuple(diff_feat.shape),))
        if channels != self.embed_dim:
            raise ValueError('SemanticCrossAttentionFusion embed dim mismatch: got %d expected %d.' % (channels, self.embed_dim))

        # Some datasets expose only a dense change-semantic map. Treat class 0
        # as the unchanged reference and preserve the same adapter path instead
        # of requiring dataset-specific fusion modules.
        if self.lsce_arm:
            from models.lsce import validate
            if (self.p0_arm or self.a0_grid_group or detach_ratio != .5 or
                    not self.use_sparse_change_tokens or self.lsce_arm!=self.lsce_encoder.arm
                    or (height,width)!=(14,14) or batch_size < (2 if self.training else 1)):
                raise ValueError('LSCE fusion identity')
            validate(self.lsce_dataset,batch_size,query.device,sem_before,sem_after,semantic_diff,
                     semantic_confidence,grid_counts,semantic_pixels,subgrid_counts)
        elif subgrid_counts is not None:
            raise ValueError('LSCE counts on old route')
        diff_only = (sem_before is None or sem_after is None) and semantic_diff is not None
        if diff_only:
            sem_before = torch.zeros_like(semantic_diff)
            sem_after = semantic_diff
        sem_b_feat = self._encode_semantic(sem_before, spatial_size)
        sem_a_feat = self._encode_semantic(sem_after, spatial_size)
        if sem_b_feat is None or sem_a_feat is None:
            if self.a0_grid_group is not None:
                raise ValueError('A0 grid fusion is missing a required semantic map')
            return diff_feat
        sem_diff_feat = torch.cat([sem_b_feat, sem_a_feat, torch.abs(sem_a_feat - sem_b_feat)], dim=-1)
        sem_diff_feat = self.diff_projection(sem_diff_feat)
        sem_diff_feat = partial_detach_feature(sem_diff_feat, float(detach_ratio))
        confidence = None
        if semantic_confidence is not None:
            confidence = semantic_confidence.float()
            if confidence.dim() == 3:
                confidence = confidence.unsqueeze(1)
            if confidence.dim() != 4:
                raise ValueError(
                    'semantic_confidence expects [B,H,W] or [B,1,H,W], got %s.'
                    % (tuple(confidence.shape),)
                )
            confidence = F.interpolate(confidence, size=spatial_size, mode='bilinear', align_corners=False)
            confidence = confidence[:, 0].clamp(0.0, 1.0).flatten(1)
        group = self.a0_grid_group
        if self.p0_arm:
            if group is not None or detach_ratio != 0.5 or not self.use_sparse_change_tokens:
                raise ValueError('Invalid P0 area gate configuration')
            group = 'p0'
        elif self.lsce_arm:
            group = 'lsce'
        # 00 training uses the frozen computation, including dropout and gradients.
        if group == '00' and self.training:
            group = None
        if self.use_sparse_change_tokens:
            change_mask = self._change_token_mask(sem_before, sem_after, spatial_size, diff_only)
            if confidence is None:
                change_weights = change_mask.float()
            else:
                change_weights = confidence * change_mask.float()
            local_valid_mask = None
            if self.dense_local_access:
                _, before_valid = self._class_ids_and_valid(sem_before, spatial_size)
                _, after_valid = self._class_ids_and_valid(sem_after, spatial_size)
                local_valid_mask = (before_valid & after_valid).flatten(1)
            attn_features = sem_diff_feat
            if group is not None:
                if confidence is not None or local_valid_mask is None:
                    raise ValueError('A0 grid requires dense local access and categorical maps without confidence')
                area, area_coverage, area_summary = self._grid_paths(
                    sem_diff_feat, grid_counts, local_valid_mask, change_mask, float(detach_ratio))
                nearest_before, _ = self._class_ids_and_valid(sem_before, spatial_size)
                nearest_after, _ = self._class_ids_and_valid(sem_after, spatial_size)
                pair = nearest_after if diff_only else nearest_before * 6 + nearest_after
                pair_presence = torch.nn.functional.one_hot(
                    pair.flatten(1), num_classes=grid_counts.size(2)).bool()
                self.grid_diagnostics['nearest_pair_presence'] = (
                    pair_presence & change_mask.unsqueeze(-1)).any(dim=1).detach()
                if self.p0_arm in ('rn101', 'rn101_pos'):
                    first = self.p0_encoder(semantic_pixels[:, 0])
                    if diff_only:
                        content = first
                    else:
                        second = self.p0_encoder(semantic_pixels[:, 1])
                        content = self.diff_projection(torch.cat((first, second, (second-first).abs()), dim=-1))
                    attn_features = partial_detach_feature(content, float(detach_ratio))
                    self.grid_diagnostics['cnn_area_global_delta'] = (
                        attn_features.detach().mean(1) - area.detach().mean(1)).norm(dim=1)
                elif self.lsce_arm:
                    self.lsce_encoder.changed = area_coverage.detach() > 0
                    delta = self.lsce_encoder(subgrid_counts, local_valid_mask,
                                             self.grid_diagnostics if self.lsce_diagnostics else None)
                    attn_features = area + partial_detach_feature(delta, .5)
                    self.lsce_area = area.detach()
                    self.lsce_delta = delta.detach()
                elif self.p0_arm or group[0] == '1':
                    attn_features = area
            sem_context, attn, coverage, semantic_summary, semantic_quality = self._sparse_semantic_context(
                query, attn_features, change_mask, change_weights=change_weights,
                local_valid_mask=local_valid_mask)
            if self.lsce_arm or self.p0_arm or (group is not None and group[1] == '1'):
                coverage, semantic_summary = area_coverage, area_summary
            elif group == '10':
                semantic_summary = (sem_diff_feat * change_weights.unsqueeze(-1)).sum(dim=1)
                semantic_summary = semantic_summary / change_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        else:
            query_t = query.transpose(0, 1).contiguous()
            sem_diff_t = sem_diff_feat.transpose(0, 1).contiguous()
            sem_context_t, attn = self.attention(query_t, sem_diff_t, sem_diff_t, need_weights=True)
            sem_context = sem_context_t.transpose(0, 1).contiguous()
            coverage = query.new_ones(batch_size, 1)
            semantic_summary = sem_diff_feat.mean(dim=1)
            semantic_quality = query.new_ones(batch_size, 1)
        self.last_attention = attn
        self.last_change_coverage = coverage.detach()
        self.last_semantic_quality = semantic_quality.detach()
        effective_gamma = self.gamma
        if self.gamma_max > 0:
            effective_gamma = torch.clamp(self.gamma, min=-self.gamma_max, max=self.gamma_max)
        if self.fusion_warmup_steps > 0:
            step = self.fusion_warmup_steps if global_step is None else max(0, int(global_step))
            effective_gamma = effective_gamma * min(1.0, float(step) / float(self.fusion_warmup_steps))
        reliability = query.new_ones(batch_size, 1)
        if self.reliability_gate is not None:
            visual_summary = query.mean(dim=1)
            gate_visual_summary = visual_summary
            gate_semantic_summary = semantic_summary
            if self.detach_reliability_inputs:
                # The gate calibrates an already-computed adapter rather than
                # learning to alter CARD features merely to open itself.
                gate_visual_summary = gate_visual_summary.detach()
                gate_semantic_summary = gate_semantic_summary.detach()
            gate_inputs = [gate_visual_summary, gate_semantic_summary, coverage]
            visual_consistency = query.new_zeros(batch_size, 1)
            if self.use_visual_consistency_gate:
                visual_consistency = F.cosine_similarity(
                    gate_visual_summary, gate_semantic_summary, dim=-1, eps=1e-6
                ).unsqueeze(-1)
                visual_consistency = (visual_consistency + 1.0) * 0.5
                gate_inputs.extend([semantic_quality, visual_consistency])
            semantic_reliability = torch.sigmoid(self.reliability_gate(torch.cat(gate_inputs, dim=-1)))
            if self.use_visual_fallback:
                visual_fallback = torch.sigmoid(
                    gate_visual_summary.mean(dim=-1, keepdim=True)
                )
                # Do not force the adapter off merely because a noisy pseudo-mask
                # missed a change. The visual fallback is deliberately capped.
                reliability = semantic_reliability * semantic_quality + (
                    0.25 * visual_fallback * (1.0 - semantic_quality)
                )
            else:
                # Preserve the legacy sparse-gate contract for existing configs:
                # an empty semantic map disables the adapter unless the explicit
                # visual fallback switch is enabled.
                reliability = semantic_reliability * (coverage > 0).float()
        if self.fixed_nonempty_gate:
            # Keep the C0 module/state layout, but sever learned-gate gradients.
            reliability = self.fixed_gate_value * (coverage > 0).to(query.dtype)
        self.last_reliability_gate = reliability.detach()
        reliability_scale = reliability.view(batch_size, 1, 1)
        if self.gate_whole_adapter:
            if self.norm_mode == 'context_pre_norm':
                adapter = query + self.dropout(effective_gamma * self.norm(sem_context))
            else:
                adapter = self.norm(query + self.dropout(effective_gamma * sem_context))
            fused = query + reliability_scale * (adapter - query)
        else:
            residual = effective_gamma * reliability_scale * sem_context
            if self.norm_mode == 'context_pre_norm':
                # Keep gamma outside LayerNorm so gamma=0 remains a strict identity
                # even after LayerNorm learns a non-zero affine bias.
                fused = query + self.dropout(
                    effective_gamma * reliability_scale * self.norm(sem_context)
                )
            else:
                fused = self.norm(query + self.dropout(residual))
        if group is not None:
            self.grid_diagnostics.update({
                'has': (coverage > 0).detach().flatten(),
                'coverage': coverage.detach().flatten(),
                'summary_norm': semantic_summary.detach().norm(dim=1),
                'gate': reliability.detach().flatten(),
                'gamma': effective_gamma.detach().expand(batch_size),
                'residual_ratio': ((fused - query).detach().flatten(1).norm(dim=1)
                                   / (query.detach().flatten(1).norm(dim=1) + 1e-12)),
                'finite': (torch.isfinite(sem_context.detach()).flatten(1).all(dim=1)
                           & torch.isfinite(attn_features.detach()).flatten(1).all(dim=1)
                           & torch.isfinite(area.detach()).flatten(1).all(dim=1)
                           & torch.isfinite(semantic_summary.detach()).all(dim=1)
                           & torch.isfinite(fused.detach()).flatten(1).all(dim=1)),
            })
        if self.p0_arm:
            if not self.grid_diagnostics['finite'].all() or not torch.isfinite(query).all():
                raise FloatingPointError('Nonfinite fusion tensor')
            self.p0_q = query.detach()
            self.p0_z = fused.detach()
            self.p0_summary = semantic_summary.detach()
        if self.lsce_arm:
            finite = self.grid_diagnostics['finite']
            bypass = (coverage==0).unsqueeze(-1)
            if not torch.stack((finite.all(),torch.isfinite(query).all(),torch.isfinite(reliability).all(),
                                ((query==fused)|~bypass).all())).all():
                raise FloatingPointError('LSCE nonfinite or bypass')
            self.lsce_q = query.detach()
            self.lsce_z = fused.detach()
            self.lsce_summary = semantic_summary.detach()
            if self.lsce_diagnostics:
                def norm(t):
                    return t.detach().flatten(1).norm(dim=1)
                self.grid_diagnostics.update(area_norm=norm(area),delta_norm=norm(delta),
                    total_norm=norm(attn_features),global_delta=norm(delta.mean(1)),
                    query_norm=norm(query),change_norm=norm(fused-query),nonfinite=(~finite).long())
        if input_was_4d:
            return fused.transpose(1, 2).contiguous().view(batch_size, channels, height, width)
        return fused


class CARD(nn.Module):
    def load_state_dict(self,state_dict,*args,**kwargs):
        if not hasattr(self,'lsce_arm') and any('lsce_encoder.' in k for k in state_dict):
            raise ValueError('LSCE state rejected by non-LSCE route')
        return super().load_state_dict(state_dict,*args,**kwargs)


    def __init__(self, cfg, temp=0.07):
        super().__init__()
        self.cfg = cfg
        self.global_step = 0
        self.enable_aux_mask = cfg.model.enable_aux_mask
        self.use_semantic_aux = bool(cfg.train.use_semantic_aux)
        self.use_semantic_detach = bool(getattr(cfg.train, 'use_semantic_detach', False))
        self.use_semantic_partial_detach = bool(getattr(cfg.train, 'use_semantic_partial_detach', False))
        self.semantic_update_visual = bool(getattr(cfg.train, 'semantic_update_visual', True))
        if self.use_semantic_detach and self.use_semantic_partial_detach:
            raise ValueError('use_semantic_detach and use_semantic_partial_detach cannot both be True')
        self.use_relation_aux = bool(cfg.train.use_relation_aux)
        self.use_weak_mask_prior = bool(cfg.train.use_weak_mask_prior)
        self.mask_alpha = cfg.train.mask_alpha
        self.use_feature_reweight = bool(getattr(cfg.train, 'use_feature_reweight', False))
        self.reweight_alpha = float(getattr(cfg.train, 'reweight_alpha', 0.2))
        self.detach_reweight_mask = bool(getattr(cfg.train, 'detach_reweight_mask', True))
        self.semantic_input_mode = str(getattr(cfg.model, 'semantic_input_mode', 'none')).lower()
        self.use_semantic_cross_attention = bool(getattr(cfg.train, 'use_semantic_cross_attention', False)) or self.semantic_input_mode == 'cross_attention'
        self.use_semantic_hard_gate = bool(getattr(cfg.train, 'use_semantic_hard_gate', False)) or self.semantic_input_mode == 'hard_gate'
        if self.use_semantic_hard_gate:
            self.semantic_input_mode = 'hard_gate'
        elif self.use_semantic_cross_attention:
            self.semantic_input_mode = 'cross_attention'
        self.num_mask_classes = int(getattr(cfg.model, 'num_mask_classes', getattr(cfg.data, 'num_mask_classes', 1)) or 1)
        self.num_semantic_classes = int(getattr(cfg.model, 'num_semantic_classes', getattr(cfg.data, 'num_semantic_classes', 0)) or 0)
        self.use_semantic_maps = bool(getattr(cfg.data, 'use_semantic_maps', False)) or self.semantic_input_mode in ('early_fusion', 'cross_attention', 'hard_gate')
        self.semantic_loss_type = str(getattr(cfg.train, 'semantic_loss_type', 'multilabel_bce')).lower()
        self.use_dense_semantic_aux = self.use_semantic_aux and (
            self.use_semantic_maps or self.semantic_loss_type in ('ce', 'cross_entropy', 'ce_dice', 'multiclass_ce', 'dense_ce')
        )
        self.semantic_detach_ratio = float(getattr(cfg.train, 'semantic_detach_ratio', 0.5))
        self.semantic_detach_debug = {}
        self.temp = nn.Parameter(torch.ones([]) * temp)
        self.feat_dim = cfg.model.transformer_encoder.feat_dim
        self.att_dim = cfg.model.transformer_encoder.att_dim
        self.att_head = cfg.model.transformer_encoder.att_head

        self.embed_dim = cfg.model.transformer_encoder.emb_dim

        self.img = nn.Sequential(
            nn.Conv2d(self.feat_dim, self.att_dim, kernel_size=1, padding=0),
        )

        self.positions = nn.Parameter(torch.randn(14 ** 2+1, self.att_dim))

        self.encoder = CrossTransformer(self.att_dim, self.att_head)
        self.bef_cls_token = nn.Parameter(torch.randn(1, 1, self.att_dim))
        self.aft_cls_token = nn.Parameter(torch.randn(1, 1, self.att_dim))
        self.common_proj = nn.Linear(self.att_dim, self.att_dim)

        self.bef_diff = nn.Linear(self.att_dim, self.att_dim)

        self.aft_diff = nn.Linear(self.att_dim, self.att_dim)

        self.common_trans = nn.Sequential(
            nn.Linear(self.att_dim * 2, self.embed_dim),
            nn.Dropout(0.1),
            nn.ReLU()
        )
        self.diff_trans = nn.Sequential(
            nn.Linear(self.att_dim * 2, self.embed_dim),
            nn.Dropout(0.1),
            nn.ReLU()
        )

        self.diff_trans2 = nn.Sequential(
            nn.Linear(self.att_dim * 2, self.embed_dim),
            nn.Dropout(0.1),
            nn.ReLU()
        )

        self.num_hidden_layers = cfg.model.transformer_encoder.att_layer

        self.transformer = CrossTransformer(self.att_dim, self.att_head)

        self.fc = nn.Sequential(
            nn.Linear(self.att_dim * 2, self.embed_dim),
            nn.Dropout(0.1),
            nn.ReLU()
        )
        mask_head_channels = self.num_mask_classes if self.num_mask_classes > 1 else 1
        self.aux_mask_head = AuxMaskHead(self.embed_dim, mask_head_channels) if (
            self.enable_aux_mask or self.use_weak_mask_prior or self.use_feature_reweight
        ) else None
        self.semantic_tags = []
        self.num_semantic_tags = 0
        self.semantic_head = None
        self.semantic_dense_head = None
        self.semantic_embedding = None
        self.semantic_cross = None
        self.semantic_cross_fusion = None
        if self.use_semantic_maps and self.num_semantic_classes > 0:
            self.semantic_embedding = nn.Embedding(self.num_semantic_classes, self.embed_dim)
            if self.use_semantic_cross_attention:
                self.semantic_cross_fusion = SemanticCrossAttentionFusion(
                    self.embed_dim,
                    self.num_semantic_classes,
                    num_heads=int(getattr(cfg.model, 'semantic_fusion_heads', self.att_head)),
                    dropout=float(getattr(cfg.model, 'semantic_fusion_dropout', 0.1)),
                    gamma_init=float(getattr(cfg.model, 'semantic_fusion_gamma_init', 0.1)),
                    gamma_max=float(getattr(cfg.model, 'semantic_fusion_gamma_max', 0.0)),
                    ignore_index=int(getattr(cfg.train, 'semantic_ignore_index', -1)),
                    norm_mode=str(getattr(cfg.model, 'semantic_fusion_norm_mode', 'legacy_post_norm')),
                    use_sparse_change_tokens=bool(
                        getattr(cfg.model, 'semantic_fusion_sparse_change_tokens', False)
                    ),
                    use_reliability_gate=bool(
                        getattr(cfg.model, 'semantic_fusion_reliability_gate', False)
                    ),
                    reliability_gate_bias=float(
                        getattr(cfg.model, 'semantic_fusion_reliability_gate_bias', -1.5)
                    ),
                    use_global_semantic_token=bool(
                        getattr(cfg.model, 'semantic_fusion_global_token', False)
                    ),
                    global_token_mode=str(
                        getattr(cfg.model, 'semantic_fusion_global_token_mode', 'all_mean')
                    ),
                    gate_whole_adapter=bool(
                        getattr(cfg.model, 'semantic_fusion_gate_whole_adapter', False)
                    ),
                    fixed_nonempty_gate=bool(
                        getattr(cfg.model, 'semantic_fusion_fixed_nonempty_gate', False)
                    ),
                    fixed_gate_value=float(getattr(cfg.model, 'semantic_fusion_fixed_gate_value', 1.0)),
                    dense_local_access=bool(getattr(cfg.model, 'semantic_fusion_dense_local_access', False)),
                    detach_reliability_inputs=bool(
                        getattr(cfg.model, 'semantic_fusion_detach_reliability_inputs', False)
                    ),
                    use_visual_consistency_gate=bool(
                        getattr(cfg.model, 'semantic_fusion_visual_consistency_gate', False)
                    ),
                    use_visual_fallback=bool(
                        getattr(cfg.model, 'semantic_fusion_visual_fallback', False)
                    ),
                    fusion_warmup_steps=int(
                        getattr(cfg.model, 'semantic_fusion_warmup_steps', 0)
                    ),
                )
        if self.semantic_cross_fusion is not None:
            self.semantic_cross_fusion.a0_grid_group = getattr(cfg.train, 'a0_grid_group', None)

        if self.use_semantic_aux:
            if self.use_dense_semantic_aux:
                out_classes = max(1, self.num_semantic_classes)
                self.semantic_dense_head = DenseSemanticHead(self.embed_dim, out_classes)
            else:
                self.semantic_tags = read_semantic_tags(cfg.train.semantic_tag_file)
                self.num_semantic_tags = len(self.semantic_tags)
                self.semantic_head = SemanticAuxHead(
                    self.embed_dim,
                    self.num_semantic_tags,
                    dropout=cfg.train.semantic_aux_dropout,
                )
        self.relation_aux_head = None
        if self.use_relation_aux:
            self.relation_aux_head = RelationAuxiliaryHead(
                self.embed_dim,
                len(OBJECT_VOCAB),
                len(ACTION_VOCAB),
                dropout=cfg.train.relation_aux_dropout,
            )

        self._reset_parameters()

    def set_global_step(self, global_step):
        self.global_step = max(0, int(global_step))

    def _reset_parameters(self):
        """Initiate parameters in the transformer model."""
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)

    def pairwise_distances(self, x):
        # x should be two dimensional
        instances_norm = torch.sum(x ** 2, -1).reshape((-1, 1))
        return -2 * torch.mm(x, x.t()) + instances_norm + instances_norm.t()

    def GaussianKernelMatrix(self, x, sigma=1):
        pairwise_distances_ = self.pairwise_distances(x)
        return torch.exp(-pairwise_distances_ / sigma)

    def forward(self, input_1, input_2, semantic_before=None, semantic_after=None,
                semantic_diff=None, semantic_confidence=None, grid_counts=None, semantic_pixels=None, subgrid_counts=None):
        self.semantic_detach_debug = {}
        p0 = getattr(self, 'p0_arm', None)
        lsce = getattr(self,'lsce_arm',None)
        if lsce:
            from models.lsce import validate
            if lsce=='hp':
                from utils.hp_protocol import guard
                lease=guard(self.cfg)
                if self.training and lease['op'] not in ('trial','formal','cpu'):
                    raise ValueError('HP eval only')
            if (p0 or self.cfg.train.protocol_id!=('a0_lsce_hp_r2_v1' if lsce=='hp' else 'a0_lsce_20261216_v2_1')
                    or lsce!=self.cfg.train.lsce_arm or self.lsce_dataset!=self.cfg.data.dataset
                    or self.semantic_cross_fusion.lsce_arm!=lsce or not self.use_semantic_cross_attention
                    or input_1.size(0)<(2 if self.training else 1) or not torch.isfinite(self.temp)):
                raise ValueError('LSCE batch or model identity')
            validate(self.lsce_dataset,input_1.size(0),self.temp.device,semantic_before,semantic_after,
                     semantic_diff,semantic_confidence,grid_counts,semantic_pixels,subgrid_counts,(input_1,input_2))
            previous=self.temp.detach().clone()
        elif subgrid_counts is not None or getattr(self.cfg.train,'protocol_id',None) in ('a0_lsce_20261216_v2_1','a0_lsce_hp_r2_v1'):
            raise ValueError('LSCE model not initialized')
        elif p0:
            from models.semantic_resnet import validate_inputs
            if input_1.size(0) < (2 if self.training else 1):
                raise ValueError('Invalid P0 batch size')
            validate_inputs(p0, self.p0_dataset, input_1, input_2, semantic_before, semantic_after,
                            semantic_diff, semantic_confidence, grid_counts, semantic_pixels)
            if not torch.isfinite(self.temp):
                raise FloatingPointError('Nonfinite temperature')
            previous = self.temp.detach().clone()
        elif semantic_pixels is not None or getattr(self.cfg.train, 'protocol_id', None) == 'a0_p0_resnet101_pos_20261215':
            raise ValueError('P0 model has not been initialized')
        with torch.no_grad():
            self.temp.clamp_(0.001, 0.5)
        if lsce:
            self.lsce_temp = (previous,self.temp.detach().clone())
        if p0:
            self.p0_temp = (previous, self.temp.detach().clone())
        batch_size, C, H, W = input_1.size()

        input_1 = self.img(input_1)  # (128,196, 512)
        input_2 = self.img(input_2)

        input_1 = input_1.view(batch_size, self.att_dim, -1).permute(2, 0, 1) # (L, B, D)
        input_2 = input_2.view(batch_size, self.att_dim, -1).permute(2, 0, 1)

        bef_cls_token = self.bef_cls_token.repeat(1, batch_size, 1)
        aft_cls_token = self.aft_cls_token.repeat(1, batch_size, 1)

        input_1 = torch.cat([bef_cls_token, input_1], 0)
        input_2 = torch.cat([aft_cls_token, input_2], 0)

        positions = self.positions.unsqueeze(1).repeat(1, batch_size, 1)

        input_1 = input_1 + positions  # (batch, att_dim, h, w)
        input_2 = input_2 + positions

        input_1, _ = self.encoder(input_1, input_1)
        input_2, _ = self.encoder(input_2, input_2)

        ########################################
        ### common context feature decoupling and consistency constraint
        bef_common = self.common_proj(input_1[0, :, :])
        aft_common = self.common_proj(input_2[0, :, :])
        bef_cls_feat = F.normalize(bef_common, dim=-1)
        aft_cls_feat = F.normalize(aft_common, dim=-1)

        sim_b2a = bef_cls_feat @ aft_cls_feat.t() / self.temp
        sim_a2b = aft_cls_feat @ bef_cls_feat.t() / self.temp

        sim_targets = torch.zeros_like(sim_b2a)
        sim_targets[:, :] = torch.eye(batch_size, device=sim_targets.device)

        loss_b2a = -torch.sum(F.log_softmax(sim_b2a, dim=1) * sim_targets, dim=1).mean()
        loss_a2b = -torch.sum(F.log_softmax(sim_a2b, dim=1) * sim_targets, dim=1).mean()
        loss_con = (loss_b2a + loss_a2b) / 2
        ##################################################

        ##################################################
        ### difference context feature decoupling and independence constraint
        bef_diff = self.bef_diff(input_1[0, :, :])
        aft_diff = self.aft_diff(input_2[0, :, :])

        bef_diff_norm = F.normalize(bef_diff, dim=-1)
        aft_diff_norm = F.normalize(aft_diff, dim=-1)

        # HISC
        s_x = 1
        s_y = 1
        m, _, = bef_diff_norm.shape  # batch size
        if p0 or lsce:
            self.loss_ind_applicable = m > 1
        if (p0 or lsce) and m == 1:
            loss_ind = loss_con.new_zeros(())
        else:
            K = self.GaussianKernelMatrix(bef_diff_norm, s_x)
            L = self.GaussianKernelMatrix(aft_diff_norm, s_y)
            hsic_center = torch.eye(m, device=bef_diff_norm.device) - 1.0 / m * torch.ones((m, m), device=bef_diff_norm.device)
            loss_ind = torch.trace(torch.mm(L, torch.mm(hsic_center, torch.mm(K, hsic_center)))) / ((m - 1) ** 2)
        if (p0 or lsce) and not torch.isfinite(torch.stack((loss_con, loss_ind))).all():
            raise FloatingPointError('Nonfinite auxiliary loss')
        ################

        input_1_common = torch.cat([bef_common.unsqueeze(0).expand_as(input_1[1:, :, :]), input_1[1:, :, :]], dim=-1)
        input_1_common = self.common_trans(input_1_common)
        input_2_common = torch.cat([aft_common.unsqueeze(0).expand_as(input_2[1:, :, :]), input_2[1:, :, :]], dim=-1)
        input_2_common = self.common_trans(input_2_common)
        input_pre1 = input_1[1:, :, :]
        input_pre2 = input_2[1:, :, :]

        input_1_common, att1 = self.transformer(input_1_common, input_2_common)
        input_2_common, att2 = self.transformer(input_2_common, input_1_common)

        input_1_diff = input_pre1 - input_1_common

        input_1_diff = torch.cat([bef_diff.unsqueeze(0).expand_as(input_1[1:, :, :]), input_1_diff[:, :, :]], dim=-1)
        input_1_diff = self.diff_trans(input_1_diff)
        input_2_diff = input_pre2 - input_2_common
        input_2_diff = torch.cat([aft_diff.unsqueeze(0).expand_as(input_2[1:, :, :]), input_2_diff[:, :, :]], dim=-1)
        input_2_diff = self.diff_trans2(input_2_diff)
        input_1_diff = input_1_diff.permute(1, 0, 2)
        input_2_diff = input_2_diff.permute(1, 0, 2)

        output = torch.cat([input_1_diff, input_2_diff], -1)
        output = self.fc(output)
        mask_pred = None
        semantic_logits = None
        relation_aux_logits = None
        aux_feat = output.permute(0, 2, 1).contiguous().view(batch_size, self.embed_dim, H, W)
        if self.aux_mask_head is not None:
            mask_pred = self.aux_mask_head(aux_feat)
        if self.use_weak_mask_prior:
            if mask_pred is None:
                raise ValueError('Weak mask prior requires an auxiliary mask prediction.')
            if mask_pred.size(1) == 1:
                mask_tokens = torch.sigmoid(mask_pred).flatten(2).transpose(1, 2)
            else:
                mask_tokens = (1.0 - F.softmax(mask_pred, dim=1)[:, :1]).flatten(2).transpose(1, 2)
            output = output * (1.0 + self.mask_alpha * mask_tokens)
        diff_features = output

        semantic_tokens = semantic_map_to_tokens(
            semantic_diff,
            self.semantic_embedding,
            (H, W),
            ignore_index=getattr(self.cfg.train, 'semantic_ignore_index', -1) if hasattr(self, 'cfg') else -1,
        ) if self.semantic_embedding is not None else None

        caption_input = diff_features
        if semantic_tokens is not None and self.semantic_input_mode == 'early_fusion':
            caption_input = caption_input + semantic_tokens
        elif self.use_semantic_cross_attention and self.semantic_cross_fusion is not None:
            detach_ratio = self.semantic_detach_ratio if self.use_semantic_partial_detach else 0.0
            caption_input = self.semantic_cross_fusion(
                caption_input,
                semantic_before,
                semantic_after,
                semantic_diff=semantic_diff,
                semantic_confidence=semantic_confidence,
                spatial_size=(H, W),
                detach_ratio=detach_ratio,
                global_step=self.global_step,
                grid_counts=grid_counts, semantic_pixels=semantic_pixels, subgrid_counts=subgrid_counts,
            )
        elif self.use_semantic_hard_gate or self.semantic_input_mode == 'hard_gate':
            gate_tokens = semantic_gate_from_map(semantic_diff, (H, W))
            if gate_tokens is not None:
                caption_input = caption_input * (1.0 + self.reweight_alpha * gate_tokens)

        if self.use_feature_reweight:
            caption_input = reweight_feature_with_mask(
                caption_input,
                mask_pred,
                self.reweight_alpha,
                spatial_size=(H, W),
                detach_mask=self.detach_reweight_mask,
            )
        if self.use_semantic_aux:
            if self.use_semantic_detach:
                semantic_input = diff_features.detach()
            elif self.use_semantic_partial_detach:
                semantic_input = partial_detach_feature(diff_features, self.semantic_detach_ratio)
            elif not self.semantic_update_visual:
                semantic_input = diff_features.detach()
            else:
                semantic_input = diff_features
            if self.semantic_dense_head is not None:
                semantic_feat = semantic_input.permute(0, 2, 1).contiguous().view(batch_size, self.embed_dim, H, W)
                semantic_logits = self.semantic_dense_head(semantic_feat)
            elif self.semantic_head is not None:
                semantic_logits = self.semantic_head(semantic_input)
            self.semantic_detach_debug = {
                'semantic_input_requires_grad': float(semantic_input.requires_grad),
                'diff_features_requires_grad': float(diff_features.requires_grad),
                'caption_input_requires_grad': float(caption_input.requires_grad),
                'semantic_logits_requires_grad': float(semantic_logits.requires_grad) if semantic_logits is not None else 0.0,
                'semantic_branch_depends_on_decoder': 0.0,
                'semantic_detach_ratio': self.semantic_detach_ratio if self.use_semantic_partial_detach else 0.0,
                'feature_reweight_enabled': float(self.use_feature_reweight),
                'semantic_cross_attention_enabled': float(self.use_semantic_cross_attention),
                'semantic_hard_gate_enabled': float(self.use_semantic_hard_gate),
                'semantic_input_mode_%s' % self.semantic_input_mode: 1.0,
            }
        if self.use_relation_aux:
            relation_aux_logits = self.relation_aux_head(caption_input)

        if self.use_relation_aux:
            return caption_input, loss_con, loss_ind, att1, att2, mask_pred, semantic_logits, relation_aux_logits
        if self.use_semantic_aux:
            return caption_input, loss_con, loss_ind, att1, att2, mask_pred, semantic_logits
        return caption_input, loss_con, loss_ind, att1, att2, mask_pred


class AddSpatialInfo(nn.Module):

    def _create_coord(self, img_feat):
        batch_size, _, h, w = img_feat.size()
        coord_map = img_feat.new_zeros(2, h, w)
        for i in range(h):
            for j in range(w):
                coord_map[0][i][j] = (j * 2.0 / w) - 1
                coord_map[1][i][j] = (i * 2.0 / h) - 1
        sequence = [coord_map] * batch_size
        coord_map_in_batch = torch.stack(sequence)
        return coord_map_in_batch

    def forward(self, img_feat):
        coord_map = self._create_coord(img_feat)
        img_feat_aug = torch.cat([img_feat, coord_map], dim=1)
        return img_feat_aug

