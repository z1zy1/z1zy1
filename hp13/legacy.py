"""Private TRAIN-only compatibility computation. No legacy runner or file access."""
from types import MethodType
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F
from models.CARD import CARD, SemanticCrossAttentionFusion, partial_detach_feature
from models.transformer_decoder import DynamicSpeaker
from .design import require
from .model import config, isolated, construction_streams, construction_receipt
from .protocol import Permit


@contextmanager
def observe_attention(attention, log):
    """Torch 1.8 pre-hooks cannot observe keyword arguments. Forward them intact."""
    original = attention.forward
    local = 'forward' in vars(attention)
    def call(*args,**kwargs):
        require('pad' not in log and len(args)>=3 and args[1] is args[2]
                and 'key_padding_mask' in kwargs, 'old attention arguments')
        log['memory'] = args[1].detach().transpose(0,1).contiguous()
        log['pad'] = kwargs['key_padding_mask'].detach().clone()
        return original(*args,**kwargs)
    attention.forward = call
    try:
        yield
    finally:
        if local:
            attention.forward = original
        else:
            del attention.forward


@contextmanager
def observe_masks(fusion, log):
    """Capture both masks at the original context boundary without replacing the math."""
    original = fusion._sparse_semantic_context
    local = '_sparse_semantic_context' in vars(fusion)
    def call(*args,**kwargs):
        require('changed' not in log and len(args)>=3 and 'local_valid_mask' in kwargs,
                'old semantic arguments')
        log['changed'] = args[2].detach().clone()
        log['valid'] = kwargs['local_valid_mask'].detach().clone()
        return original(*args,**kwargs)
    fusion._sparse_semantic_context = call
    try:
        yield
    finally:
        if local:
            fusion._sparse_semantic_context = original
        else:
            del fusion._sparse_semantic_context


class LegacyDetector(CARD):
    def forward(self, before, after, semantic):
        self.lease.reference(self.key,self.global_step)
        require(self.training and len(before)>1 and (semantic['ids']>=0).all(), 'TRAIN only')
        f = self.semantic_cross_fusion
        slots = semantic['ids']
        # Observe the values actually supplied to the original operators.
        log = {}
        def query(_,args):
            log['Q'] = args[0].detach()
        def lookup(_,args):
            if args[0].ndim==3:
                name = 'pre' if 'pre' not in log else 'post'
                require(name not in log, 'extra old lookup')
                log[name] = args[0].detach().flatten(1)
        def gate(_,args):
            log['summary'] = args[0][:,512:1024].detach().contiguous()
        def projected(_,args,y):
            if y.ndim==3:
                log['T'] = y.detach()
        hooks = [f.register_forward_pre_hook(query),f.class_embedding.register_forward_pre_hook(lookup),
                 f.reliability_gate.register_forward_pre_hook(gate),
                 f.diff_projection.register_forward_hook(projected)]
        try:
            with observe_attention(f.attention,log), observe_masks(f,log):
                if self.key.ds == 'C':
                    z,con,ind = super().forward(before,after,semantic_diff=slots*6)[:3]
                    self.loss_ind_applicable = True
                else:
                    z,con,ind = s_forward(self,before,after,slots//7,slots%7,slots%7,
                                          None,semantic['coarse'],None,semantic['fine'])
        finally:
            for hook in hooks:
                hook.remove()
        # Full-valid inputs only. Derive native codes from actual lookups.
        near = 7*log['pre']+log['post'] if self.key.ds=='S' else log['post']//6
        log.update(near=near,
                   rho=f.last_change_coverage,gate=f.last_reliability_gate,Z=z.detach())
        if self.key.ds=='S':
            log.update(B=f.lsce_area,R=f.lsce_delta,D=f.grid_diagnostics['changed_pixels'][:,None],
                       X=f.lsce_encoder.observed,position=f.observed_position)
        else:
            log.update(position=torch.zeros_like(z),D=log['changed'].sum(1,keepdim=True))
        self.probe = log
        return z,con,ind


class Reference(nn.Module):
    """Independent control construction, scoped to an issued old-path lease."""
    def __init__(self, key, lease):
        super().__init__()
        require(type(lease) is Permit and lease.key==key and lease.purpose=='compat'
                and lease.route=='old' and key.group in ('S-Full','C-NN'), 'legacy access')
        self.key = key
        before = construction_streams()
        seed = key.seed
        with isolated(seed+1001):
            public = CARD(config(key,public=True)).state_dict()
        with isolated(seed+3001):
            template = CARD(config(key,template=True)).state_dict()
        with isolated(seed+4001):
            d = LegacyDetector(config(key))
        self.detector = d
        state = d.state_dict()
        for name in state:
            state[name] = (public[name] if name in public else template[name]).clone()
        d.load_state_dict(state,strict=True)
        with isolated(seed+2001):
            speaker = DynamicSpeaker(config(key))
        with isolated(seed+5001):
            self.speaker = DynamicSpeaker(config(key))
        self.speaker.load_state_dict(speaker.state_dict(),strict=True)
        d.key,d.lease = key,lease
        if key.ds=='S':
            f = d.semantic_cross_fusion
            for method in ('forward','_change_token_mask','_encode_semantic','_grid_paths','_sparse_semantic_context'):
                setattr(f,method,MethodType(getattr(S15Fusion,method),f))
            f.p0_arm = f.a0_grid_group = None
            f.lsce_diagnostics = f.p0_diagnostics = False
            f.lsce_dataset = d.lsce_dataset = 'second_cc'
            f.lsce_arm = d.lsce_arm = 'hp'
            with isolated(seed+7000):
                enc = Encoder(49,'hp')
                with isolated(seed+7001),torch.no_grad():
                    w = nn.init.xavier_uniform_(enc.stem.weight)
                    w.copy_(mapping(w))
                for i,block in enumerate(enc.blocks):
                    with isolated(seed+7002+i):
                        nn.init.xavier_uniform_(block.conv.weight)
                nn.init.zeros_(enc.out.weight)
            f.lsce_encoder = enc
        self.construction_rng = construction_receipt(before)


def mapping(w):
    p,x,y,xy=w.double().reshape(64,4,-1).unbind(1)
    return torch.stack(((p-x-y+xy)/2,(p+x-y-xy)/2,(p-x+y-xy)/2,(p+x+y+xy)/2),1).float().view_as(w)


def coordinates(device):
    axis = torch.arange(14, device=device, dtype=torch.float32) + 0.5
    j = torch.arange(128, device=device, dtype=torch.float32)
    phase = axis[:, None] * torch.pow(10000., -j / 128.)
    vector = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(14, 256)
    return 0.1 * torch.cat((vector.repeat_interleave(14, dim=0), vector.repeat(14, 1)), dim=1)


ARMS = ('h','l1','l2','l3')
WIDTH = {'second_cc':49}
HAAR = ((1,1,1,1),(-1,1,-1,1),(-1,-1,1,1),(1,-1,-1,1))
AXIS = tuple((i+1)*256//28-i*256//28 for i in range(28))
CAP = tuple(i*j for i in AXIS for j in AXIS)


def validate(ds, n, device, a, b, diff, confidence, coarse, pixels, fine, features=()):
    def check(t, shape, dtype):
        if not torch.is_tensor(t) or t.shape != (n,)+shape or t.dtype != dtype or t.device != device:
            raise ValueError('LSCE expected %s %s on %s' % ((n,)+shape,dtype,device))
    if ds not in WIDTH or confidence is not None or pixels is not None or n<1:
        raise ValueError('LSCE interface')
    flags=[]
    for x in features:
        check(x,(1024,14,14),torch.float32)
        flags.append(torch.isfinite(x).all())
    check(diff,(256,256),torch.long)
    if ds=='second_cc':
        for t in (a,b):
            check(t,(256,256),torch.long)
            flags.append(((t>=-1)&(t<7)).all())
        flags.extend([((a==-1)==(b==-1)).all(),((a==0)==(b==0)).all()])
        expected=b
        flags.append((diff==expected).all())
    else:
        if a is not None or b is not None:
            raise ValueError('MCI accepts only diff')
        flags.append(((diff>=-1)&(diff<3)).all())
    check(coarse,(196,WIDTH[ds]),torch.int32)
    check(fine,(784,WIDTH[ds]),torch.int32)
    slots=torch.arange(49,device=device)
    flags.append((fine[:,:,((slots//7==0)^(slots%7==0))]==0).all())
    flags.extend([(coarse>=0).all(),(fine>=0).all(),
                  (fine.sum(2)<=fine.new_tensor(CAP)).all(),
                  (quadrants(fine).sum(2)==coarse).all(),
                  (coarse.sum((1,2))==(diff>=0).sum((1,2))).all()])
    if not torch.stack(flags).all():
        raise ValueError('LSCE invalid features, maps, counts or capacity')


def quadrants(fine):
    b,_,k=fine.shape
    return fine.reshape(b,14,2,14,2,k).permute(0,1,3,2,4,5).contiguous().view(b,196,4,k)


def encode(cells,arm):
    if arm not in ARMS+('hp',):
        raise ValueError(arm)
    c=cells.long()
    totals=c.sum(-2,keepdim=True)
    n=c.sum(-1,keepdim=True)
    N=n.sum(-2,keepdim=True)
    denom=N.clamp_min(1).float()
    if arm in ('h','hp'):
        return (2*c.float()/denom).flatten(-2)
    raise ValueError(arm)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64,eps=1e-5)
        self.conv=nn.Conv2d(64,64,3,padding=1,bias=False)

    def forward(self,x,m):
        h=self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)
        return (x+self.conv((F.silu(h)*m).contiguous()))*m


class Encoder(nn.Module):
    def __init__(self,k,arm):
        super().__init__()
        self.arm=arm
        self.stem=nn.Conv2d(k*4,64,1,bias=False)
        self.blocks=nn.ModuleList([Block(),Block()])
        self.out=nn.Conv2d(64,512,1,bias=False)

    def layers(self,x,mask):
        m=mask.view(-1,1,14,14)
        h=self.stem(x.transpose(1,2).contiguous().view(x.size(0),-1,14,14))*m
        yield h
        for block in self.blocks:
            h=block(h,m)
            yield h
        yield (self.out(h)*m).flatten(2).transpose(1,2).contiguous()

    def forward(self,fine,near,diag=None):
        cells=quadrants(fine)
        sizes=cells.sum(-1)
        area=sizes.sum(-1)>0
        if near.dtype!=torch.bool or near.shape!=area.shape or (near & ~area).any():
            raise ValueError('nearest outside area')
        m=near & area
        x=encode(cells,self.arm)
        self.observed = x.detach()
        return tuple(self.layers(x,m))[-1]


class S15Fusion(SemanticCrossAttentionFusion):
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
            sem = sem  # validated before lookup
            if valid.all():
                feat = self.class_embedding(sem)
            else:
                feat = self.class_embedding.weight.new_zeros(*sem.shape,self.embed_dim)
                feat[valid] = self.class_embedding(sem[valid])
            feat = feat.permute(0, 3, 1, 2).contiguous()
        elif sem.dim() == 4:
            sem = sem.float()
            if sem.shape[-2:] != spatial_size:
                sem = F.interpolate(sem, size=spatial_size, mode='bilinear', align_corners=False)
            sem = self._match_prob_channels(sem)
            feat = self.prob_projection(sem)
        else:
            raise ValueError('SemanticCrossAttentionFusion expects semantic maps [B,H,W] or [B,C,H,W], got %s.' % (tuple(sem.shape),))
        return feat.flatten(2).transpose(1, 2).contiguous()

    def _change_token_mask(self, sem_before, sem_after, spatial_size, diff_only):
        before_ids, before_valid = self._class_ids_and_valid(sem_before, spatial_size)
        after_ids, after_valid = self._class_ids_and_valid(sem_after, spatial_size)
        if before_ids is None or after_ids is None:
            return None
        valid = before_valid & after_valid
        if diff_only:
            changed = after_ids != 0
        else:
            changed = (before_ids>0) & (after_ids>0)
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
        self.observed_position = position.detach()
        coverage = change_weights.mean(dim=1, keepdim=True)
        semantic_summary = (
            sem_diff_feat * change_weights.unsqueeze(-1)
        ).sum(dim=1) / change_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        quality = change_weights.sum(dim=1, keepdim=True) / change_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        return sem_context_t.transpose(0, 1).contiguous(), attn, coverage, semantic_summary, quality

    def _grid_paths(self, nearest, counts, local_valid, change_mask, detach_ratio):
        CLASSES={'second_cc':7}

        if (counts is None or counts.ndim != 3 or counts.dtype not in (torch.int32, torch.int64)
                or counts.shape[:2] != nearest.shape[:2] or nearest.size(1) != 196):
            raise ValueError('A0 grid fusion requires aligned 14x14 integer counts')
        classes = CLASSES['levir_mci'] if counts.size(2) == 3 else CLASSES['second_cc']
        after = torch.arange(classes, device=nearest.device)
        if counts.size(2) == 3:
            before = torch.zeros_like(after)
        elif counts.size(2) == 49:
            before = after.repeat_interleave(classes)
            after = after.repeat(classes)
        else:
            raise ValueError('Unexpected semantic count width')
        emb_b, emb_a = self.class_embedding(before), self.class_embedding(after)
        table = self.diff_projection(torch.cat((emb_b, emb_a, (emb_a - emb_b).abs()), dim=-1))
        table = partial_detach_feature(table, detach_ratio)
        valid = counts.sum(dim=-1)
        changed = counts * ((before>0) & (after>0)).to(counts.dtype)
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

        if self.lsce_arm:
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
        if self.lsce_arm:
            group = 'lsce'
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
                if self.lsce_arm:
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
        return fused


def s_forward(self, input_1, input_2, semantic_before=None, semantic_after=None,
            semantic_diff=None, semantic_confidence=None, grid_counts=None, semantic_pixels=None, subgrid_counts=None):
    self.semantic_detach_debug = {}
    p0 = getattr(self, 'p0_arm', None)
    lsce = getattr(self,'lsce_arm',None)
    if lsce != 'hp' or self.key.group != 'S-Full' or self.semantic_cross_fusion.lsce_arm != lsce:
        raise ValueError('reference identity')
    if lsce:
        validate(self.lsce_dataset,input_1.size(0),self.temp.device,semantic_before,semantic_after,
                 semantic_diff,semantic_confidence,grid_counts,semantic_pixels,subgrid_counts,(input_1,input_2))
        previous=self.temp.detach().clone()
    with torch.no_grad():
        self.temp.clamp_(0.001, 0.5)
    if lsce:
        self.lsce_temp = (previous,self.temp.detach().clone())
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
    caption_input = output
    if self.use_semantic_cross_attention and self.semantic_cross_fusion is not None:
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
    return caption_input,loss_con,loss_ind
