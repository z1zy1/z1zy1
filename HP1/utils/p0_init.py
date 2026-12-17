"""P0 post-template initialization, disjoint manifests, strict reload and probes."""
import hashlib
import torch
from torch import nn

from models.semantic_resnet import SemanticResNet, CNN, SOURCE_SHA, check_state

ARMS = ('grid', 'grid_pos') + CNN
EXTRA = 'detector.semantic_cross_fusion.p0_encoder.'


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def named(detector, speaker):
    return {name + '.' + k: p for name, module in [('detector', detector), ('speaker', speaker)]
            for k, p in module.named_parameters()}


def manifest(module, prefix):
    params = dict(module.named_parameters())
    return {prefix+k: dict(shape=list(v.shape), dtype=str(v.dtype),
                           requires_grad=k in params and params[k].requires_grad,
                           buffer=k not in params, sha256=digest(v))
            for k, v in module.state_dict().items()}


def verify_live(detector, speaker, registration):
    live = manifest(detector, 'detector.')
    live.update(manifest(speaker, 'speaker.'))
    expected = dict(registration['common'], **registration['extra'])
    if live != expected or sorted(k for k, p in named(detector, speaker).items() if p.requires_grad) != registration['trainable_names']:
        raise ValueError('P0 live initialization mismatch')
    return True


def attach(detector, speaker, arm, dataset, seed, fixture_state=None):
    if (arm not in ARMS or dataset not in ('second_cc', 'levir_mci')
            or seed not in (1111, 2222, 3333) or hasattr(detector, 'p0_arm')):
        raise ValueError('Invalid P0 assignment')
    f = detector.semantic_cross_fusion
    if (f.a0_grid_group not in (None, '11') or not f.dense_local_access or not f.gate_whole_adapter
            or f.reliability_gate is None or f.use_visual_consistency_gate or f.use_visual_fallback
            or not f.use_global_semantic_token or f.global_token_mode != 'all_mean'
            or f.fixed_nonempty_gate or f.detach_reliability_inputs or f.gamma_max != 0.5
            or f.norm_mode != 'legacy_post_norm' or detector.semantic_detach_ratio != 0.5
            or not detector.use_semantic_partial_detach or not detector.use_semantic_cross_attention):
        raise ValueError('P0 requires unmodified A0-11 fusion rules')
    f.a0_grid_group = None
    f.p0_arm = detector.p0_arm = arm
    detector.p0_dataset = dataset
    common = manifest(detector, 'detector.')
    common.update(manifest(speaker, 'speaker.'))
    if any(k.startswith(EXTRA) for k in common):
        raise ValueError('Premature CNN registration')
    extra, source, filled, bn = {}, None, [], {}
    if arm in CNN:
        encoder = SemanticResNet(seed, fixture_state)
        extra = manifest(encoder, EXTRA)
        source = 'synthetic' if fixture_state is not None else SOURCE_SHA
        filled = encoder.filled
        bn = {k: dict(eps=m.eps, momentum=m.momentum, affine=m.affine, track=m.track_running_stats)
              for k,m in encoder.named_modules() if isinstance(m, nn.BatchNorm2d)}
        if len(bn) != 94 or sum(x['buffer'] for x in extra.values()) != 282:
            raise ValueError('Unexpected BN schema')
        f.p0_encoder = encoder
    elif fixture_state is not None:
        raise ValueError('Unexpected CNN fixture')
    complete = dict(common, **extra)
    detector.p0_initial = dict(arm=arm, dataset=dataset, seed=seed, common=common, extra=extra,
                               source=source, filled=filled, bn=bn,
                               projection_seed=seed+6001 if arm in CNN else None,
                               trainable_names=sorted(k for k,v in complete.items() if v['requires_grad']))
    verify_live(detector, speaker, detector.p0_initial)
    return detector.p0_initial


def verify_initial(records, expected):
    """Compare with an independently registered four-arm set for one dataset and seed."""
    if set(records) != set(ARMS) or records != expected:
        raise ValueError('Wrong P0 arm set or initial manifest')
    first = records['grid']
    for arm in ARMS:
        r = records[arm]
        if (r['arm'] != arm or any(r[k] != first[k] for k in ('dataset','seed','common'))
                or bool(r['extra']) != (arm in CNN) or any(k.startswith(EXTRA) for k in r['common'])
                or not all(k.startswith(EXTRA) for k in r['extra'])
                or (arm in CNN and r['extra'] != records['rn101']['extra'])
                or sorted(k for k,v in dict(r['common'], **r['extra']).items()
                          if v['requires_grad']) != r['trainable_names']):
            raise ValueError('Inconsistent P0 initialization: ' + arm)
    return True


def strict_load(detector, speaker, detector_state, speaker_state):
    for module, state in ((detector, detector_state), (speaker, speaker_state)):
        check_state(module.state_dict(), state)
    detector.load_state_dict(detector_state, strict=True)
    speaker.load_state_dict(speaker_state, strict=True)


def check_optimizer(detector, speaker, optimizer):
    trainable = {id(v): k for k,v in named(detector, speaker).items() if v.requires_grad}
    groups, observed = [], []
    for index,g in enumerate(optimizer.param_groups):
        names = [trainable.get(id(p)) for p in g['params']]
        groups.append(dict(group=index, lr=g['lr'], names=names))
        observed.extend(names)
    if None in observed or sorted(observed) != sorted(trainable.values()) or len({g['lr'] for g in groups}) != 1:
        raise ValueError('Mismatch between trainable parameters and optimizer')
    return groups


def _bn(detector):
    return [(k,m) for k,m in detector.named_modules() if isinstance(m, nn.BatchNorm2d)
            and k.startswith('semantic_cross_fusion.p0_encoder.')]


def bn_counts(detector):
    layers = _bn(detector)
    if not layers:
        return {}
    counts = torch.stack([m.num_batches_tracked for k,m in layers]).tolist()
    return {k: counts[i] for i,(k,m) in enumerate(layers)}


def bn_state(detector):
    result = {}
    for k,m in _bn(detector):
        if not (torch.isfinite(m.running_mean).all() and torch.isfinite(m.running_var).all()):
            raise FloatingPointError('BN state: ' + k)
        result[k] = dict(count=m.num_batches_tracked.item(), mean=digest(m.running_mean),
                         var=digest(m.running_var))
    return result


def update_probe(detector, speaker, optimizer):
    """Call after backward, then invoke returned function immediately after optimizer.step()."""
    check_optimizer(detector, speaker, optimizer)
    params = named(detector, speaker)
    before = {k:v.detach().clone() for k,v in params.items()}
    def result():
        evidence = {}
        for k,p in params.items():
            grad = p.grad
            if not torch.isfinite(p).all() or (grad is not None and not torch.isfinite(grad).all()):
                raise FloatingPointError(k)
            delta = p.detach() - before[k]
            updated = int((delta != 0).sum())
            if not p.requires_grad and (updated or grad is not None):
                raise ValueError('Frozen stage changed: ' + k)
            evidence[k] = dict(before=digest(before[k]), after=digest(p),
                               size=p.numel(), trainable=p.requires_grad,
                               gradient=grad is not None, nonzero=int((grad != 0).sum()) if grad is not None else 0,
                               grad_norm=grad.norm().item() if grad is not None else None,
                               updated=updated, update_norm=delta.norm().item(), weight_norm=before[k].norm().item())
        if getattr(detector,'p0_arm',None) in CNN:
            for stage in ('layer2.', 'layer3.', 'projection.'):
                if not any(v['nonzero'] and v['updated'] for k,v in evidence.items() if k.startswith(EXTRA+stage)):
                    raise ValueError('No CNN update: ' + stage)
        return evidence
    return result


