"""Runtime observations used to admit the TRAIN/VAL technical trial."""
import math
import resource

import numpy as np
import torch


def same_rng(before, after):
    return (before.keys() == after.keys() and before['python'] == after['python']
            and before['numpy'][0] == after['numpy'][0]
            and np.array_equal(before['numpy'][1], after['numpy'][1])
            and before['numpy'][2:] == after['numpy'][2:]
            and torch.equal(before['torch'], after['torch'])
            and len(before.get('cuda', [])) == len(after.get('cuda', []))
            and all(torch.equal(a, b) for a, b in zip(before.get('cuda', []), after.get('cuda', []))))


class TechnicalTrial:
    def __init__(self, detector, speaker, device):
        self.device = device
        self.parameters = {prefix + '.' + name: p
                           for prefix, model in (('CARD', detector), ('speaker', speaker))
                           for name, p in model.named_parameters()}
        self.received_gradient = set()
        self.receipt = dict(tail_batch=False, post_warmup_finite_updates=0, nonfinite_updates=0,
                            validation_count=0, validation_rng_restored=False, validation_finite=False)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

    def update(self, step, warmup, batch, nominal_batch, loss):
        grads = {name: p.grad for name, p in self.parameters.items() if p.grad is not None}
        self.received_gradient.update(grads)
        finite = math.isfinite(loss) and bool(grads) and bool(torch.stack([
            torch.isfinite(g).all() for g in grads.values()]).all().item())
        self.receipt['tail_batch'] |= batch < nominal_batch
        self.receipt['nonfinite_updates'] += not finite
        self.receipt['post_warmup_finite_updates'] += bool(step > warmup and finite)
        if not finite:
            raise FloatingPointError('Technical trial produced a nonfinite loss or gradient')

    def validation(self, observations, before, after):
        self.receipt.update(validation_count=len(observations),
                            validation_rng_restored=same_rng(before, after),
                            validation_finite=all(row['finite'] for row in observations.values()))

    def report(self):
        return dict(self.receipt, received_gradient=sorted(self.received_gradient),
                    total_parameters=sum(p.numel() for p in self.parameters.values()),
                    trainable_parameters=sum(p.numel() for p in self.parameters.values() if p.requires_grad),
                    max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else None,
                    max_cuda_reserved_bytes=torch.cuda.max_memory_reserved(self.device) if self.device.type == 'cuda' else None,
                    parent_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    child_max_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
