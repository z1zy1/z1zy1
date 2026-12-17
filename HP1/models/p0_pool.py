from functools import lru_cache

import torch
from torch.nn import functional as F


@lru_cache(maxsize=2)
def bins(length, output, device):
    starts = [i*length//output for i in range(output)]
    ends = [((i+1)*length+output-1)//output for i in range(output)]
    sizes = torch.tensor([end-start for start,end in zip(starts,ends)], device=device)
    covers = [[i for i,(start,end) in enumerate(zip(starts,ends)) if start <= j < end]
              for j in range(length)]
    slots = []
    for pos in range(max(map(len,covers))):
        selected = [item[pos] if pos < len(item) else -1 for item in covers]
        slots.append((torch.tensor([max(0,i) for i in selected],device=device),
                      torch.tensor([i >= 0 for i in selected],device=device)))
    return sizes, slots


class Average(torch.autograd.Function):
    @staticmethod
    def forward(ctx, images):
        ctx.hw = images.shape[-2:]
        return F.adaptive_avg_pool2d(images, (14,14))

    @staticmethod
    def backward(ctx, grad):
        height, width = ctx.hw
        h_sizes, h_slots = bins(height, 14, grad.device)
        w_sizes, w_slots = bins(width, 14, grad.device)
        scaled = grad / (h_sizes[:,None] * w_sizes[None,:])
        output = grad.new_zeros((*grad.shape[:-2], height, width))
        for hi, h_active in h_slots:
            block = scaled.index_select(2, hi)
            for wi, w_active in w_slots:
                output += block.index_select(3, wi) * (h_active[:,None] & w_active[None,:])
        return output


class DeterministicAdaptiveAverage14(torch.nn.Module):
    """Keep torch's pooling forward and gather the same adjoint in fixed order."""

    def forward(self, images):
        return Average.apply(images)
