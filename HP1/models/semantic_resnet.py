"""P0 content, coordinate and diagnostic operations. No model downloads."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from models.p0_pool import DeterministicAdaptiveAverage14
from utils.seed import seeded_initialization

SOURCE = Path('/root/.cache/torch/hub/checkpoints/resnet101-5d3b4d8f.pth')
SOURCE_SHA = '5d3b4d8f582ecf877bcefcc6c2ede3d231295a113152264c88a21911f1a53b05'
CNN = ('rn101', 'rn101_pos')
POSITION = ('grid_pos', 'rn101_pos')


def check_state(expected, actual):
    if set(expected) != set(actual):
        raise ValueError('State schema mismatch: ' + repr(set(expected) ^ set(actual)))
    for name, value in expected.items():
        tensor = actual[name]
        if (not torch.is_tensor(tensor) or value.shape != tensor.shape or value.dtype != tensor.dtype
                or not torch.isfinite(tensor).all()):
            raise ValueError('Bad state tensor: ' + name)


class ExactShortcut(nn.Conv2d):
    # torch 1.8 legacy CUDA convolution ignores stride on the 1x1 fast path.
    # For an unpadded pointwise filter subsampling commutes with projection.
    def forward(self, x):
        if self.stride!=(2,2) or self.kernel_size!=(1,1) or self.padding!=(0,0) or self.groups!=1:
            raise ValueError('shortcut geometry')
        if x.is_cuda and torch.backends.cudnn.enabled:
            return super().forward(x)
        return F.conv2d(x[:,:,::2,::2].contiguous(),self.weight,self.bias)


def validate_shortcuts(device):
    result=[]
    for channels,side in [(256,64),(512,32)]:
        with seeded_initialization(101):
            conv=ExactShortcut(channels,2*channels,1,2,bias=False)
            # Nonuniform exact binary fractions, all sums exactly representable.
            x=torch.randint(-3,4,(2,channels,side,side)).float()/4
            conv.weight.data.copy_(torch.randint(-2,3,conv.weight.shape).float()/8)
            grad=torch.randint(-2,3,(2,2*channels,side//2,side//2)).float()/8
        def compute(x,w,g,ref):
            x=x.detach().requires_grad_()
            y=F.conv2d(x,w.weight,stride=2) if ref else w(x)
            return [y.detach().cpu()]+[v.cpu() for v in torch.autograd.grad(y,(x,w.weight),g)]
        expected=compute(x,conv,grad,True)
        actual=compute(x.to(device),conv.to(device),grad.to(device),False)
        errors=[(a-b).abs().max().item() for a,b in zip(expected,actual)]
        if any(errors):raise ValueError(('stride2 shortcut mismatch',errors))
        result.append(dict(channels=channels,side=side,max_errors=errors))
    return result


class SemanticResNet(nn.Module):
    def __init__(self, seed, fixture_state=None):
        super().__init__()
        if fixture_state is None:
            # Legacy POSIX TAR requires a real file descriptor in torch 1.8.
            with SOURCE.open('rb') as stream:
                if hashlib.sha256(stream.read()).hexdigest() != SOURCE_SHA:
                    raise ValueError('Wrong ResNet-101 checkpoint')
                stream.seek(0)
                weights = torch.load(stream, map_location='cpu')
                stream.seek(0)
                if hashlib.sha256(stream.read()).hexdigest() != SOURCE_SHA:
                    raise ValueError('ResNet checkpoint changed during loading')
        else:
            if torch.cuda.is_available():
                raise ValueError('Synthetic fixtures require CPU isolation')
            weights = dict(fixture_state)
        with seeded_initialization(seed):
            from torchvision.models import resnet101
            trunk = resnet101(pretrained=False)
            self.projection = nn.Conv2d(1024, 512, 1, bias=True)
        expected = trunk.state_dict()
        bn = {n + '.num_batches_tracked' for n, m in trunk.named_modules()
              if isinstance(m, nn.BatchNorm2d)}
        self.filled = sorted(bn - set(weights))
        for k in self.filled:
            weights[k] = torch.zeros_like(expected[k])
        check_state(expected, weights)
        trunk.load_state_dict(weights, strict=True)
        for name, value in trunk.state_dict().items():
            if not value.equal(weights[name]):
                raise ValueError('Initial tensor changed: ' + name)
        for key in ('conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2', 'layer3'):
            module = getattr(trunk, key)
            module.requires_grad_(key in ('layer2', 'layer3'))
            setattr(self, key, module)
        for layer in (self.layer2,self.layer3):
            shortcut=layer[0].downsample[0]
            if type(shortcut) is not nn.Conv2d or shortcut.bias is not None:
                raise ValueError('Expected standard shortcut')
            shortcut.__class__=ExactShortcut  # keep exact Parameter object and all state keys
        self.pool = DeterministicAdaptiveAverage14()
        with seeded_initialization(seed + 6001):
            nn.init.xavier_uniform_(self.projection.weight)
            nn.init.zeros_(self.projection.bias)
        if (sum(p.numel() for p in self.parameters()) != 28060224 or
                sum(p.numel() for p in self.parameters() if p.requires_grad) != 27834880):
            raise ValueError('Invalid CNN topology')

    def forward(self, image):
        x = self.maxpool(self.relu(self.bn1(self.conv1(image.float() / 255.0))))
        x = self.layer3(self.layer2(self.layer1(x)))
        if x.shape[1:] != (1024, 16, 16):
            raise ValueError('Unexpected semantic CNN output')
        return self.projection(self.pool(x)).flatten(2).transpose(1, 2).contiguous()


def validate_inputs(arm, dataset, x, y, a, b, diff, confidence, counts, pixels):
    n = x.size(0)
    second = dataset == 'second_cc'
    def require(t, shape, dtype):
        if (not torch.is_tensor(t) or tuple(t.shape) != (n,) + shape or
                t.dtype != dtype or t.device != x.device):
            raise ValueError('P0 model tensor mismatch: %s %s %s %s' % (dataset, arm, shape, dtype))
    require(x, (1024, 14, 14), torch.float32)
    require(y, (1024, 14, 14), torch.float32)
    require(counts, (196, 36 if second else 3), torch.int32)
    if confidence is not None or (not second and (a is not None or b is not None)):
        raise ValueError('Unexpected P0 semantic fields')
    require(diff, (256, 256), torch.long)
    if second:
        require(a, (256, 256), torch.long)
        require(b, (256, 256), torch.long)
        valid = (a != -1) & (b != -1)
        if ((a < -1) | (b < -1) | (a > 5) | (b > 5) |
                (diff != torch.where(valid, (a != b).long() * (b + 1), -torch.ones_like(b)))).any():
            raise ValueError('Invalid ordered map or derived diff')
    elif ((diff < -1) | (diff > 2)).any():
        raise ValueError('Invalid MCI classes')
    if arm in CNN:
        require(pixels, (2 if second else 1, 3, 256, 256), torch.uint8)
    elif pixels is not None:
        raise ValueError('Grid arm cannot receive semantic pixels')
    if (counts < 0).any():
        raise ValueError('Negative count')


def coordinates(device):
    axis = torch.arange(14, device=device, dtype=torch.float32) + 0.5
    j = torch.arange(128, device=device, dtype=torch.float32)
    phase = axis[:, None] * torch.pow(10000., -j / 128.)
    vector = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(14, 256)
    return 0.1 * torch.cat((vector.repeat_interleave(14, dim=0), vector.repeat(14, 1)), dim=1)


@torch.no_grad()
def diagnostics(module, query, content, padding, memory, position, context, attention):
    """Reproject the actual VAL tensors outside the loss graph, including old MHA versions."""
    if module.training:
        raise ValueError('Attention diagnostics are eval only')
    n = query.shape[0]
    valid = ~padding[:, :196]
    count = valid.sum(1)
    mask = valid.unsqueeze(-1)
    d = module.grid_diagnostics
    mha = module.attention
    h = mha.num_heads
    width = 512 // h
    def norm(t):
        return t.flatten(1).norm(dim=1)
    # Match the pinned MHA encoder-decoder branch: sequence-first linear
    # projections, fused K/V, then a flat batch of per-head GEMMs.
    def heads(t):
        return t.contiguous().view(t.size(0), n*h, width).transpose(0, 1)
    wq, wk, wv = mha.in_proj_weight.chunk(3)
    q = F.linear(query.transpose(0,1).contiguous(), wq, mha.in_proj_bias[:512])
    kv = F.linear(memory.transpose(0,1).contiguous(), mha.in_proj_weight[512:], mha.in_proj_bias[512:])
    k, v = kv.chunk(2, dim=-1)
    logits = torch.bmm(heads(q * (width ** -0.5)), heads(k).transpose(1, 2))
    logits = logits.view(n,h,196,198).masked_fill(padding[:, None, None, :], -float('inf'))
    flat = logits.view(n*h,196,198).softmax(dim=-1)
    weights = flat.view(n,h,196,198)
    out = torch.bmm(flat,heads(v)).transpose(0,1).contiguous().view(196,n,512)
    out = F.linear(out,mha.out_proj.weight,mha.out_proj.bias)
    actual = context
    d['context_maxerr'] = (out-actual).abs().transpose(0,1).flatten(1).max(1)[0]
    for x, y in ((out, actual), (weights.mean(1), attention)):
        if not torch.allclose(x, y, atol=1e-6, rtol=1e-5):
            raise ValueError('Attention reconstruction error: ' + str((x-y).abs().max().item()))
    mass = weights.mean(2)
    total = norm(content * mask)
    d.update(valid_cells=count, content_norm=total, global_norm=content.mean(1).norm(dim=1),
             local_mass=mass[:, :, :196].sum(2), global_mass=mass[:, :, 196],
             fallback_mass=mass[:, :, 197], mha_maxerr=(weights.mean(1)-attention).abs().flatten(1).max(1)[0])
    if position is not None:
        offset = position.sum(1) / count.clamp_min(1).float().unsqueeze(-1)
        centered = (position - offset.unsqueeze(1)) * mask
        denom = torch.where(total > 0, total, torch.ones_like(total))
        d.update(position_norm=norm(position), offset_norm=offset.norm(dim=1),
                 ratio_defined=(total > 0) & (count > 0), position_ratio=norm(position) / denom,
                 centered_ratio=norm(centered) / denom,
                 delta_k_norm=norm(F.linear(position, wk)), delta_v_norm=norm(F.linear(position, wv)))

