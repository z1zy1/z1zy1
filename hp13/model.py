"""CARD templates and switch-checked HP adapters. No data access on construction."""
from contextlib import contextmanager
from types import SimpleNamespace as NS
import torch
from torch import nn
import torch.nn.functional as F

from models.CARD import CARD
from models.transformer_decoder import DynamicSpeaker
from .design import WIDTH, SWITCH, sha, require, digest
from .operators import Encoder, coordinates, visual


def construction_streams():
    """Observe initialized streams without initializing a GPU in a CPU worker."""
    import random
    import numpy as np
    alg,keys,pos,gauss,value = np.random.get_state()
    def tensor_hash(t):
        return sha(t.cpu().numpy().tobytes())
    return dict(python=digest(random.getstate()),
                numpy=digest([alg,keys.tolist(),pos,gauss,value]),
                cpu=tensor_hash(torch.get_rng_state()),
                cuda=[tensor_hash(t) for t in torch.cuda.get_rng_state_all()]
                     if torch.cuda.is_initialized() else [])


def construction_receipt(before):
    after = construction_streams()
    require(before==after, 'constructor changed random stream')
    return dict(before=before,after=after)


@contextmanager
def isolated(seed):
    # CPU constructors use only the default CPU generator. Never touch CUDA here.
    state = torch.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        torch.set_rng_state(state)


def config(key, public=False, template=False):
    enc = NS(feat_dim=1024, att_dim=512, att_head=8, emb_dim=512, att_layer=2)
    dec = NS(att_dim=512, att_head=8, att_layer=2, word_dim=300,
             seq_length=23 if key.ds=='S' else 41, vocab_size=956 if key.ds=='S' else 860,
             label_smoothing=0, share_wd_cls_weight=False)
    model = NS(transformer_encoder=enc, transformer_decoder=dec, enable_aux_mask=False,
               semantic_input_mode='none' if public else 'cross_attention',
               num_semantic_classes=8, semantic_fusion_gamma_init=.01, semantic_fusion_gamma_max=.5,
               semantic_fusion_global_token=True, semantic_fusion_gate_whole_adapter=True,
               semantic_fusion_sparse_change_tokens=True, semantic_fusion_reliability_gate=True,
               semantic_fusion_dense_local_access=not template)
    train = NS(seed=key.seed, use_semantic_aux=False, use_relation_aux=False,
               use_weak_mask_prior=False, mask_alpha=0., use_semantic_partial_detach=True,
               use_semantic_cross_attention=not public, content_word_weight=1., max_content_word_weight=1.)
    return NS(data=NS(num_semantic_classes=7, use_semantic_maps=not public,
                      dataset=dict(S='second_cc',C='levir_cc',M='levir_mci')[key.ds]),
              train=train, model=model)


def branch(k, arm, seed, factory=Encoder):
    with isolated(seed+7000):
        enc = factory(k,arm)
    with isolated(seed+7001), torch.no_grad():
        w = nn.init.xavier_uniform_(enc.stem.weight)
        p,x,y,xy = w.double().reshape(64,4,k).unbind(1)
        w.copy_(torch.stack(((p-x-y+xy)/2,(p+x-y-xy)/2,
                             (p-x+y-xy)/2,(p+x+y+xy)/2),1).float().view_as(w))
    for i,block in enumerate(enc.blocks):
        with isolated(seed+7002+i):
            nn.init.xavier_uniform_(block.conv.weight)
    nn.init.zeros_(enc.out.weight)
    return enc


def half(x):
    return x.detach()*.5+x*.5


def encode(fine, mode):
    require(mode in ('joint','pool'), 'residual mode')
    c = fine.long()
    n = c.sum(-1,keepdim=True)
    area = n.sum(-2,keepdim=True).clamp_min(1)
    if mode == 'joint':
        return (2*c.float()/area.float()).flatten(-2)
    return ((2*n*c.sum(-2,keepdim=True)).float()/area.square().float()).flatten(-2)


def maps(key, x):
    ids = x['ids']
    n = len(ids)
    k = WIDTH[key.ds]
    area = key.arm != 'NN'
    residual = SWITCH[key.arm][3]
    require(set(x) == ({'ids'} | ({'coarse'} if area else set()) |
                       ({'fine'} if residual else set())), 'map keys')
    require(ids.shape == (n,256,256) and ids.dtype == torch.long and
            ((ids >= -1) & (ids < k)).all(), 'map IDs')
    if key.ds == 'S':
        require(((ids <= 0) | ((ids >= 7) & (ids%7 != 0))).all(), 'single white')
    if area:
        coarse = x['coarse']
        require(coarse.dtype == torch.int32 and coarse.shape == (n,196,k)
                and (coarse >= 0).all() and
                torch.equal(coarse.sum((1,2)),(ids>=0).sum((1,2))), 'coarse')
        def capacity(g):
            axis = torch.arange(g+1,device=ids.device)*256//g
            w = axis[1:]-axis[:-1]
            return (w[:,None]*w).flatten()
        require((coarse.sum(2) <= capacity(14)).all(), 'coarse capacity')
        if residual:
            fine = x['fine']
            require(fine.dtype == torch.int32 and fine.shape == (n,784,k) and (fine>=0).all(), 'fine')
            require((fine.sum(2) <= capacity(28)).all(), 'fine capacity')
            cells = fine.view(n,14,2,14,2,k).permute(0,1,3,2,4,5).reshape(n,196,4,k)
            require(torch.equal(cells.sum(2),coarse.long()), 'quadrant sum')
        if key.ds == 'S':
            require(not coarse[:,:,[j for j in range(49) if (j//7==0) != (j%7==0)]].any(), 'slot')
    a = torch.arange(k,device=ids.device)
    pre = a//7 if key.ds=='S' else a*0
    post = a%7 if key.ds=='S' else a*(6 if key.ds=='C' else 1)
    return pre,post,cells if residual else None


def fusion(f, key, q, x):
    pre,post,cells = maps(key,x)
    n = len(q)
    require(q.shape == (len(x['ids']),196,512) and q.dtype == torch.float32, 'query')
    _,_,pos,mode = SWITCH[key.arm]
    enc = getattr(f,'lsce_encoder',None)
    require((enc is None and mode is None) or
            (enc is not None and enc.arm == mode and mode is not None), 'branch')
    slots = F.interpolate(x['ids'][:,None].float(),size=14,mode='nearest').long().view(n,196)
    valid,changed = slots >= 0, slots > 0
    idx = slots.clamp_min(0)
    def project(a,b,mask=None):
        u,v = f.class_embedding(a),f.class_embedding(b)
        if mask is not None and key.ds=='S':
            u,v = u*mask,v*mask
        return half(f.diff_projection(torch.cat([u,v,(v-u).abs()],-1)))
    t = project(pre[idx],post[idx],valid.unsqueeze(-1))
    trace = dict(Q=q, T=t, near=slots, valid=valid, changed=changed,
                 pre=pre[idx],post=post[idx])
    if key.arm == 'NN':
        total = changed.sum(1,keepdim=True)
        rho = changed.float().mean(1,keepdim=True)
        summary = (t*changed.unsqueeze(-1)).sum(1)/total.clamp_min(1).float()
        content = t
    else:
        c = x['coarse']
        sizes = c.sum(-1)
        require(not (valid & (sizes==0)).any(), 'nearest without area')
        table = project(pre,post)
        base = torch.matmul(c.float()/sizes.clamp_min(1).unsqueeze(-1).float(),table)
        content = torch.where((sizes>0).unsqueeze(-1),base,t)
        mass = (c*(post>0).int()).sum(1)
        total = mass.sum(1,keepdim=True)
        rho = total.float()/sizes.sum(1,keepdim=True).clamp_min(1).float()
        summary = torch.matmul(mass.float()/total.clamp_min(1).float(),table)
        trace.update(B=content)
        if mode:
            inputs = encode(cells,mode)
            m = valid & (sizes>0)
            stem,one,two,delta = enc.layers(inputs,m)
            trace.update(X=inputs,R=delta)
            content = content+half(delta)
    glob = content.mean(1,keepdim=True)
    position = coordinates(q.device)*valid.unsqueeze(-1) if pos else torch.zeros_like(content)
    local = content+position if pos else content
    memory = torch.cat([local,glob,f.fallback_token.expand(n,-1,-1)],1)
    pad = F.pad(~valid,(0,2),value=False)
    kv = memory.transpose(0,1).contiguous()
    ctx,_ = f.attention(q.transpose(0,1).contiguous(),kv,kv,key_padding_mask=pad,need_weights=True)
    gate = torch.sigmoid(f.reliability_gate(torch.cat([q.mean(1),summary,rho],-1)))*(rho>0).float()
    a = f.norm(q+f.dropout(f.gamma.clamp(-.5,.5)*ctx.transpose(0,1).contiguous()))
    z = q+gate.view(n,1,1)*(a-q)
    require(torch.isfinite(z).all() and torch.equal(z[total[:,0]==0],q[total[:,0]==0]), 'bypass')
    trace.update(memory=memory,pad=pad,position=position,D=total,rho=rho,summary=summary,gate=gate,Z=z)
    return z,{k:v.detach() for k,v in trace.items()}


class Detector(CARD):
    def forward(self, before, after, semantic):
        require(len(before) >= (2 if self.training else 1) and
                before.shape == after.shape == (len(before),1024,14,14) and
                before.dtype == after.dtype == torch.float32 and
                torch.isfinite(before).all() and torch.isfinite(after).all(), 'features/batch')
        require((semantic['ids']>=0).all(), 'invalid formal input')
        q,contrast,ind = visual(self,before,after)
        z,self.probe = fusion(self.semantic_cross_fusion,self.key,q,semantic)
        return z,contrast,ind


class Model(nn.Module):
    def __init__(self, key, switches):
        super().__init__()
        before = construction_streams()
        self.key = key.check(switches)
        seed = key.seed
        with isolated(seed+1001):
            public = CARD(config(key, public=True)).state_dict()
        with isolated(seed+2001):
            decoder = DynamicSpeaker(config(key)).state_dict()
        with isolated(seed+3001):
            template = CARD(config(key, template=True)).state_dict()
        with isolated(seed+4001):
            self.detector = Detector(config(key))
        self.detector.key = key
        self.detector.load_state_dict({**template,**public}, strict=True)
        with isolated(seed+5001):
            self.speaker = DynamicSpeaker(config(key))
        self.speaker.load_state_dict(decoder, strict=True)
        f = self.detector.semantic_cross_fusion
        # Freeze the common state (templates include the positional buffer)
        # before registering the optional branch, so its insertion order cannot
        # silently replace an existing parameter or change its provenance.
        self.origins = {k:'public' if k in public else 'template' for k in self.detector.state_dict()}
        self.common_manifest = self.registration()
        if switches[3]:
            f.lsce_encoder = branch(WIDTH[key.ds], switches[3], seed)
        self.validate()
        self.construction_rng = construction_receipt(before)

    def validate(self):
        f = self.detector.semantic_cross_fusion
        require(f.class_embedding.weight.shape == self.detector.semantic_embedding.weight.shape == (8,512)
                and f.prob_projection.weight.shape == (512,8,1,1), 'class layout')
        extra = bool(SWITCH[self.key.arm][3])
        count = (17334287 if self.key.ds=='S' else 17256239)+extra*(106752+256*WIDTH[self.key.ds])
        require(sum(t.numel() for t in self.parameters()) == count and
                len(list(self.parameters())) == 91+8*extra and
                list(dict(self.named_buffers())) == ['speaker.core.position_enc.pe'], 'registration')

    def registration(self):
        params = dict(self.named_parameters())
        return {k:dict(shape=list(v.shape),dtype=str(v.dtype),buffer=k not in params,
                       requires_grad=k in params and params[k].requires_grad,
                       sha256=sha(v.detach().cpu().contiguous().numpy().tobytes()))
                for k,v in self.state_dict().items()}
