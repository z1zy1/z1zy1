"""Authorized TRAIN transactions. No CLI, data roots, workers or jobs on import.

A batch is already released by the independent sample auditor. The caller owns
the append-only journal, attempts and the resource/authority gate. This module
owns numerical state, ordered step evidence and strict reconstruction.
"""
import copy
import math
import os
import sys
from importlib.metadata import version

import numpy as np
import torch

from utils.seed import capture_rng_state, restore_rng_state
from .design import FORMAL, TRIAL, SWITCH, WIDTH, SIZES, cursor, digest, lr, require, sha

BRANCH = 'detector.semantic_cross_fusion.lsce_encoder.'
UNUSED = {'detector.semantic_embedding.weight',
          'detector.semantic_cross_fusion.prob_projection.weight',
          'detector.semantic_cross_fusion.prob_projection.bias'}
PROBES = {1, 2, 500, 501, 10000}
STEP_FIELDS = {'ids', 'draw', 'before', 'after', 'semantic', 'tokens', 'mask', 'target'}


def configure(test=False):
    """In an isolated authorized worker only. Workspace must be set before CUDA."""
    require(type(test) is bool and os.getenv('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
            'CUBLAS_WORKSPACE_CONFIG')
    torch.backends.cudnn.enabled = test
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.use_deterministic_algorithms(True)
    return backend(test)


def backend(test=False):
    require(type(test) is bool and not sys.flags.optimize, 'backend mode')
    cudnn = torch.backends.cudnn
    require(cudnn.enabled == test and cudnn.deterministic and not cudnn.benchmark
            and torch.backends.cuda.matmul.allow_tf32 and cudnn.allow_tf32
            and torch.are_deterministic_algorithms_enabled() and not torch.is_autocast_enabled()
            and os.getenv('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and torch.get_default_dtype() == torch.float32 and torch.cuda.device_count() == 1,
            'wrong execution backend')
    return dict(python=list(sys.version_info[:3]), torch=str(torch.__version__),
                torchvision=version('torchvision'), cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0), cudnn=cudnn.version(), enabled=test,
                deterministic=True, tf32=True, workspace=':4096:8', benchmark=False, amp=False)


def parts(obj):
    """Portable semantic fingerprints. No torch.save byte equivalence assumption."""
    if torch.is_tensor(obj):
        obj = obj.detach().cpu().contiguous().numpy()
    if isinstance(obj, np.ndarray):
        return dict(shape=list(obj.shape), dtype=str(obj.dtype), sha256=sha(obj.tobytes()))
    if isinstance(obj, dict):
        result = {str(k):parts(v) for k,v in obj.items()}
        require(len(result) == len(obj), 'colliding fields')
        return result
    if isinstance(obj, (list, tuple)):
        return [parts(x) for x in obj]
    if isinstance(obj, (float, int, str, bool, type(None))):
        return obj
    raise TypeError(type(obj))


def fingerprint(obj):
    return digest(parts(obj))


def finite(values):
    checks = [torch.isfinite(t).all() for t in values if torch.is_tensor(t)]
    require(checks and torch.stack(checks).all(), 'nonfinite or empty')


def factor(index):
    # Separate from design.lr. LambdaLR starts at index zero.
    if index < 500:
        return float(index+1) / 500
    progress = min(1., (index-500) / (10000-500-1))
    return .05 + .95 * (.5 * (1. + math.cos(math.pi * progress)))


def interval(key, purpose, start, end):
    require(type(start) is type(end) is int, 'interval type')
    if purpose == 'trial':
        require(key in TRIAL and (start,end) in ((0,650),(640,651),(650,651),(640,650)), 'trial interval')
    elif purpose == 'formal':
        require(key in FORMAL and 0 <= start < end <= 10000
                and start % 1000 == 0 and end-start == 1000, 'formal interval')
    else:
        raise ValueError('unsupported segment purpose')


def compare_trial(main, from650, from640):
    """Compare the semantic trace maps. The caller excludes path and timing metadata."""
    require(set(main) == set(range(641,651)) and set(from650) == {651}
            and set(from640) == set(range(641,652)), 'trial coverage')
    for u in range(641,652):
        expected = main[u] if u <= 650 else from650[u]
        actual = from640[u]
        require(expected['step'] == actual['step'] == u and
                {'before','after','grad','adam','scheduler','rng','inputs','cursor',
                 'forward','loss','lr','branch','loader','rolling'} <= expected.keys(),
                'incomplete trial trace at %d' % u)
        for name in sorted(expected.keys() | actual.keys()):
            require(name in expected and name in actual and
                    digest(expected[name]) == digest(actual[name]), 'trial split %d %s' % (u,name))
    return digest([from640[u] for u in range(641,652)])


def validate_batch(key, batch, u, supplement=False):
    require(set(batch) == STEP_FIELDS, 'TRAIN projection')
    ds = key.ds
    n = len(batch['ids'])
    expected = cursor(ds,u)[2]-cursor(ds,u-1)[2]
    require(n >= 2 and (n == expected if not supplement else n in (32,SIZES[ds][0]%32))
            and len(set(batch['ids'])) == n and all(type(s) is str for s in batch['ids']),
            'TRAIN batch size or IDs')
    draw = batch['draw']
    require(draw.shape == (n,3) and draw.dtype in (torch.int32,torch.int64)
            and (draw >= 0).all() and (draw[:,0] < SIZES[ds][0]).all()
            and draw[:,0].unique().numel() == n, 'TRAIN draw')
    token, mask, target = (batch[k] for k in ('tokens','mask','target'))
    length, vocab = (23,956) if ds=='S' else (41,860)
    require(token.shape == mask.shape == target.shape == (n,length)
            and token.dtype == target.dtype == torch.long and torch.equal(mask,token != 0)
            and ((token >= 0) & (token < vocab)).all() and (token[:,0] == 2).all(),
            'teacher input')
    count = (token != 0).sum(1)
    require((count >= 2).all() and
            torch.equal(token != 0,torch.arange(length,device=token.device) < count[:,None])
            and (token.gather(1,(count-1)[:,None]) == 3).all(), 'sentence boundary')
    shifted = torch.full_like(token,-1)
    shifted[:,:-1] = token[:,1:].masked_fill(token[:,1:]==0,-1)
    require(torch.equal(target,shifted), 'shifted target')


def strata(key, native, probe):
    raw = (native>0).flatten(1).any(1)
    hit = probe['changed'].any(1)
    require(torch.equal((probe['rho']>0).flatten(),hit if key.arm=='NN' else raw)
            and not (hit & ~raw).any(), 'gate source')
    same = ((native>0) & (native//7==native%7)).flatten(1).any(1) if key.ds=='S' else None
    return dict(empty=(~raw).tolist(),miss=(raw & ~hit).tolist(),hit=hit.tolist(),
                mixed=bool(raw.any() and (~raw).any()),same=None if same is None else same.tolist())


def support(probe):
    local = (probe['X'] != 0) & probe['valid'].unsqueeze(-1)
    active = local.any(1)
    return active.any(0), (active & (probe['rho']>0).view(-1,1)).any(0)


def pack(mask):
    return np.packbits(mask.cpu().numpy()).tobytes().hex()


def columns(grad, moved, mean, square, changed, historical):
    require(not (grad & ~changed).any(), 'gradient outside nonempty support')
    require(not ((moved | mean | square) & ~historical).any(), 'movement outside lifetime support')


def embedding_rows(key, batch, probe, gradient):
    ds = key.ds
    if key.arm == 'NN':
        before,after = probe['pre'].flatten(),probe['post'].flatten()
    else:
        slots = batch['semantic']['coarse'].sum((0,1)).nonzero().flatten()
        before = slots//7 if ds == 'S' else slots*0
        after = slots%7 if ds == 'S' else slots*(6 if ds == 'C' else 1)
    # Avoid indexed writes with repeated class IDs under deterministic CUDA.
    ids = torch.cat((before,after))
    reached = (torch.arange(8,device=gradient.device)[:,None] == ids).any(1)
    require(not gradient[~reached].any(), 'unreachable embedding')
    return pack(reached)


class Tracker:
    """Keep two column histories and per-tensor first gradient/movement events."""
    def __init__(self, key, device):
        self.key = key
        self.events = {}
        if SWITCH[key.arm][3]:
            self.events = dict(support=torch.zeros(4*WIDTH[key.ds],dtype=torch.int32,device=device),
                               changed=torch.zeros(4*WIDTH[key.ds],dtype=torch.int32,device=device),
                               first_grad={}, first_move={}, first_nonempty=None)

    @torch.no_grad()
    def observe(self, probe, named, opt, before, u):
        e = self.events
        if not e:
            require('X' not in probe and 'R' not in probe and not before, 'unexpected branch')
            return {}
        all_cols, changed = support(probe)
        e['support'].masked_fill_(all_cols & (e['support']==0),u)
        e['changed'].masked_fill_(changed & (e['changed']==0),u)
        if e['first_nonempty'] is None and changed.any():
            e['first_nonempty'] = u
        require(len(before)==8, 'branch parameter count')
        for name,old in before.items():
            p = named[name]
            require(p.grad is not None, 'disconnected '+name)
            g = p.grad != 0
            m = p != old
            if g.any():
                e['first_grad'].setdefault(name,u)
                if name != BRANCH+'out.weight':
                    require(e['first_move'].get(BRANCH+'out.weight',u) < u, 'gradient before exit')
            if m.any():
                e['first_move'].setdefault(name,u)
        stem = named[BRANCH+'stem.weight']
        st = opt.state[stem]
        masks = [(v.reshape(64,-1)!=0).any(0) for v in
                 (stem.grad,stem-before[BRANCH+'stem.weight'],st['exp_avg'],st['exp_avg_sq'])]
        columns(*masks,changed,e['changed']>0)
        return {k:pack(mask) for k,mask in zip(
            ('support','changed','grad','move','mean','square'),(all_cols,changed,*masks))}

    def finish(self, names):
        if self.events:
            branch = {k for k in names if k.startswith(BRANCH)}
            require(len(branch) == 8 and self.events['first_nonempty'] is not None
                    and all(set(self.events[k]) == branch for k in ('first_grad','first_move')),
                    'branch propagation unresolved')


def schedule(opt, scheduler, step):
    require(len(opt.param_groups)==1, 'Adam groups')
    g = opt.param_groups[0]
    require(g['betas']==(.9,.999) and g['eps']==1e-8 and g['weight_decay']==0
            and g['amsgrad'] is False and g['initial_lr']==.0002 and scheduler.base_lrs==[.0002]
            and scheduler.last_epoch==step and g['lr']==lr(min(step+1,10000))
            and scheduler.get_last_lr()==[g['lr']], 'Adam/LR')
    return g['lr']


def moments(opt, named, u):
    expected = {p for name,p in named.items() if name not in UNUSED}
    require(set(opt.state) == expected, 'Adam state coverage')
    tensors, signs = [], []
    for p,st in opt.state.items():
        require(set(st) == {'step','exp_avg','exp_avg_sq'} and int(st['step'])==st['step']==u,
                'Adam indexing')
        for k in ('exp_avg','exp_avg_sq'):
            t = st[k]
            require(p.shape==t.shape and p.device==t.device and p.dtype==t.dtype, 'moment layout')
            tensors.append(t)
        signs.append((st['exp_avg_sq']>=0).all())
    finite(tensors)
    require(torch.stack(signs).all(), 'negative second moment')


def strict_weights(module, weights):
    expected = module.state_dict()
    require(set(weights)==set(expected), 'state schema')
    for name,t in expected.items():
        value = weights[name]
        require(t.shape==value.shape and t.dtype==value.dtype, 'state layout '+name)
    finite(weights.values())
    module.load_state_dict(weights,strict=True)


def cpu_copy(obj):
    if torch.is_tensor(obj):
        return obj.detach().to('cpu',copy=True)
    if isinstance(obj, dict):
        return {k:cpu_copy(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [cpu_copy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_copy(v) for v in obj)
    return copy.deepcopy(obj)


def validate_state(key, purpose, state, binding, mode, parent, names):
    u = state['step']
    require(type(u) is int and (u in (640,650) if purpose=='trial'
            else purpose=='formal' and 1000 <= u <= 10000 and u%1000 == 0), 'state boundary')
    require(state['uid']==key.uid and state['purpose']==purpose and
            digest(state['binding'])==digest(binding) and digest(state['mode'])==digest(mode)
            and state['cursor']==list(cursor(key.ds,u)) and state['next']==u+1
            and state['groups']==names and digest(state['training'])==digest([True,True]) and
            state['parent']==parent and ((parent is None)==(u in (640,1000)))
            and state['lr']==lr(min(10000,u+1)) and len(state['rolling'])==64, 'state identity')
    events = state['events']
    if SWITCH[key.arm][3]:
        require(set(events)=={'support','changed','first_grad','first_move','first_nonempty'},
                'branch state')
        for k in ('support','changed'):
            t = events[k]
            require(t.dtype==torch.int32 and t.shape==(4*WIDTH[key.ds],)
                    and ((t >= 0) & (t <= u)).all(), 'column history')
        require(not ((events['changed']>0) & ((events['support']==0) |
                      (events['support']>events['changed']))).any(), 'history order')
        positive = events['changed'][events['changed']>0]
        first = int(positive.min()) if positive.numel() else None
        require(events['first_nonempty']==first, 'nonempty event')
        for k in ('first_grad','first_move'):
            require(all(n.startswith(BRANCH) and n in names and 0 < step <= u
                        for n,step in events[k].items()), 'event history')
    else:
        require(events=={}, 'branch state on base arm')


def connected_backward(loss, named, unused):
    """Prove participation in this graph, including true zero derivatives.

    Torch 1.8 zero_grad() keeps allocated zero tensors. Keep the historical
    clearing policy and observe the leaf callbacks strictly for this backward.
    """
    hits,handles = set(),[]
    try:
        for name,p in named.items():
            handles.append(p.register_hook(lambda grad,k=name: hits.add(k)))
        loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    required = set(named)-set(unused)
    require(hits == required, 'current graph mismatch '+str(sorted(hits ^ required)))
    grads = {k:p.grad for k,p in named.items()}
    require({k for k,g in grads.items() if g is not None}==required, 'loss connectivity')
    finite(grads.values())
    return grads


@torch.no_grad()
def check_objective(word,target,ce,con,ind,total):
    """S15 core 84-85 / C train_card_spot 1295,1443. Observe without a second forward."""
    require(word.shape[:-1]==target.shape and target.dtype==torch.long, 'teacher layout')
    reference = torch.nn.functional.nll_loss(
        word.reshape(-1,word.shape[-1]).log_softmax(1),target.reshape(-1),ignore_index=-1)
    require(torch.equal(reference,ce), 'teacher CE')
    require(torch.equal(reference + con*.001 + ind*.001,total), 'joint objective')


@torch.no_grad()
def check_projection(key,native,probe):
    """Reference floor coordinates, independent of interpolate. Fully valid TRAIN only."""
    axis = torch.tensor([256*i//14 for i in range(14)],device=native.device)
    near = native.index_select(1,axis).index_select(2,axis).flatten(1)
    require(torch.equal(near,probe['near']), 'nearest axis')
    total = (near>0).sum(1) if key.arm=='NN' else (native>0).sum((1,2))
    require(torch.equal(probe['D'],total[:,None]), 'change count')
    pre = near//7 if key.ds=='S' else torch.zeros_like(near)
    post = near%7 if key.ds=='S' else near*(6 if key.ds=='C' else 1)
    require(torch.equal(pre,probe['pre']) and torch.equal(post,probe['post']), 'embedding indices')
    require(torch.equal(probe['changed'],near>0) and torch.equal(probe['valid'],near>=0)
            and probe['pad'].shape==(len(native),198) and probe['pad'].dtype==torch.bool
            and not probe['pad'].any(), 'attention mask')


def observation_sources(key,probe):
    """Keep the provenance of each route beside the exactly compared values."""
    reconstructed = {'near'}
    if key.ds=='C':
        # Position absent in C NN. D sums the observed change mask.
        reconstructed.update(('position','D'))
    return dict(old=dict(observed=sorted(set(probe)-reconstructed),derived=sorted(reconstructed)),
                new=dict(observed=sorted(probe),derived=[]))


@torch.no_grad()
def adam_expected(p,grad,state,u,rate):
    """Read-only reference to Torch 1.8 dense Adam. No mutation or optimizer calls."""
    require((u==1 and not state) or (u==2 and state['step']==1), 'Adam reference step')
    m = state['exp_avg'] if state else torch.zeros_like(p)
    v = state['exp_avg_sq'] if state else torch.zeros_like(p)
    mean = torch.add(m*.9,grad,alpha=1-.9)
    square = torch.addcmul(v*.999,grad,grad,value=1-.999)
    denom = square.sqrt()/math.sqrt(1-.999**u)+1.e-8
    value = torch.addcdiv(p,mean,denom,value=-rate/(1-.9**u))
    return parts([value,mean,square])


def adam_observed(p,state,expected,name):
    actual = parts([p,state['exp_avg'],state['exp_avg_sq']])
    require(actual==expected, 'Adam numerical reference '+name)


class Engine:
    """One bound worker instance. Never inferred from directory names."""
    def __init__(self, model, binding, backend, purpose, permit):
        from .protocol import Permit
        require(type(permit) is Permit and permit.key==model.key and permit.purpose==purpose,
                'training permission')
        permit.run.guard()
        key = model.key
        require((purpose=='trial' and key in TRIAL) or (purpose=='formal' and key in FORMAL)
                or (purpose=='compat' and key.group in ('C-NN','S-Full') and key.old_step),
                'engine scope')
        require(type(binding) is dict and binding, 'empty binding')
        require(backend == current_train_backend(), 'backend identity')
        if key.ds=='S':
            require(backend['python']==[3,8,20] and backend['torch']=='1.8.0+cu111'
                    and backend['torchvision']=='0.9.0+cu111', 'S versions')
        self.key, self.purpose, self.permit = key,purpose,permit
        self.binding, self.mode = copy.deepcopy(binding), copy.deepcopy(backend)
        self.model = model.train()
        # Both historical optimizers use detector first, then speaker. Preserve
        # this explicit order even when a wrapper registers its fields differently.
        self.named = {prefix+'.'+name:param for prefix,mod in
                      (('detector',model.detector),('speaker',model.speaker))
                      for name,param in mod.named_parameters()}
        require(len({id(p) for p in self.named.values()})==len(self.named)
                and list(self.named)==list(dict(model.named_parameters())), 'optimizer aliases')
        require(len(self.named)==91+8*bool(SWITCH[key.arm][3]) and
                sum(self.named[n].numel() for n in UNUSED)==8704 and
                all(p.is_cuda and p.dtype==torch.float32 and p.requires_grad
                    for p in self.named.values()), 'online parameters')
        self.opt = torch.optim.Adam(list(self.named.values()),lr=.0002,betas=(.9,.999),
                                    eps=1e-8,weight_decay=0)
        self.sch = torch.optim.lr_scheduler.LambdaLR(self.opt,lr_lambda=factor)
        self._check(0)
        self.loader = torch.Generator().manual_seed(key.seed+101)
        self.tracker = Tracker(key,next(model.parameters()).device)
        self.u, self.parent = 0,None
        self.rolling = digest(binding)
        self.loaded = False
        self.used = False

    def _check(self, u):
        require(getattr(self.opt,'_step_count',None)==u and self.sch._step_count==u+1,
                'Adam and scheduler call counts')
        require(self.model.key == self.key and self.model.detector.training and
                self.model.speaker.training and not torch.is_autocast_enabled() and
                [id(p) for p in self.opt.param_groups[0]['params']]==
                [id(p) for p in self.named.values()], 'mode or parameter drift')
        return schedule(self.opt,self.sch,u)

    def _compute(self, batch, u, detailed):
        d,s = self.model.detector,self.model.speaker
        d.set_global_step(u-1)
        old = d.temp.detach().clone()
        z,con,ind = d(batch['before'],batch['after'],batch['semantic'])
        require(torch.equal(old.clamp(.001,.5),d.temp), 'temperature')
        ce,word,_ = s._forward(z,batch['tokens'],batch['mask'].float(),
                               labels_with_ignore=batch['target'])
        total = ce+.001*con+.001*ind
        finite([old,d.temp,ce,con,ind,total,word,*d.probe.values()])
        result = dict(nonempty=int((d.probe['rho']>0).sum()), loss=parts(
            dict(total=float(total),ce=float(ce),con=float(con),ind=float(ind))),
            temperature=[float(old),float(d.temp)], forward_step=u-1)
        if detailed:
            check_objective(word,batch['target'],ce,con,ind,total)
            check_projection(self.key,batch['semantic']['ids'],d.probe)
            if self.purpose=='compat':
                result['observations'] = observation_sources(self.key,d.probe)
            result['strata'] = strata(self.key,batch['semantic']['ids'],d.probe)
            result['inputs'] = parts(batch)
            result['forward'] = parts(dict(d.probe,word=word,mask=batch['mask'],target=batch['target']))
        return total,result

    @torch.no_grad()
    def forward(self, batch, u=1):
        """Independent supplemental batch. No learner, decoder sampling or state handoff."""
        require(self.purpose=='compat' and u==1 and type(u) is int and not self.used and not self.u,
                'supplement scope')
        self.permit.check(self.key,self.purpose,u,'forward')
        self._check(0)
        validate_batch(self.key,batch,u,True)
        self.used = True
        rng = capture_rng_state()
        previous = self.model.detector.temp.detach().clone()
        try:
            _,row = self._compute(batch,u,True)
            row['rng'] = parts([rng,capture_rng_state()])
            return row
        finally:
            self.model.detector.temp.copy_(previous)
            restore_rng_state(rng)

    def step(self, batch, u):
        require(type(u) is int and u==self.u+1 and u <=
                {'compat':2,'trial':651,'formal':10000}[self.purpose]
                and not (self.used and self.u==0), 'update order')
        self.permit.check(self.key,self.purpose,u,'step')
        validate_batch(self.key,batch,u)
        rate = self._check(u-1)
        self.used = True
        detailed = u in PROBES or (self.purpose=='trial' and u >= 641)
        self.opt.zero_grad()
        row = dict(step=u,cursor=list(cursor(self.key.ds,u)),lr=rate,
                   ids=digest(list(batch['ids'])),draw=digest(batch['draw'].tolist()),
                   sample=digest(parts({k:batch[k] for k in ('tokens','target','mask')})))
        if detailed:
            row['before'] = parts(self.model.state_dict())
            start_rng = capture_rng_state()
            row['adam_before'] = parts(self.opt.state_dict())
            row['scheduler_before'] = parts(self.sch.state_dict())
        total,evidence = self._compute(batch,u,detailed)
        row.update(evidence)
        grads = connected_backward(total,self.named,UNUSED)
        row['connected'] = digest([k for k,g in grads.items() if g is not None])
        probe = self.model.detector.probe
        row['embedding'] = embedding_rows(self.key,batch,probe,
            grads['detector.semantic_cross_fusion.class_embedding.weight'])
        branch = {k:p.detach().clone() for k,p in self.named.items() if k.startswith(BRANCH)}
        if detailed:
            row['grad'] = parts(grads)
            row['backward'] = [k for k,g in grads.items() if g is not None and g.any()]
            pre_update = {k:p.detach().clone() for k,p in self.named.items()}
        if self.purpose=='compat':
            reference = {k:adam_expected(p,grads[k],self.opt.state.get(p,{}),u,lr(u))
                         for k,p in self.named.items() if grads[k] is not None}
        self.opt.step()
        moments(self.opt,self.named,u)
        if self.purpose=='compat':
            for k,expected in reference.items():
                p = self.named[k]
                adam_observed(p,self.opt.state[p],expected,k)
            row['adam_reference'] = digest(reference)
        row['branch'] = self.tracker.observe(probe,self.named,self.opt,branch,u)
        self.sch.step()
        row['next_rate'] = self._check(u)
        finite(self.model.state_dict().values())
        if detailed:
            row.update(after=parts(self.model.state_dict()),adam=parts(self.opt.state_dict()),
                       scheduler=parts(self.sch.state_dict()),loader=parts(self.loader.get_state()),
                       rng=parts([start_rng,capture_rng_state()]),events=parts(self.tracker.events),
                       update=[k for k,p in self.named.items() if not torch.equal(pre_update[k],p)])
        self.opt.zero_grad()
        self.u = u
        self.rolling = row['rolling'] = digest([self.rolling,row])
        return row

    def pure(self):
        return cpu_copy(dict(det=self.model.detector.state_dict(),sp=self.model.speaker.state_dict(),
                             uid=self.key.uid,step=self.u,binding=self.binding,purpose=self.purpose))

    def snapshot(self, parent):
        state = self.pure()
        state.update(cpu_copy(dict(opt=self.opt.state_dict(),sch=self.sch.state_dict(),
            rng=capture_rng_state(),loader=self.loader.get_state(),rolling=self.rolling,
            cursor=list(cursor(self.key.ds,self.u)),events=self.tracker.events,
            groups=list(self.named),next=self.u+1,mode=self.mode,parent=parent,
            training=[self.model.detector.training,self.model.speaker.training],lr=self._check(self.u))))
        validate_state(self.key,self.purpose,state,self.binding,self.mode,parent,list(self.named))
        return state

    def restore(self, state, parent, proof):
        require(not self.u and not self.used and type(proof) is str and len(proof)==64
                and self.permit.next==state['step']+1,
                'restore attempt')
        validate_state(self.key,self.purpose,state,self.binding,self.mode,parent,list(self.named))
        expected = fingerprint(state)
        strict_weights(self.model.detector,state['det'])
        strict_weights(self.model.speaker,state['sp'])
        self.opt.load_state_dict(state['opt'])
        self.sch.load_state_dict(state['sch'])
        self.u = state['step']
        moments(self.opt,self.named,self.u)
        self.tracker.events = copy.deepcopy(state['events'])
        if self.tracker.events:
            for k in ('support','changed'):
                self.tracker.events[k] = self.tracker.events[k].to(next(self.model.parameters()).device)
        self.rolling = state['rolling']
        self.loader.set_state(state['loader'])
        self.opt._step_count = self.u  # LambdaLR's PyTorch 1.8 optimizer call counter
        restore_rng_state(state['rng'])
        require(fingerprint(self.snapshot(parent))==expected, 'restored state differs')
        self.parent = proof
        self.loaded = True

    def segment(self, start, end, batches, on_step, on_save):
        interval(self.key,self.purpose,start,end)
        if self.purpose=='trial' and (start,end)==(640,650):
            require(getattr(self.permit.run,'resume_commit',None) and self.loaded and self.parent,
                    'unapproved trial recovery')
        require(self.u==start and bool(start)==self.loaded and not self.used, 'segment continuity')
        require(self.mode==current_train_backend(), 'worker backend drift')
        # Consumption of a verified fixed plan is separate from caption sampling.
        self.loader.manual_seed(self.key.seed+101)
        expected = torch.Generator().manual_seed(self.key.seed+101)
        torch.empty((),dtype=torch.int64).random_(generator=expected)
        iterator = iter(batches)
        for u in range(start+1,end+1):
            batch = next(iterator)
            require(torch.equal(expected.get_state(),self.loader.get_state()), 'loader reset')
            record = self.step(batch,u)
            # Do not retain prior labels while the next batch is being released.
            del batch
            on_step(u,record)
            if (self.purpose=='trial' and u==650) or (self.purpose=='formal' and u==10000):
                self.tracker.finish(self.named)
            if (end==650 and self.purpose=='trial' and u in (640,650)
                    or self.purpose=='formal' and u==end):
                state = self.snapshot(self.parent)
                expected_hash = fingerprint(state)
                pure = self.pure() if u==end else None
                require(pure is None or fingerprint(pure)==fingerprint({k:state[k] for k in pure}),
                        'pure model identity')
                proof = on_save(u,state,pure)
                require(type(proof) is str and len(proof)==64 and fingerprint(state)==expected_hash
                        and fingerprint(self.snapshot(self.parent))==expected_hash, 'save receipt')
                self.parent = proof
        return dict(start=start,end=end,rolling=self.rolling,cursor=list(cursor(self.key.ds,end)),
                    events=parts(self.tracker.events),parent=self.parent)


def current_train_backend():
    return backend(False)
