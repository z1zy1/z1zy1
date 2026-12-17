"""Isolated initialization, independent reference tensors and per-update evidence."""
import numpy as np
import torch
from torch import nn
from models.lsce import ARMS, Encoder, HAAR, WIDTH
from utils.seed import seeded_initialization, capture_rng_state
from utils.p0_init import (digest, named, manifest, check_optimizer, strict_load,
                           update_probe, verify_live as _verify_live)
from utils.a0_grid_protocol import diagnostic_rows as _rows

EXTRA='detector.semantic_cross_fusion.lsce_encoder.'


def mapping(w):
    p,x,y,xy=w.double().reshape(64,4,-1).unbind(1)
    return torch.stack(((p-x-y+xy)/2,(p+x-y-xy)/2,(p-x+y-xy)/2,(p+x+y+xy)/2),1).float().view_as(w)


def reference(k,seed,arm):
    if arm not in ARMS+("hp",):raise ValueError(arm)
    def xavier(shape,offset):
        with seeded_initialization(seed+offset):
            return nn.init.xavier_uniform_(torch.empty(*shape,dtype=torch.float32))
    w=xavier((64,4*k,1,1),7001)
    B=torch.tensor(HAAR,dtype=torch.float64)/2
    mapped=torch.empty_like(w)
    for q in range(4):
        v=w.view(64,4,k).double()
        mapped.view(64,4,k)[:,q]=sum(v[:,i]*B[i,q] for i in range(4)).float()
    extra={'stem.weight':mapped if arm in ('h','hp') else w,'out.weight':torch.zeros(512,64,1,1)}
    for i in range(2):
        prefix='blocks.%d.'%i
        extra[prefix+'norm.weight']=torch.ones(64)
        extra[prefix+'norm.bias']=torch.zeros(64)
        extra[prefix+'conv.weight']=xavier((64,64,3,3),7002+i)
    return ({EXTRA+n:dict(shape=list(t.shape),dtype='torch.float32',requires_grad=True,
                          buffer=False,sha256=digest(t)) for n,t in extra.items()},
            dict(base=digest(w),matrix=digest(B),mapped=digest(mapped),version='FP64-p-x-y-xy-v1'))


def rng():
    s=capture_rng_state()
    return (s['python'],s['numpy'][0],s['numpy'][1].tobytes(),s['numpy'][2:],
            digest(s['torch']),[digest(t) for t in s.get('cuda',[])])


def attach(detector,speaker,arm,dataset,seed):
    if arm=='hp':
        from utils.hp_protocol import guard
        guard(detector.cfg)
        if detector.cfg.train.lsce_arm!=arm or detector.cfg.data.dataset!=dataset:raise ValueError('HP attach')
    f=detector.semantic_cross_fusion
    if (arm not in ARMS+('hp',) or dataset not in WIDTH or seed not in (1111,2222,3333)
            or hasattr(detector,'p0_arm') or hasattr(detector,'lsce_arm') or f.p0_arm or f.lsce_arm
            or f.a0_grid_group or not f.dense_local_access or not f.gate_whole_adapter
            or f.reliability_gate is None or f.use_visual_consistency_gate or f.use_visual_fallback
            or not f.use_global_semantic_token or f.global_token_mode!='all_mean' or f.num_semantic_classes!=8
            or f.fixed_nonempty_gate or f.detach_reliability_inputs or f.gamma_max!=.5
            or f.norm_mode!='legacy_post_norm' or detector.semantic_detach_ratio!=.5
            or not detector.use_semantic_partial_detach or not detector.use_semantic_cross_attention
            or any(p.device.type!='cpu' for p in detector.parameters())):
        raise ValueError('LSCE architecture')
    common=manifest(detector,'detector.')
    common.update(manifest(speaker,'speaker.'))
    k=WIDTH[dataset]
    before=rng()
    expected,src=reference(k,seed,arm)
    with seeded_initialization(seed+7000):
        encoder=Encoder(k,arm)
        with seeded_initialization(seed+7001):
            w=nn.init.xavier_uniform_(encoder.stem.weight)
            if arm in ('h','hp'):
                with torch.no_grad():
                    w.copy_(mapping(w))
        for i,block in enumerate(encoder.blocks):
            with seeded_initialization(seed+7002+i):
                nn.init.xavier_uniform_(block.conv.weight)
        nn.init.zeros_(encoder.out.weight)
    if before!=rng() or manifest(encoder,EXTRA)!=expected:
        raise ValueError('LSCE initial weights/RNG')
    f.lsce_encoder=encoder
    f.lsce_arm=detector.lsce_arm=arm
    f.lsce_dataset=detector.lsce_dataset=dataset
    detector.lsce_initial=dict(arm=arm,dataset=dataset,seed=seed,common=common,extra=expected,source=src,
        trainable_names=sorted(n for n,p in named(detector,speaker).items() if p.requires_grad))
    verify_live(detector,speaker,detector.lsce_initial)
    return detector.lsce_initial


def verify_live(detector,speaker,registration):
    if (registration['arm']!=detector.lsce_arm or registration['dataset']!=detector.lsce_dataset
            or registration['seed']!=detector.cfg.train.seed or registration!=detector.lsce_initial
            or detector.semantic_cross_fusion.lsce_encoder.arm!=detector.lsce_arm):
        raise ValueError('LSCE initial identity')
    return _verify_live(detector,speaker,registration)


def verify_initial(records,expected):
    if set(records)!=set(ARMS) or not expected or any(n.startswith(EXTRA) for n in expected):
        raise ValueError('LSCE expected common')
    ds=records['h']['dataset']
    seed=records['h']['seed']
    for a,r in records.items():
        extra,src=reference(WIDTH[ds],seed,a)
        if (r['arm']!=a or r['dataset']!=ds or r['seed']!=seed or r['common']!=expected or
                r['extra']!=extra or r['source']!=src or
                sorted(n for n,v in {**expected,**extra}.items() if v['requires_grad'])!=r['trainable_names']):
            raise ValueError('LSCE mismatch: '+a)
    return True


def diagnostic_rows(f,ids):
    if f.training or not f.lsce_diagnostics or len(set(ids))!=len(ids):
        raise ValueError('LSCE diagnostics require unique VAL IDs')
    rows=_rows(f,ids)
    for r in rows.values():
        r['delta_area_ratio']=r['delta_norm']/r['area_norm'] if r['area_norm'] else None
        r['residual_ratio']=r['change_norm']/r['query_norm'] if r['query_norm'] else None
        if not r.get('ratio_defined',True):
            r['position_ratio']=r['centered_ratio']=None
    return rows


class Tracker:
    """After backward call before(), then call the returned closure after Adam."""
    def __init__(self,det):
        self.enc=det.semantic_cross_fusion.lsce_encoder
        self.arm=det.lsce_arm
        self.params=dict(self.enc.named_parameters())
        self.events={}
        self.last=0

    @torch.no_grad()
    def before(self,opt,u):
        if (not self.enc.training or (self.last and u!=self.last+1)
                or len(self.params)!=8 or any(g['weight_decay'] for g in opt.param_groups)):
            raise ValueError('LSCE TRAIN update sequence')
        self.last=u
        branch=self.enc.support
        support=branch.any(0)
        changed=branch & self.enc.changed.view(-1,1)
        self.note('support',support,u)
        self.note('changed_support',changed.any(0),u)
        before={k:p.clone() for k,p in self.params.items()}
        @torch.no_grad()
        def result():
            values={}
            for name,p in self.params.items():
                grad=p.grad
                delta=p-before[name]
                g=grad if grad is not None else torch.zeros_like(p)
                self.note('grad/'+name,g!=0,u)
                self.note('move/'+name,delta!=0,u)
                values[name]=(g,delta,grad is not None)
            w=self.enc.stem.weight
            g,d,ok=values['stem.weight']
            active=(g.view(64,-1)!=0).any(0)
            moved=(d.view(64,-1)!=0).any(0)
            moments=[(opt.state[w][k].view(64,-1)!=0).any(0) for k in ('exp_avg','exp_avg_sq')]
            if ((active&~support).any() or
                self.from_start and
                ((moved|moments[0]|moments[1]) & (self.events['support']==0)).any()):
                raise ValueError('unsupported LSCE column')
            for i,label in enumerate(('tl','tr','bl','br') if self.arm in ('h','hp') else ('p','x','y','xy')):
                values[label]=(g.chunk(4,1)[i],d.chunk(4,1)[i],ok)
            stats=torch.stack([torch.stack(((a!=0).sum().float(),(b!=0).sum().float(),a.norm(),b.norm()))
                               for a,b,_ in values.values()]).cpu().numpy()
            if not np.isfinite(stats).all():
                raise FloatingPointError('LSCE norm')
            bits=torch.stack([support,changed.any(0),active,moved,*moments]).cpu().numpy()
            return dict(stats={n:[values[n][2],int(t[0]),int(t[1]),float(t[2]),float(t[3])]
                               for n,t in zip(values,stats)},
                        columns={k:np.packbits(v).tobytes().hex() for k,v in
                                 zip(('support','changed','grad','move','m','v'),bits)})
        return result

    def note(self,k,mask,u):
        if k not in self.events:
            if not self.events:
                self.from_start=u==1
            self.events[k]=torch.zeros_like(mask,dtype=torch.int32)
        first=self.events[k]
        first.masked_fill_((first==0)&mask,u)

    def finish(self):
        if not self.from_start or self.last not in (650,10000):
            raise ValueError('Incomplete LSCE window')
        out={}
        for k,t in self.events.items():
            a=t.cpu().numpy()
            nz=a[a>0]
            out[k]=dict(count=len(nz),size=a.size,first=int(nz.min()) if len(nz) else None,
                        bitmap=np.packbits(a>0).tobytes().hex())
            if a.ndim==1 or k.endswith('/stem.weight'):
                cols=a.reshape(-1,a.shape[1] if a.ndim>1 else a.size)
                v=np.where(cols>0,cols,10001).min(0)
                out[k]['columns']=np.where(v==10001,0,v).tolist()
        start=out['move/out.weight']['first']
        if not start:
            raise ValueError('No LSCE output update')
        for event in ('grad','move'):
            for name in self.params:
                key=event+'/'+name
                step=out[key]['first']
                if not step or (name!='out.weight' and step<=start):
                    raise ValueError('LSCE propagation '+key)
            for i,block in enumerate(np.split(np.array(out[event+'/stem.weight']['columns']),4)):
                if bool(block.any())!=(self.arm!='l1' or i==0):
                    raise ValueError('LSCE block coverage '+event+str(i))
        return out

