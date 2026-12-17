"""LSCE C03-C09 synthetic CPU tests. Run from the deployment code root."""
import copy
import os
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from models.CARD import CARD,partial_detach_feature
from models.lsce import ARMS,WIDTH,HAAR,CAP,Encoder,encode,quadrants
from models.semantic_resnet import coordinates
from models.transformer_decoder import DynamicSpeaker
from utils.a0_grid_counts import pair_counts
from utils.semantic_controls import a0_grid_configuration,build_control_models
from utils.lsce_init import (Tracker,EXTRA,check_optimizer,verify_initial,verify_live,named,
                             digest,mapping,diagnostic_rows,rng)
from utils.p0_init import attach as baseline
from utils.utils import decode_sequence_transformer


def close(x,y,key):
    diff=(x-y).abs()
    bad=(diff>1e-6+1e-5*y.abs())|~torch.isfinite(diff)
    print(key,'max',diff.max().item(),'scale',y.abs().max().item(),'index',diff.argmax().item(),
          'violations',int(bad.sum()),'nonfinite',int((~torch.isfinite(diff)).sum()),flush=True)
    assert x.shape==y.shape and not bad.any()


def build(ds,arm):
    cfg=a0_grid_configuration('.','.',ds,1111,'11',{})
    cfg.model.num_semantic_classes=8
    cfg.model.transformer_decoder.vocab_size=956 if ds=='second_cc' else 860
    if arm in ARMS:
        cfg.train.pop('a0_grid_group')
        cfg.train.protocol_id='a0_lsce_20261216_v2_1'
        cfg.train.lsce_arm=arm
        cfg.train.lsce_stage='trial'
    d,s=build_control_models(cfg,CARD,DynamicSpeaker)
    if arm not in ARMS:
        baseline(d,s,arm,ds,1111)
    return d,s


def data(ds,b,first=None):
    a=(first if first is not None else torch.zeros_like(b)) if ds=='second_cc' else None
    diff=b if a is None else torch.where((a<0)|(b<0),-1*torch.ones_like(b),(b+1)*(a!=b))
    def counts(m):
        return torch.stack([pair_counts(ds,None if a is None else a[i],x,grid=(m,m)) for i,x in enumerate(b)])
    return dict(semantic_before=a,semantic_after=b if a is not None else None,
                semantic_diff=diff,grid_counts=counts(14),subgrid_counts=counts(28))


def fuse(f,q,x):
    return f(q,x['semantic_before'],x['semantic_after'],semantic_diff=x['semantic_diff'],
             grid_counts=x['grid_counts'],subgrid_counts=x['subgrid_counts'],detach_ratio=.5)


def capture(f,obs):
    original=f.attention.forward
    def inner(q,k,v,**kw):
        obs.update(q=q.detach(),k=k.detach(),v=v.detach(),padding=kw['key_padding_mask'])
        return original(q,k,v,**kw)
    return patch.object(f.attention,'forward',side_effect=inner)


class LSCE(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_available())
        self.assertIn(os.environ.get('CUDA_VISIBLE_DEVICES'),('',None))
        torch.manual_seed(73)

    def test_C03(self):
        def inputs(x,n):
            return torch.stack((n-x,x),-1)
        n=torch.tensor([[4]*4]*3+[[81,90,90,100],[1,0,1,2],[0]*4,[0,0,0,1]])
        x=torch.tensor([[0,4,0,4],[4,0,4,0],[2,2,2,2],[81,90,90,100],[0,0,0,2],[0]*4,[0,0,0,1]])
        c=inputs(x,n)
        z=encode(c,'l2').view(-1,4,2)
        self.assertEqual(z[:,:,1].tolist(),[[.5,.5,0,0],[.5,-.5,0,0],[.5,0,0,0],
            [1,0,0,0],[.5,.5,.25,.25],[0]*4,[1,0,0,0]])
        self.assertTrue(torch.equal(encode(c.flip(-1),'l3').view_as(z),z.flip(-1)))
        for order,sign in (([1,0,3,2],[1,-1,1,-1]),([2,3,0,1],[1,1,-1,-1])):
            self.assertTrue(torch.equal(encode(c[:,order],'l2').view_as(z),z*torch.tensor(sign)[None,:,None]))
        B=torch.tensor(HAAR).float()/2
        h=encode(c,'h').view_as(z)
        w=n.float()/n.sum(1,keepdim=True).clamp_min(1)
        u=h-2*(w-.25).unsqueeze(-1)*z[:,:1]
        close(B@u,z,'u')
        self.assertEqual(u[4,:,1].tolist(),[0,.25,0,.75])
        self.assertFalse(torch.allclose(B@(u*(n>0).unsqueeze(-1)),z))
        shift=(2*B@w.unsqueeze(-1))*z[:,:1]
        shift[:,0]=0
        close(B@h-z,shift,'H bias')
        v=torch.randint(0,3,(196,4,6,6))
        zz=encode(v.flatten(2),'l2').view(196,4,6,6)
        self.assertTrue(torch.equal(zz.transpose(-1,-2),encode(v.transpose(-1,-2).flatten(2),'l2').view_as(zz)))
        self.assertLessEqual(zz[:,1:].abs().max(),.5)
        self.assertLess(zz[:,1:].sum((2,3)).abs().max(),1e-6)
        sizes=quadrants(torch.tensor(CAP).view(1,784,1))[0,:,:,0]
        mask=(sizes==sizes[:,:1]).all(1).float().view(1,1,14,14)
        self.assertEqual([int((F.max_pool2d(1-mask,2*i+1,1,i)==0).sum()) for i in range(3)],[100,9,1])
        d,_=build('levir_mci','l2')
        f=d.semantic_cross_fusion.eval()
        b=torch.zeros(1,256,256,dtype=torch.long)
        b[0,1,1]=1
        xx=data('levir_mci',b)
        fuse(f,torch.randn(1,196,512),xx)
        self.assertEqual(f.last_change_coverage.item(),1/65536)
        self.assertGreater(f.last_reliability_gate.item(),0)
        self.assertEqual(f.grid_diagnostics['nearest_coverage'].item(),0)
        self.assertEqual(encode(quadrants(xx['subgrid_counts']),'l2')[0,0,1],torch.tensor(1/324))

    @torch.no_grad()
    def test_C04(self):
        q=torch.randn(1,196,512)
        samples=[]
        for pattern in ((1,3,1,3),(3,1,3,1)):
            b=torch.full((1,256,256),-1,dtype=torch.long)
            for j,count in enumerate(pattern):
                r,c=36+j//2*9,36+j%2*9
                b[0,r,c:c+4]=0
                b[0,r,c+4-count:c+4]=1
            b[0,36,54]=0
            samples.append(data('levir_mci',b))
        self.assertTrue(torch.equal(samples[0]['grid_counts'],samples[1]['grid_counts']))
        for arm in ARMS:
            d,_=build('levir_mci',arm)
            f=d.semantic_cross_fusion.eval()
            e=f.lsce_encoder
            e.stem.weight.zero_()
            e.stem.weight[0,4]=1
            if arm=='h':
                e.stem.weight.copy_(mapping(e.stem.weight))
            for block in e.blocks:
                block.conv.weight.zero_()
            e.blocks[0].conv.weight[1,0,1,0]=1
            e.out.weight[0,0]=e.out.weight[1,1]=1
            obs=[]
            for sample in samples:
                rec={}
                with capture(f,rec):
                    fuse(f,q,sample)
                rec.update(delta=f.lsce_delta,area=f.lsce_area,gate=f.last_reliability_gate)
                obs.append(rec)
            a,b=obs
            for k in ['area','gate','padding','q']:
                self.assertTrue(torch.equal(a[k],b[k]))
            if arm=='l1':
                self.assertTrue(torch.equal(a['k'],b['k']))
                continue
            self.assertEqual([v['delta'][0,30,0].item() for v in obs],[.25,-.25])
            self.assertNotEqual(a['delta'][0,31,1],b['delta'][0,31,1])
            for k in ['k','v']:
                change=a[k]-b[k]
                self.assertEqual(len(change),198)
                close(change[[30,31]],(a['delta']-b['delta']).transpose(0,1)[[30,31]],'local')
                close(change[196],(a['delta']-b['delta']).mean(1),'global')
                self.assertFalse(change[197].any())

    @torch.no_grad()
    def test_C05(self):
        for arm in ARMS:
            e=Encoder(3,arm)
            mask=torch.ones(1,196,dtype=torch.bool)
            x=torch.zeros(1,196,12)
            x[0,90,0]=1
            for block in e.blocks:
                block.norm.bias.fill_(.5)
            def run(t):
                return list(e.layers(t,mask))[-1]
            response=(run(x)-run(x*0)).abs().sum(2).view(14,14)
            self.assertEqual(int((response!=0).sum()),25)
            mask[0,90]=False
            self.assertTrue(torch.equal(run(x),run(x*0)))
            self.assertFalse(run(x)[0,90].any())
            for block in e.blocks:
                block.norm.bias.zero_()
            self.assertFalse(run(x).any())
            with self.assertRaises(ValueError):
                e(torch.zeros(1,784,3,dtype=torch.int32),mask)
            d,_=build('levir_mci',arm)
            f=d.semantic_cross_fusion.eval()
            b=torch.zeros(3,256,256,dtype=torch.long)
            b[0]=-1
            b[2,0,0]=-1
            b[2,1,1]=1
            q=torch.randn(3,196,512)
            f.lsce_encoder.out.weight.fill_(1)
            for size in (1,3):
                obs={}
                with capture(f,obs):
                    z=fuse(f,q[:size],data('levir_mci',b[:size]))
                self.assertTrue(torch.equal(z[:2],q[:size][:2]))
                self.assertFalse(f.last_reliability_gate[:2].any())
                self.assertFalse(f.lsce_delta[:,0][[0,-1]].any())
                self.assertTrue(torch.equal(obs['k'][196],(f.lsce_area+f.lsce_delta).mean(1)))

    def test_C06_public(self):
        for ds,k in WIDTH.items():
            seq=torch.randint(5,50,(2,7))
            x=torch.randn(2,1024,14,14)
            y=torch.randn_like(x)
            a=torch.randint(0,6,(2,256,256))
            b=torch.randint(0,6 if k==36 else 3,a.shape)
            inputs=data(ds,b,a)
            refs={}
            for arm in ('grid','grid_pos',*ARMS):
                d,s=build(ds,arm)
                f=d.semantic_cross_fusion
                opt=torch.optim.Adam(list(named(d,s).values()),lr=4e-7)
                check_optimizer(d,s,opt)
                obs={}
                grid={key:val for key,val in inputs.items() if key!='subgrid_counts' or arm in ARMS}
                torch.manual_seed(823)
                with capture(f,obs):
                    z,c,i=d(x,y,**grid)[:3]
                loss,logits,_=s._forward(z,seq,torch.ones_like(seq).float(),seq)
                total=loss+.001*c+.001*i
                total.backward()
                obs.update(z=z.detach(),gate=f.last_reliability_gate,logits=logits.detach(),
                           loss=torch.stack([loss,c,i,total]).detach(),rng=torch.get_rng_state())
                if arm in ARMS:
                    obs['area']=f.lsce_area
                    tr=Tracker(d)
                    post=tr.before(opt,1)
                else:
                    obs['area']=obs['k'][:196].transpose(0,1)
                    if arm=='grid_pos':
                        # Both baselines use the same area, before positional addition.
                        obs['area']=refs['grid']['area']
                obs['grad']={n:digest(p.grad) if p.grad is not None else None for n,p in named(d,s).items()
                             if not n.startswith(EXTRA)}
                opt.step()
                obs['after']={n:digest(p) for n,p in named(d,s).items() if not n.startswith(EXTRA)}
                if arm in ARMS:
                    first=post()
                    self.assertGreater(first['stats']['out.weight'][2],0)
                    self.assertEqual(first['stats']['stem.weight'][1],0)
                    for key,v in refs['grid_pos' if arm=='l3' else 'grid'].items():
                        self.assertTrue(v==obs[key] if isinstance(v,dict) else torch.equal(v,obs[key]),(arm,key))
                else:
                    refs[arm]=obs
                del d,s,opt,z,c,i,loss,total,logits,f

    def test_C06_proxy(self):
        d,_=build('levir_mci','l2')
        f=d.semantic_cross_fusion.eval()
        nn.init.normal_(f.lsce_encoder.out.weight,std=.02)
        q=torch.randn(2,196,512)
        xx=data('levir_mci',torch.randint(0,3,(2,256,256)))
        params=[f.diff_projection.weight,f.class_embedding.weight,f.lsce_encoder.out.weight]
        def parts(pd):
            captured=[]
            def record(x,r):
                y=pd(x,r)
                captured.append(y)
                return y
            with patch('models.CARD.partial_detach_feature',side_effect=record):
                fuse(f,q,xx)
            self.assertEqual(len(captured),3)
            table,delta=captured[1:]
            c=xx['grid_counts'].float()
            w=c/c.sum(-1,keepdim=True)
            t=c.sum(1)
            t[:,0]=0
            summary=(t/t.sum(-1,keepdim=True))@table
            content=w@table+delta
            self.assertTrue(torch.equal(summary,f.lsce_summary))
            self.assertTrue(torch.equal(content,f.lsce_area+f.lsce_delta))
            return [torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
                    for loss in (content.mean(),summary.mean(),content.mean()+summary.mean())]
        refs=parts(lambda x,r:x)
        vals=parts(partial_detach_feature)
        for got,ref in zip(vals,refs):
            for x,y in zip(got,ref):
                if x is not None:
                    self.assertTrue(torch.equal(x,.5*y))
                    self.assertTrue(x.any())
        for a,b,c in zip(*vals):
            close(a+(b if b is not None else 0),c,'partial sum')
        # Also retain the large unnormalized sum probe in FP64. Separate
        # reductions of the embedding gradient can cancel strongly in FP32.
        emb=f.class_embedding.weight.detach().double().requires_grad_()
        W=f.diff_projection.weight.detach().double().requires_grad_()
        a=emb[0:1].expand(3,-1)
        b=emb[:3]
        table=partial_detach_feature(F.linear(torch.cat((a,b,(b-a).abs()),1),W),.5)
        c=xx['grid_counts'].double()
        freq=c.sum(1)
        freq[:,0]=0
        L=((c/c.sum(-1,keepdim=True))@table).sum()
        G=((freq/freq.sum(-1,keepdim=True))@table).sum()
        aa,bb,both=[torch.autograd.grad(obj,(emb,W),retain_graph=True) for obj in (L,G,L+G)]
        for x1,x2,total in zip(aa,bb,both):
            close(x1+x2,total,'unscaled partial sum FP64')
            self.assertLess((x1+x2-total).abs().max().item(),1e-9)
        x=torch.randn(7,dtype=torch.double,requires_grad=True)
        direction=torch.randn_like(x)
        def proxy(z):
            return (.5*z+.5*x.detach()).sin().sum()
        e=1e-6
        numeric=(proxy(x+e*direction)-proxy(x-e*direction))/(2*e)
        analytic=torch.autograd.grad(partial_detach_feature(x,.5).sin().sum(),x)[0]@direction
        print('proxy',float((numeric-analytic).detach().abs()))
        self.assertLessEqual((numeric-analytic).abs(),1e-7+1e-5*analytic.abs())
        block=f.lsce_encoder.blocks[0].double()
        z=torch.randn(1,64,4,4,dtype=torch.double,requires_grad=True)
        v=torch.randn_like(z)
        mask=torch.ones(1,1,4,4,dtype=torch.bool)
        slope=(torch.autograd.grad(block(z,mask).sum(),z)[0]*v).sum()
        numeric=((block(z+v*e,mask)-block(z-v*e,mask))/(2*e)).sum()
        print('conv',float((numeric-slope).detach().abs()))
        self.assertLessEqual((numeric-slope).abs(),1e-7+1e-5*slope.abs())

    @torch.no_grad()
    def test_C07(self):
        q=torch.randn(2,196,512)
        b=torch.zeros(2,256,256,dtype=torch.long)
        b[:,0,0]=-1
        b[:,1,1]=1
        xx=data('levir_mci',b)
        out=torch.randn(512,64,1,1)*.01
        obs=[]
        for arm in ('l2','l3'):
            d,_=build('levir_mci',arm)
            f=d.semantic_cross_fusion.eval()
            f.lsce_encoder.out.weight.copy_(out)
            f.gamma.zero_()
            keys=list(f.state_dict())
            before=rng()
            rec={}
            with capture(f,rec):
                z=fuse(f,q,xx)
            self.assertTrue(torch.equal(z,q+f.last_reliability_gate.view(-1,1,1)*(f.norm(q)-q)))
            f.lsce_diagnostics=True
            self.assertTrue(torch.equal(z,fuse(f,q,xx)))
            rows=diagnostic_rows(f,['x','y'])
            self.assertNotIn('grad',rows['x'])
            self.assertEqual(before,rng())
            self.assertEqual(keys,list(f.state_dict()))
            rec.update(g=f.last_reliability_gate,a=f.lsce_area,delta=f.lsce_delta)
            obs.append(rec)
        for key,v in obs[0].items():
            newer=obs[1][key]
            if key in ('k','v'):
                self.assertTrue(torch.equal(v[196:],newer[196:]))
                expected=coordinates(q.device).unsqueeze(1)*(~obs[0]['padding'][:,:196]).T.unsqueeze(-1)
                close(newer[:196]-v[:196],expected,'position')
            else:
                self.assertTrue(torch.equal(v,newer))


    def test_C08_mapping(self):
        for ds,k in WIDTH.items():
            common=build(ds,'grid')[0].p0_initial['common']
            records={}
            for arm in ARMS:
                d,s=build(ds,arm)
                records[arm]=d.lsce_initial
                if arm=='h':
                    h=d.semantic_cross_fusion.lsce_encoder
                if arm=='l2':
                    z=d.semantic_cross_fusion.lsce_encoder
            self.assertTrue(verify_initial(records,common))
            old,_=build(ds,'grid')
            with self.assertRaises(ValueError):
                old.load_state_dict(d.state_dict(),strict=False)
            with self.assertRaises(ValueError):
                verify_live(d,s,records['l2'])
            self.assertEqual(sum(p.numel() for p in z.parameters()),115968 if k==36 else 107520)
            opt=torch.optim.Adam(list(named(d,s).values()))
            params=opt.param_groups[0]['params']
            params.append(params[0])
            with self.assertRaises(ValueError):
                check_optimizer(d,s,opt)
            params.pop()
            params.pop()
            with self.assertRaises(ValueError):
                check_optimizer(d,s,opt)
            for typ in ('missing','more','transpose','swap','base','reset','arm'):
                bad=copy.deepcopy(records)
                e=bad['h']['extra']
                w=z.stem.weight.detach().view(64,4,-1).double()
                B=torch.tensor(HAAR).double()/2
                if typ=='missing':
                    e.pop(EXTRA+'out.weight')
                elif typ=='more':
                    e['extra']={}
                elif typ=='transpose':
                    e[EXTRA+'stem.weight']['sha256']=digest((B@w).float())
                elif typ=='swap':
                    e[EXTRA+'stem.weight']['sha256']=digest((B.T@w).float()[:,[1,0,2,3]])
                elif typ=='base':
                    bad['h']['source']['base']='bad'
                elif typ=='arm':
                    bad['h']['arm']='l3'
                else:
                    e[EXTRA+'out.weight']['sha256']=digest(torch.ones_like(z.out.weight))
                with self.assertRaises(ValueError):
                    verify_initial(bad,common)
            # Compare across representations with an identical upstream signal.
            mask=torch.ones(1,196,dtype=torch.bool)
            labels=torch.arange(196*4).reshape(1,196,4)%k
            mono=F.one_hot(labels,k)
            mixed=quadrants(torch.tensor(CAP).view(1,784,1))
            for mode in ('equal','mixed','ignore'):
                counts=mono*(mixed if mode!='equal' else 4)
                if mode=='ignore':
                    counts[:,5,1]=0
                    counts[:,7]=0
                    mask[:,7]=False
                x=encode(counts,'h')
                y=encode(counts,'l2')
                sizes=counts.sum(-1)
                w=sizes.float()/sizes.sum(-1,keepdim=True).clamp_min(1)
                u=x.view_as(counts)-2*(w-.25).unsqueeze(-1)*y[:,:,:k].unsqueeze(2)
                close((B.float()@u).flatten(2),y,mode+' u')
                raw=list(h.layers(x,mask))
                transformed=list(h.layers(u.flatten(2),mask))
                corrected=list(z.layers(y,mask))
                shift=(B.float()@x.view_as(counts)).flatten(2)-y
                expected=z.stem(shift.transpose(1,2).reshape(1,-1,14,14))*mask.view(1,1,14,14)
                close(raw[0]-corrected[0],expected,'mixed stem')
                equal=(sizes==sizes[:,:,:1]).all(-1).view(1,1,14,14)
                for i in range(3):
                    good=F.max_pool2d((~equal).float(),2*i+1,1,i)==0
                    close(raw[i]*good,corrected[i]*good,mode+' layer '+str(i))
                    close(transformed[i],corrected[i],mode+' u layer '+str(i))
                if mode=='equal':
                    g=torch.randn_like(raw[-1])/196
                    a=torch.autograd.grad(raw[-1],h.out.weight,g)[0]
                    b=torch.autograd.grad(corrected[-1],z.out.weight,g)[0]
                    close(a,b,'output gradient')
            tiny=torch.zeros_like(z.stem.weight)
            tiny[0,0]=2**-30
            tiny[0,k]=.125
            mapped=mapping(tiny)
            out=mapped[0,::k].sum()*.5
            self.assertEqual(out.item(),0)
            close(out,tiny[0,0,0,0],'rounding')

    def test_C08_update(self):
        for ds,k in WIDTH.items():
            for arm in ARMS:
                d,s=build(ds,arm)
                f=d.semantic_cross_fusion
                e=f.lsce_encoder
                tr=Tracker(d)
                opt=torch.optim.Adam(e.parameters(),lr=.0002)
                b=torch.randint(0,6 if k==36 else 3,(2,256,256))
                a=torch.randint(0,6,b.shape)
                xx=data(ds,b,a)
                q=torch.randn(2,196,512)
                for step in (1,2):
                    opt.zero_grad()
                    v=fuse(f,q,xx)
                    (v*torch.randn_like(v)).sum().backward()
                    post=tr.before(opt,step)
                    opt.step()
                    row=post()
                    for name in tr.params:
                        _,nz,move,*_=row['stats'][name]
                        live=step==2 or name=='out.weight'
                        self.assertEqual(nz>0,live)
                        self.assertEqual(move>0,live)
                    self.assertTrue(e.support[:,:k].all())
                    self.assertEqual(bool(e.support[:,k:].all()),arm!='l1')
                if arm=='l1':
                    self.assertFalse(opt.state[e.stem.weight]['exp_avg_sq'][:,k:].any())
                old=copy.deepcopy(tr.events)
                f.eval()
                f.lsce_diagnostics=True
                with torch.no_grad():
                    fuse(f,q,xx)
                    diagnostic_rows(f,['1','2'])
                with self.assertRaises(ValueError):
                    tr.before(opt,3)
                self.assertTrue(all(torch.equal(old[n],v) for n,v in tr.events.items()))
        w=nn.Parameter(torch.zeros(2))
        opt=torch.optim.Adam([w])
        for i in (1,2):
            opt.zero_grad()
            (w[0]+w[1]*(2-i)-w[0]*(2-i)).backward()
            self.assertEqual(w.grad.tolist(),[i-1,2-i])
            old=w.detach().clone()
            opt.step()
            self.assertEqual((w!=old).tolist(),[i==2,True])

    @torch.no_grad()
    def test_C09_stop(self):
        _,s=build('levir_mci','h')
        s.eval()
        s.lsce_trace=True
        n=s.seq_length
        def sample(steps):
            def core(ids,masks,enc,**kw):
                scores=torch.zeros(len(ids),n,9)
                scores[:,:,5]=1
                for i,t in enumerate(steps):
                    if t<=n:
                        scores[i,t-1,3]=2
                return scores,None
            with patch.object(s.core,'forward',side_effect=core),patch.object(s.logit,'forward',side_effect=lambda v:v):
                ids=s.sample(torch.randn(len(steps),196,512),sample_max=1)[0]
            texts=decode_sequence_transformer({5:'road'},ids[:,1:])
            return s.lsce_choices,s.lsce_logits,texts
        steps=[2,7,n+1]
        a,b,c=sample(steps)
        for i,step in enumerate(steps):
            x,y,z=sample([step])
            length=min(n,step)
            self.assertTrue(torch.equal(a[i,:length],x[0]))
            self.assertTrue(torch.equal(b[i,:length],y[0]))
            self.assertEqual(c[i],z[0])
            self.assertEqual((x[0]==3).nonzero().flatten().tolist(),[step-1] if step<=n else [])
            self.assertEqual(len(z[0].split()),length-1)
