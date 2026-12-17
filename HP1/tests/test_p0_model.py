"""Synthetic CPU acceptance. Run with CUDA_VISIBLE_DEVICES='' before Python."""
import copy
import os
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from models.CARD import CARD, partial_detach_feature
from models.transformer_decoder import DynamicSpeaker
from models.semantic_resnet import CNN, coordinates
from models.p0_pool import Average
from utils.a0_grid_counts import pair_counts
from utils.semantic_controls import a0_grid_configuration, build_control_models
from utils.p0_init import (ARMS, EXTRA, attach, bn_counts, bn_state, check_optimizer, named,
                           strict_load, update_probe, verify_initial, verify_live, digest)


def check(a,b,exact=True):
    assert a.dtype == b.dtype and a.shape == b.shape
    if exact:
        assert torch.equal(a,b)
    else:
        error = (a-b).abs().max().item()
        print('max absolute error', error, flush=True)
        assert torch.allclose(a,b,atol=1e-6,rtol=1e-4 if a.dtype == torch.double else 1e-5)


def build(ds='second_cc'):
    cfg = a0_grid_configuration('.', '.', ds, 1111, '11', {})
    cfg.model.num_semantic_classes = 8
    cfg.model.transformer_decoder.vocab_size = 956 if ds == 'second_cc' else 860
    return build_control_models(cfg, CARD, DynamicSpeaker)


def inputs(ds, n=2):
    second = ds == 'second_cc'
    a = torch.zeros(n,256,256,dtype=torch.long) if second else None
    b = torch.zeros(n,256,256,dtype=torch.long)
    b[-1,:120,:128] = 1
    b[-1,0,0] = -1
    grid = torch.stack([pair_counts(ds, a[i] if second else None, b[i]) for i in range(n)])
    pix = torch.randint(0,256,(n,2 if second else 1,3,256,256),dtype=torch.uint8)
    pix[-1,:,:,0,0] = 0
    return (torch.randn(n,1024,14,14), torch.randn(n,1024,14,14), a, b if second else None,
            torch.where(b>0,b+1,b) if second else b, None, grid, pix)


def capture(f):
    captured = {}
    original = f.attention.forward
    def call(q,k,v,**kwargs):
        result = original(q,k,v,**kwargs)
        captured.update(q=q.detach(), k=k.detach(), v=v.detach(), mask=kwargs['key_padding_mask'],
                        h=result[0].detach())
        return result
    return captured, patch.object(f.attention,'forward',side_effect=call)


class P0Model(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_available())
        torch.manual_seed(7)

    def test_legacy_training_and_singleton(self):
        for ds in ('second_cc','levir_mci'):
            x = inputs(ds)[:-1]
            singleton = inputs(ds,1)[:-1]
            seq = torch.randint(0,100,(2,7))
            records = []
            for arm in ('old','grid'):
                m,s = build(ds)
                if arm == 'grid':
                    attach(m,s,arm,ds,1111)
                    with self.assertRaises(ValueError):
                        m(*singleton)
                opt = torch.optim.Adam(list(named(m,s).values()), lr=4e-7)
                torch.manual_seed(1)
                f = m.semantic_cross_fusion
                obs, hook = capture(f)
                with hook, patch('models.semantic_resnet.coordinates',side_effect=AssertionError):
                    z,c,i = m(*x)[:3]
                loss,logits,_ = s._forward(z,seq,torch.ones_like(seq).float(),seq)
                total = loss + .001*c + .001*i
                total.backward()
                obs.update(z=z.detach(),gate=f.last_reliability_gate,logits=logits.detach(),
                           loss=torch.stack([loss,c,i,total]).detach(), rng=torch.get_rng_state())
                observed = {k:digest(v.grad) if v.grad is not None else None for k,v in named(m,s).items()}
                opt.step()
                updated = {k:digest(v) for k,v in named(m,s).items()}
                m.eval()
                s.eval()
                with torch.no_grad():
                    m.temp.fill_(.6)
                    state=torch.get_rng_state()
                    z,c,i=m(*singleton)[:3]
                    obs.update(single=z,con=c,text=s.sample(z,sample_max=1)[0],
                               single_logits=s._forward(z,seq[:1],torch.ones_like(seq[:1]).float())[1])
                    check(state,torch.get_rng_state())
                    if arm == 'grid':
                        self.assertFalse(m.loss_ind_applicable)
                        self.assertEqual(float(i),0)
                        self.assertEqual(float(m.p0_temp[1]),.5)
                        for key in ('single','single_logits','con'):
                            self.assertTrue(torch.isfinite(obs[key]).all())
                        with self.assertRaises(ValueError):
                            m(*singleton,semantic_pixels=inputs(ds,1)[-1])
                records.append((obs,observed,updated))
            self.assertEqual(records[0][1:],records[1][1:])
            for k,v in records[0][0].items():
                check(v,records[1][0][k])

    def test_shortcuts(self):
        from models.semantic_resnet import validate_shortcuts
        print('shortcut checks',validate_shortcuts('cpu'))

    def test_pool(self):
        for dtype in (torch.float,torch.double):
            x=torch.randn(2,3,16,16,dtype=dtype,requires_grad=True)
            dy=torch.randn(2,3,14,14,dtype=dtype)
            a=Average.apply(x)
            b=F.adaptive_avg_pool2d(x,(14,14))
            check(a,b)
            ga=torch.autograd.grad(a,x,dy)[0]
            check(ga,torch.autograd.grad(b,x,dy)[0],False)
            check(ga,torch.autograd.grad(Average.apply(x),x,dy)[0])
        direction=torch.randn_like(x)
        fd=((Average.apply(x+1e-6*direction)-Average.apply(x-1e-6*direction))*dy).sum()/2e-6
        check(fd,(ga*direction).sum(),False)
        self.assertTrue(torch.autograd.gradcheck(Average.apply,(x[:1,:1],),atol=1e-6,rtol=1e-4))

    def test_layout_and_ignore(self):
        m,s=build('levir_mci')
        attach(m,s,'grid','levir_mci',1111)
        f=m.eval().semantic_cross_fusion
        with torch.no_grad():
            eye=torch.eye(512)
            f.attention.in_proj_weight.copy_(eye.repeat(3,1))
            f.attention.out_proj.weight.copy_(eye)
            f.fallback_token.zero_()
            content=torch.zeros(1,196,512)
            content[0,0,1]=1.
            content[0,-1,1]=-1.
            valid=torch.zeros(1,196,dtype=torch.bool)
            valid[:,[0,-1]]=True
            q=torch.zeros_like(content)
            q[:,:,0]=40.
            def run(t):
                return f._sparse_semantic_context(q,t,valid,local_valid_mask=valid)[0]
            flipped=content.flip(1)
            check(run(content),run(content))
            check(run(content),run(flipped),False)
            f.p0_arm='grid_pos'
            delta=(run(content)-run(flipped)).abs().max().item()
            print('layout delta',delta)
            self.assertGreater(delta,1e-3)
            q.zero_()
            check(run(content),run(flipped),False)
            valid.fill_(False)
            a=run(content)
            with patch('models.semantic_resnet.coordinates',return_value=torch.ones(196,512)):
                check(a,run(content))
            self.assertGreater((a-run(content+1)).abs().max().item(),.01)
            maps=torch.full((1,256,256),-1,dtype=torch.long)
            maps[0,1,1]=1
            for background in (-1,0):
                grid=pair_counts('levir_mci',None,maps[0]).unsqueeze(0)
                obs,hook=capture(f)
                with hook:
                    f(q,semantic_diff=maps,grid_counts=grid,detach_ratio=.5)
                table=f.class_embedding(torch.tensor([0,1]))
                tab=f.diff_projection(torch.cat((table[[0,0]],table,(table-table[0]).abs()),1))
                check(f.p0_summary[0],tab[1],False)
                self.assertEqual(f.grid_diagnostics['has'].item(),True)
                self.assertEqual(f.grid_diagnostics['nearest_coverage'].item(),0.)
                if background == -1:
                    self.assertTrue(obs['mask'][0,:196].all())
                else:
                    self.assertEqual(f.grid_diagnostics['coverage'].item(),1/65536.)
                    check(obs['k'][0,0],(323*tab[0]+tab[1])/324+coordinates('cpu')[0],False)
                maps[0].clamp_(min=0)


    def test_four_arms(self):
        from torchvision.models import resnet101
        template=resnet101(pretrained=False).state_dict()
        template['conv1.weight'].fill_(.0003)
        template['bn1.running_mean'].fill_(.0007)
        template['bn1.running_var'].fill_(.9)
        del template['bn1.num_batches_tracked']
        for ds in ('second_cc','levir_mci'):
            records={}
            x=inputs(ds)
            for arm in ARMS:
                m,s=build(ds)
                state=torch.get_rng_state()
                records[arm]=attach(m,s,arm,ds,1111,template if arm in CNN else None)
                check(state,torch.get_rng_state())
                f=m.semantic_cross_fusion
                if arm in CNN:
                    check(f.p0_encoder.conv1.weight,template['conv1.weight'])
                    check(f.p0_encoder.bn1.running_var,template['bn1.running_var'])
                    self.assertEqual(f.p0_encoder.filled,['bn1.num_batches_tracked'])
                opt=torch.optim.Adam([p for p in named(m,s).values() if p.requires_grad],lr=4e-7)
                check_optimizer(m,s,opt)
                verify_live(m,s,records[arm])
                obs,hook=capture(f)
                torch.manual_seed(11)
                data=x if arm in CNN else x[:-1]
                with hook:
                    z=m(*data)[0]
                check(f.p0_q[0],z[0])
                self.assertEqual(f.last_reliability_gate[0].item(),0.)
                if arm=='grid':
                    gate=f.last_reliability_gate
                    summary=f.p0_summary
                    q=f.p0_q
                check(gate,f.last_reliability_gate)
                check(summary,f.p0_summary)
                check(q,f.p0_q)
                check(obs['k'],obs['v'])
                if arm in CNN:
                    self.assertEqual(set(bn_counts(m).values()),{x[-1].size(1)})
                if arm.endswith('_pos'):
                    check(obs['mask'],base['mask'])
                    check(obs['k'][196:],base['k'][196:])
                    valid=~obs['mask'][:,:196].T
                    pos=coordinates('cpu')
                    check(pos.norm(dim=1),torch.full((196,),1.6),False)
                    self.assertAlmostEqual(pos.mean(0).norm().item(),1.43952,5)
                    check(obs['k'][:196],base['k'][:196]+pos[:,None,:]*valid[:,:,None])
                    self.assertEqual(bn_state(m),bn)
                    check(torch.get_rng_state(),rng)
                else:
                    base,bn,rng=obs,bn_state(m),torch.get_rng_state()
                if arm=='rn101':
                    (z*torch.randn_like(z)).sum().backward()
                    probe=update_probe(m,s,opt)
                    opt.step()
                    evidence=probe()
                    print(ds,'CNN updated',sum(v['updated'] for k,v in evidence.items() if k.startswith(EXTRA)))
                    del probe
                    opt.zero_grad()
                del z,opt
                m.eval()
                f.p0_diagnostics=True
                before=bn_state(m)
                with torch.no_grad():
                    z=m(*data)[0]
                    captured=f.grid_diagnostics
                    mass=captured['local_mass']+captured['global_mass']+captured['fallback_mass']
                    check(mass,torch.ones_like(mass),False)
                    if arm in CNN:
                        one=tuple(None if t is None else t[-1:] for t in data)
                        m(*one)
                        self.assertFalse(m.loss_ind_applicable)
                        self.assertEqual(before,bn_state(m))
                strict_load(m,s,m.state_dict(),s.state_dict())
                del m,s,f
            expected=copy.deepcopy(records)
            verify_initial(records,expected)
            for mutate in ('missing','extra','rename','projection','bn','common','xavier','wrong_arm'):
                bad=copy.deepcopy(records)
                extra=bad['rn101']['extra']
                key=EXTRA+'projection.weight'
                if mutate=='missing':
                    extra.pop(key)
                elif mutate=='extra':
                    extra['unexpected']=extra[key]
                elif mutate=='rename':
                    extra['replacement']=extra.pop(key)
                elif mutate=='wrong_arm':
                    bad['rn101']=bad['rn101_pos']
                else:
                    corrupt={'projection':extra[key],'bn':extra[EXTRA+'bn1.num_batches_tracked'],
                             'common':bad['grid']['common']['detector.temp'],
                             'xavier':extra[EXTRA+'conv1.weight']}[mutate]
                    corrupt['sha256']='0'*64
                with self.assertRaises(ValueError):
                    verify_initial(bad,expected)

    def test_gate_and_content(self):
        from torchvision.models import resnet101
        template=resnet101(pretrained=False).state_dict()
        for ds in ('second_cc','levir_mci'):
            m,s=build(ds)
            attach(m,s,'rn101',ds,1111,template)
            f=m.semantic_cross_fusion
            q=torch.randn(2,196,512,requires_grad=True)
            _,_,a,b,d,_,counts,pix=inputs(ds)
            def run(c=counts,p=pix):
                return f(q,a,b,semantic_diff=d,grid_counts=c,semantic_pixels=p,detach_ratio=.5)
            with torch.no_grad():
                f.eval()
                obs,hook=capture(f)
                with hook:
                    z=run()
                gate=f.last_reliability_gate
                alt,hook=capture(f)
                with hook:
                    run(p=255-pix)
                check(gate,f.last_reliability_gate)
                self.assertFalse(torch.equal(obs['k'][:196],alt['k'][:196]))
                self.assertFalse(torch.equal(obs['k'][196],alt['k'][196]))
                other,hook=capture(f)
                with hook:
                    run(c=counts.flip(0))
                check(gate.flip(0).eq(0),f.last_reliability_gate.eq(0))
                check(obs['k'],other['k'])
                check(z.flip(0),f(q.flip(0),None if a is None else a.flip(0),
                      None if b is None else b.flip(0),semantic_diff=d.flip(0),
                      grid_counts=counts.flip(0),semantic_pixels=pix.flip(0),detach_ratio=.5),False)
                check(z[0],q[0])
                z_single=f(q[:1],None if a is None else a[:1],None if b is None else b[:1],
                           semantic_diff=d[:1],grid_counts=counts[:1],semantic_pixels=pix[:1],detach_ratio=.5)
                check(z_single[0],z[0])
                # Same nonempty row, different companion. Training BN can change content.
                f.train()
                obs,hook=capture(f)
                with hook:
                    run()
                alt,hook=capture(f)
                changed=pix.clone()
                changed[0].zero_()
                with hook:
                    run(p=changed)
                self.assertFalse(torch.equal(obs['k'][:196,1],alt['k'][:196,1]))
                self.assertEqual(set(bn_counts(m).values()),{2*pix.size(1)})
            f.eval()
            parts=[]
            def detach(t,r):
                out=partial_detach_feature(t,r)
                parts.append((t,out))
                return out
            with patch('models.CARD.partial_detach_feature',side_effect=detach):
                z=run()
            self.assertEqual(len(parts),3)
            (empty,)=torch.autograd.grad(z[0].sum(),(q,),retain_graph=True)
            check(empty[0],torch.ones_like(q[0]))
            grads=torch.autograd.grad(z[0].sum(),[p for p in f.parameters() if p.requires_grad],
                                      allow_unused=True,retain_graph=True)
            self.assertTrue(all(g is None or not g.any() for g in grads))
            loss=(z*torch.randn_like(z)).sum()
            for before,after in parts[1:]:
                g1,g2=torch.autograd.grad(loss,(before,after),retain_graph=True)
                check(g1,.5*g2)
                self.assertGreater(g1.abs().max().item(),0)
            table,local=parts[1][1],parts[2][1]
            targets=[f.diff_projection.weight,f.class_embedding.weight,f.p0_encoder.projection.weight]
            gt,gl=torch.autograd.grad(loss,(table,local),retain_graph=True)
            def branch(t,g):
                return torch.autograd.grad(t,targets,g,allow_unused=True,retain_graph=True)
            summary=branch(table,gt)
            content=branch(local,gl)
            both=torch.autograd.grad(loss,targets)
            self.assertIsNone(summary[2])
            self.assertIsNone(content[1])
            self.assertEqual(content[0] is None,ds=='levir_mci')
            for a1,a2,total in zip(summary,content,both):
                check(total,(0 if a1 is None else a1)+(0 if a2 is None else a2),False)
            del m,s,f,parts,z,loss

