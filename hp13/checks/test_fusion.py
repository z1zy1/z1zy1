"""Independent CPU calculations on local operators and synthetic masks."""
import unittest
import numpy as np
import torch
from torch import nn

from ..design import Key, SWITCH, WIDTH
from ..model import Model, fusion, encode
from ..training import check_objective, check_projection, observation_sources
from .test_model import batch, fixture


def close(actual,expected):
    torch.testing.assert_allclose(actual.double(),expected.double(),atol=1.e-6,rtol=1.e-5)


class ControlledCore(nn.Module):
    """Checks the teacher-forcing interface without running a decoder."""
    def __init__(self,seq,z):
        super().__init__()
        self.seq,self.z = seq,z

    def forward(self,seq,mask,encoder_output,diagonal_mask):
        if not (torch.equal(seq,self.seq) and torch.equal(mask,(seq!=0).float())
                and encoder_output is self.z and diagonal_mask is True):
            raise ValueError('teacher interface')
        return encoder_output[:,:len(seq[0]),:].contiguous(),None


class FusionBoundary(unittest.TestCase):
    def test_integer_marginals(self):
        for k in WIDTH.values():
            fine = torch.zeros(1,3,4,k,dtype=torch.int32)
            fine[0,0,:,0] = torch.tensor([72,83,90,95])
            fine[0,0,:,-1] = torch.tensor([9,7,0,5])
            fine[0,1,:,0] = 81
            c = fine.long()
            n = c.sum(3,keepdim=True)
            counts = c.sum(2,keepdim=True)
            area = n.sum(2,keepdim=True)
            for mode in ('joint','pool'):
                num = 2*c if mode=='joint' else 2*n*counts
                den = area if mode=='joint' else area.square()
                self.assertTrue(torch.equal(num.sum(3,True)*area,2*n*den))
                self.assertTrue(torch.equal(num.sum(2,True)*area,2*counts*den))
                actual = encode(fine,mode).view_as(c)
                close(actual,num.double()/den.clamp_min(1))
                self.assertFalse(actual[0,2].any())
                if mode=='pool':
                    # Transfer foreground across unequal-area quadrants
                    # while keeping both row and column margins intact.
                    moved = fine.clone()
                    moved[0,0,0,0] -= 1
                    moved[0,0,0,-1] += 1
                    moved[0,0,1,0] += 1
                    moved[0,0,1,-1] -= 1
                    self.assertTrue(torch.equal(actual,encode(moved,mode).view_as(c)))
                    self.assertFalse(torch.equal(encode(moved,'joint'),encode(fine,'joint')))
                    self.assertFalse(torch.equal(num[0,0,0],num[0,0,1]))
                    corrupted = num.clone()
                    corrupted[0,0,0,0] += 1
                    self.assertFalse(torch.equal(corrupted.sum(3,True)*area,2*n*den))

    @torch.no_grad()
    def test_floor_axes_and_synchronous_error(self):
        for ds,arm,code in [('S','Full',40),('C','NN',1)]:
            key = Key(ds,arm,1111)
            q = torch.zeros(1,196,512)
            f = Model(key,SWITCH[arm]).eval().detector.semantic_cross_fusion
            # Only the 196 exact intersections are nonzero. A +/-1 shift, a
            # center-of-cell sample or rounding misses at least one element.
            axes = [(i*256)//14 for i in range(14)]
            ids = np.zeros((1,256,256),np.int64)
            ids[0][np.ix_(axes,axes)] = code
            ids[0,axes[2],axes[9]] = 0
            x = batch(key,ids)
            _,r = fusion(f,key,q,x)
            expected = torch.full((1,196),code,dtype=torch.long)
            expected[0,2*14+9] = 0
            self.assertTrue(torch.equal(expected,r['near']))
            check_projection(key,x['ids'],r)
            fields = observation_sources(key,r)
            self.assertIn('pad',fields['old']['observed'])
            self.assertIn('near',fields['old']['derived'])
            for field,reason in [('near','nearest axis'),('post','embedding indices'),('D','change count'),
                                 ('pad','attention mask')]:
                false = dict(r)
                false[field] = r[field].clone()
                false[field][0,0] = 1 if field=='pad' else 0
                with self.assertRaisesRegex(ValueError,reason):
                    check_projection(key,x['ids'],false)

    @torch.no_grad()
    def test_mixed_gate_Z_teacher(self):
        q = torch.tensor([-2.,2.]).repeat(3,196,256)
        reference = q.double()/np.sqrt(4+1.e-5)
        tokens = torch.tensor([[2,6,3,0],[2,5,7,3],[2,3,0,0]])
        targets = torch.tensor([[6,3,-1,-1],[5,7,3,-1],[3,-1,-1,-1]])
        for ds in ('S','C'):
            for arm in ('NN','Full'):
                key = Key(ds,arm,1111)
                m = Model(key,SWITCH[arm]).eval()
                f = m.detector.semantic_cross_fusion
                f.gamma.zero_()
                f.norm.weight.fill_(1.)
                f.norm.bias.zero_()
                # Choose gate logit = coverage; no learned constants in oracle.
                for p in f.reliability_gate.parameters():
                    p.zero_()
                f.reliability_gate[0].weight[0,-1] = 1.
                f.reliability_gate[-1].weight[0,0] = 1.
                z,r = fusion(f,key,q,batch(key,fixture(ds)))
                den = 196 if arm=='NN' else 65536
                d = torch.tensor([0,0 if arm=='NN' else 1,1],dtype=torch.double)
                self.assertTrue(torch.equal(r['D'].flatten(),d.long()))
                rho = d/den
                gate = (d>0).double()/(1+torch.exp(-rho))
                self.assertTrue(torch.equal(r['rho'].flatten(),rho.float()))
                close(r['gate'].flatten(),gate)
                expected = q.double()+gate.view(3,1,1)*(reference-q.double())
                close(z,expected)
                self.assertTrue(torch.equal(q[d==0],z[d==0]))
                self.assertTrue((z[d>0]!=q[d>0]).flatten(1).any(1).all())
                # Teacher outputs and unweighted CE with a controlled core.
                # The only nonzero classifier entry uses the observed sample Z.
                s = m.speaker
                s.core = ControlledCore(tokens,z)
                s.logit.weight.zero_()
                s.logit.bias.zero_()
                s.logit.weight[3,0] = 1.
                ce,scores,_ = s._forward(z,tokens,(tokens!=0).float(),labels_with_ignore=targets)
                ref = torch.zeros_like(scores,dtype=torch.float64)
                ref[:,:,3] = expected[:,:4,0]
                close(scores,ref)
                nll = torch.logsumexp(ref,-1)-ref.gather(2,targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
                close(ce,nll[targets!=-1].mean())
                check_objective(scores,targets,ce,ce*0,ce*0,ce)
                with self.assertRaisesRegex(ValueError,'teacher interface'):
                    s._forward(z,tokens,torch.ones_like(tokens,dtype=torch.float32),labels_with_ignore=targets)

    @torch.no_grad()
    def test_nonzero_exit_masked_global(self):
        for ds in ('S','C'):
            for arm in ('Full','Pool'):
                key = Key(ds,arm,1111)
                f = Model(key,SWITCH[arm]).eval().detector.semantic_cross_fusion
                f.class_embedding.weight.zero_()
                f.class_embedding.weight[0,0] = 2.
                f.diff_projection.weight.zero_()
                f.diff_projection.weight[0,0] = 1.
                f.diff_projection.bias.fill_(.25)
                enc = f.lsce_encoder
                enc.stem.weight.zero_()
                enc.stem.weight[0,:,0,0] = 1.
                for block in enc.blocks:
                    block.conv.weight.zero_()
                enc.out.weight.zero_()
                enc.out.weight[1,0] = 1.
                valid = np.ones((3,256,256),bool)
                valid[0] = False
                valid[1,0,0] = False       # first cell has area, invalid nearest
                valid[1,0:18,18:36] = False  # invalid neighbor, no area
                ids = fixture(ds)
                q = torch.tensor([-1.,1.]).repeat(3,196,256)
                x = batch(key,ids,valid)
                z,r = fusion(f,key,q,x)
                expected = torch.zeros_like(r['R'])
                expected[:,:,1] = r['valid'].float()*2
                close(r['R'],expected)
                self.assertTrue(torch.equal(r['pad'][:,:196],~r['valid']))
                self.assertFalse(r['pad'][:,196:].any())
                self.assertTrue(torch.equal(z[0],q[0]))
                self.assertFalse(r['position'][1,:2].any())
                self.assertEqual(r['T'][1,1,0].item(),.25 if ds=='S' else 2.25)
                self.assertTrue(torch.equal(r['B'][1,1],r['T'][1,1]))
                self.assertEqual(x['coarse'][1,0].sum().item(),323)
                expected_area = .25+2*(322/323 if ds=='S' else 1.)
                self.assertLessEqual(abs(r['B'][1,0,0].item()-expected_area),1.e-6+1.e-5*abs(expected_area))
                self.assertEqual(r['rho'][1,0].item(),torch.tensor(1/(65536-325)).item())
                content = r['B'].double()+expected.double()
                close(r['memory'][:,196],content.mean(1))
                close(r['memory'][:,:196],content+r['position'].double())
                self.assertFalse(torch.equal(r['memory'][1,196],r['B'][1].mean(0)))
                self.assertFalse(torch.equal(r['memory'][1,196],r['memory'][1,:196].mean(0)))
                ids[~valid] = 999
                z2,again = fusion(f,key,q,batch(key,ids,valid))
                self.assertTrue(torch.equal(z,z2))
                for name in r:
                    self.assertTrue(torch.equal(r[name],again[name]),name)
