"""Independent tiny operator and interface counterexamples."""
import math
import unittest
import numpy as np
import torch

from ..design import Key, SWITCH, ALL, digest
from ..model import Model, fusion, isolated
from .. import legacy, protocol
from ..jobs import compare
from .test_model import batch, fixture


class OperatorChecks(unittest.TestCase):
    @torch.no_grad()
    def test_frozen_semantic_operators(self):
        # Isolate only the historical fusion layer. No job, reference lease,
        # optimizer, labels, real checkpoint, teacher loop, or decoder.
        for ds,arm in [('S','Full'),('C','NN')]:
            key = Key(ds,arm,1111)
            x = batch(key,fixture(ds))
            q = torch.linspace(-1,1,3*196*512).view(3,196,512)
            f = Model(key,SWITCH[arm]).eval().detector.semantic_cross_fusion
            if ds=='S':
                with isolated(31):
                    torch.nn.init.xavier_uniform_(f.lsce_encoder.out.weight)
            z,trace = fusion(f,key,q,x)
            ids = x['ids']
            if ds=='S':
                with isolated(7):
                    old = legacy.S15Fusion(512,8,use_sparse_change_tokens=True,
                        dense_local_access=True,gate_whole_adapter=True,use_global_semantic_token=True,
                        use_reliability_gate=True,gamma_max=.5)
                    old.lsce_encoder = legacy.Encoder(49,'hp')
                old.lsce_arm,old.lsce_dataset = 'hp','second_cc'
                old.p0_arm,old.a0_grid_group = None,None
                old.lsce_diagnostics = old.p0_diagnostics = False
                old.load_state_dict(f.state_dict(),strict=True)
                result = old.eval()(q,ids//7,ids%7,semantic_diff=ids%7,spatial_size=(14,14),
                    detach_ratio=.5,grid_counts=x['coarse'],subgrid_counts=x['fine'])
                for new,ref in [('B',old.lsce_area),('X',old.lsce_encoder.observed),
                                ('R',old.lsce_delta),('position',old.observed_position)]:
                    self.assertTrue(torch.equal(trace[new],ref),new)
            else:
                result = f(q,semantic_diff=ids*6,spatial_size=(14,14),detach_ratio=.5)
                old = f
            self.assertTrue(torch.equal(trace['rho'],old.last_change_coverage))
            self.assertTrue(torch.equal(trace['gate'],old.last_reliability_gate))
            self.assertTrue(torch.equal(result,z))

    @torch.no_grad()
    def test_hsic_value_and_order(self):
        k = Key('M','P',2222)
        m = Model(k,SWITCH[k.arm]).eval()
        a = torch.linspace(-1,1,3*1024*14*14).reshape(3,1024,14,14)
        features = []
        def capture(_,args,y):
            features.append(y.detach().numpy().astype('float64'))
        hooks = [l.register_forward_hook(capture) for l in (m.detector.bef_diff,m.detector.aft_diff)]
        _,_,actual = m.detector(a,a.flip(0),batch(k,fixture('M')))
        for h in hooks:
            h.remove()
        def gram(x):
            x = x / np.linalg.norm(x,axis=1,keepdims=True)
            return np.exp(-np.square(x[:,None,:]-x[None,:,:]).sum(-1))
        j = np.eye(3)-np.ones((3,3))/3
        expected = np.trace(gram(features[1]) @ (j @ (gram(features[0]) @ j)))/4
        self.assertLessEqual(abs(float(actual)-expected),1.e-6+1.e-5*abs(expected))

    def test_local_gradient(self):
        k = Key('C','Pool',1111)
        f = Model(k,SWITCH[k.arm]).eval().detector.semantic_cross_fusion
        a = np.zeros((1,256,256),np.int64)
        a[0,:9,:9] = 1
        q = torch.linspace(-2,2,196*512).reshape(1,196,512).requires_grad_()
        z,r = fusion(f,k,q,batch(k,a))
        enc = f.lsce_encoder
        out,stem,gate,visual = torch.autograd.grad(z[0,:3,:3].sum(),
            (enc.out.weight,enc.stem.weight,f.reliability_gate[-1].bias,q))
        self.assertFalse(stem.any())
        self.assertTrue(out.any() and gate.any() and visual.any())
        self.assertTrue((r['X'] != 0).any())

    def test_no_reference_lease(self):
        self.assertRaises(ValueError,legacy.Reference,Key('C','NN',1111),None)

    def test_pre_step_rejection(self):
        from ..training import Engine
        for purpose in ('compat','trial','formal'):
            self.assertRaises(ValueError,Engine,None,{},None,purpose,None)
