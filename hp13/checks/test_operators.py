"""Independent tiny operator and interface counterexamples."""
import math
import unittest
import numpy as np
import torch

from ..design import Key, SWITCH, ALL, digest
from ..model import Model, fusion, isolated
from .. import legacy, protocol, operators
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
                seen = {}
                with legacy.observe_attention(old.attention,seen),legacy.observe_masks(old,seen):
                    result = old.eval()(q,ids//7,ids%7,semantic_diff=ids%7,spatial_size=(14,14),
                        detach_ratio=.5,grid_counts=x['coarse'],subgrid_counts=x['fine'])
                self.assertTrue(torch.equal(trace['D'].flatten(),old.grid_diagnostics['changed_pixels']))
                for new,ref in [('B',old.lsce_area),('X',old.lsce_encoder.observed),
                                ('R',old.lsce_delta),('position',old.observed_position)]:
                    self.assertTrue(torch.equal(trace[new],ref),new)
            else:
                seen = {}
                with legacy.observe_attention(f.attention,seen),legacy.observe_masks(f,seen):
                    result = f(q,semantic_diff=ids*6,spatial_size=(14,14),detach_ratio=.5)
                old = f
                self.assertTrue(torch.equal(trace['D'],seen['changed'].sum(1,True)))
            for field in ('memory','valid','changed','pad'):
                self.assertTrue(torch.equal(trace[field],seen[field]),field)
            self.assertTrue(torch.equal(trace['rho'],old.last_change_coverage))
            self.assertTrue(torch.equal(trace['gate'],old.last_reliability_gate))
            self.assertTrue(torch.equal(result,z))

    @torch.no_grad()
    def test_hsic_value_and_order(self):
        k = Key('M','P',2222)
        m = Model(k,SWITCH[k.arm]).eval()
        # Distinct noncommuting kernels. Capture actual multiplication order,
        # since cycling or transposing factors can preserve the final trace.
        from unittest.mock import patch
        x = torch.tensor([[1.,2.,0.],[1.,-1.,0.],[0.,2.,1.]])
        y = torch.tensor([[0.,1.,1.],[2.,-1.,.5],[1.,2.,1.]])
        features = [a.numpy().astype('float64') for a in (x,y)]
        con = operators.contrastive(m.detector,x,y)
        def scores(a,b):
            a = a / np.linalg.norm(a,axis=1,keepdims=True)
            b = b / np.linalg.norm(b,axis=1,keepdims=True)
            z = a @ b.T / float(m.detector.temp)
            return (np.logaddexp.reduce(z,axis=1)-z.diagonal()).mean()
        ref = (scores(*features)+scores(*features[::-1]))/2
        self.assertLessEqual(abs(float(con)-ref),1.e-6+1.e-5*abs(ref))
        mm = torch.mm
        products = []
        def observe(a,b):
            value = mm(a,b)
            products.append((a,b,value))
            return value
        with patch.object(torch,'mm',observe):
            actual = operators.independence(m.detector,x,y,con)
        first,middle,last = products[-3:]
        self.assertIs(first[2],middle[1])
        self.assertIs(middle[2],last[1])
        self.assertTrue(torch.equal(first[1],middle[0]))
        def gram(x):
            x = x / np.linalg.norm(x,axis=1,keepdims=True)
            return np.exp(-np.square(x[:,None,:]-x[None,:,:]).sum(-1))
        j = np.eye(3)-np.ones((3,3))/3
        for actual_factor,ref in [(first[0],gram(features[0])),(first[1],j),(last[0],gram(features[1]))]:
            np.testing.assert_allclose(actual_factor.numpy(),ref,atol=1e-6,rtol=1e-5)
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
