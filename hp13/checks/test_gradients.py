"""Scalar local derivatives and made-up states only. No optimizer is instantiated."""
import unittest
import torch
from .. import training as t
from ..legacy import observe_attention


class GradientEvidence(unittest.TestCase):
    def test_allocated_zero_is_not_this_graph(self):
        x = torch.tensor(3.,requires_grad=True)
        y = torch.tensor(4.,requires_grad=True)
        idle = torch.tensor(5.,requires_grad=True)
        params = {'x':x,'y':y,'idle':idle}
        g = t.connected_backward(x*y,params,{'idle'})
        self.assertEqual((float(g['x']),float(g['y'])),(4.,3.))
        # Mirror the 1.8 zero tensor left by clearing an allocated gradient.
        x.grad.zero_()
        y.grad.zero_()
        with self.assertRaisesRegex(ValueError,'current graph mismatch.*x'):
            t.connected_backward(y.square(),params,{'idle'})
        self.assertIsNotNone(x.grad)
        self.assertFalse(x.grad.any())
        y.grad.zero_()
        g = t.connected_backward(0*x+y,params,{'idle'})
        self.assertEqual((float(g['x']),float(g['y'])),(0.,1.))
        self.assertIsNone(g['idle'])
        with self.assertRaisesRegex(ValueError,'current graph mismatch.*idle'):
            t.connected_backward(x+y+0*idle,params,{'idle'})

    def test_zero_with_momentum_and_stale_moment(self):
        # Fictional moments, independent of the local derivative fixture above.
        p = torch.tensor([0.,1.])
        st = dict(step=1,exp_avg=torch.tensor([.5,0.]),exp_avg_sq=torch.tensor([.25,0.]))
        before = t.parts([p,st])
        ref = t.adam_expected(p,torch.zeros_like(p),st,2,8e-7)
        self.assertEqual(t.parts([p,st]),before)
        self.assertNotEqual(ref[0],t.parts(p))
        self.assertEqual(ref[1],t.parts(torch.tensor([.45,0.])))
        self.assertEqual(ref[2],t.parts(torch.tensor([.24975,0.])))
        with self.assertRaisesRegex(ValueError,'Adam numerical reference'):
            t.adam_observed(p,st,ref,'x')
        clean = dict(step=1,exp_avg=torch.zeros(2),exp_avg_sq=torch.zeros(2))
        clean_ref = t.adam_expected(p,torch.zeros_like(p),clean,2,8e-7)
        t.adam_observed(p,clean,clean_ref,'x')

    def test_shared_wrong_loss_coefficient(self):
        logits = torch.tensor([[[2.,-1.,3.],[2.,1.,4.]]])
        target = torch.tensor([[0,-1]])
        ce = -logits.log_softmax(-1)[0,0,0]
        a,b = torch.tensor(2.),torch.tensor(4.)
        t.check_objective(logits,target,ce,a,b,ce+.002+.004)
        for bad in (ce+.002+.008,ce+.004+.004):
            with self.assertRaisesRegex(ValueError,'joint objective'):
                t.check_objective(logits,target,ce,a,b,bad)
        with self.assertRaisesRegex(ValueError,'teacher CE'):
            t.check_objective(logits,target,ce+1,a,b,ce+1+.002+.004)

    def test_observe_actual_mask_and_restore(self):
        class Attention(torch.nn.Module):
            def forward(self,q,k,v,key_padding_mask=None):
                return key_padding_mask
        a = Attention()
        memory = torch.zeros(3,1,2)
        mask = torch.tensor([[True,False,False]])
        evidence = {}
        with observe_attention(a,evidence):
            self.assertIs(a(memory,memory,memory,key_padding_mask=mask),mask)
        self.assertNotIn('forward',vars(a))
        mask.zero_()
        self.assertTrue(evidence['pad'][0,0])
        with self.assertRaisesRegex(ValueError,'old attention arguments'):
            with observe_attention(a,{}):
                a(memory,memory,memory)
        self.assertNotIn('forward',vars(a))
