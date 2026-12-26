"""CPU operator probes only. No loader, jobs, weight reads or optimizer."""
import itertools
import math
import unittest

import numpy as np
import torch
from ..design import Key, SWITCH, ALL, SEEDS, WIDTH, digest
from ..model import Model, half, encode, fusion, isolated, coordinates
from ..operators import contrastive, independence
from ..pixels import counts, audit_counts, parse, project, BASE, COLORS


def fixture(ds):
    # pair 0 background, pair 1 unsampled, pair 2 hit (same S class)
    x = np.zeros((3,256,256), dtype=np.int64)
    x[1,1,1] = x[2,0,0] = {'S':40,'C':1,'M':2}[ds]
    return x


def batch(k, a, v=None):
    if v is None:
        v = np.ones_like(a,bool)
    data = [project(k,x,y) for x,y in zip(a,v)]
    return {n:torch.stack([d[n] for d in data]) for n in data[0]}


class PixelTests(unittest.TestCase):
    def test_palettes(self):
        a = np.zeros((256,256),np.uint8)
        self.assertRaises(ValueError,parse,'C',None)
        for z in (a,a+255):
            self.assertEqual(int(parse('C',z).sum()), 65536 if z.any() else 0)
        for r,i in [(128,1),(255,2)]:
            a[0,7] = r
            self.assertEqual(parse('M',np.stack([a]*3,-1)).sum(), i)
        a[1,1] = 50
        for ds in 'MC':
            self.assertRaises(ValueError,parse,ds,a)
        a = np.full((256,256,3),255,np.uint8)
        b = a.copy()
        self.assertFalse(parse('S',a,b).any())
        a[0,0] = BASE[5]
        self.assertRaises(ValueError,parse,'S',a,b)
        b[0,0] = [208,80,80]
        self.assertEqual(parse('S',a,b)[0,0],40)
        a[0,0] = BASE[6]
        self.assertEqual(parse('S',a,b)[0,0],47)
        self.assertEqual(parse('S',b,a)[0,0],41)
        b[0,0] = 0
        self.assertRaises(ValueError,parse,'S',a,b)
        self.assertEqual(len(COLORS),13)

    def test_all_boundaries(self):
        for ds in WIDTH:
            a = fixture(ds)[1]
            for p in range(1,28):
                i = p*256//28
                a[i-1:i+2,i-1:i+2] = a[1,1]
            for i,j in itertools.product([0,9],repeat=2):
                a[i,j] = a[1,1]
            v = np.ones_like(a,bool)
            c,f = counts(ds,a,v)
            audit_counts(ds,a,v,c,f)
            f[0,0] -= 1
            self.assertRaises(ValueError,audit_counts,ds,a,v,c,f)
            self.assertGreater(len(set(c.sum(1))),1)

    def test_marginals(self):
        c = torch.tensor([[[[0,81],[81,0],[81,0],[81,0]]]],dtype=torch.int32)
        x,y = (encode(c,a) for a in ['joint','pool'])
        self.assertEqual(float(x.square().sum()),1.)
        self.assertEqual(float(y.square().sum()),.625)
        self.assertTrue(torch.equal(y,encode(c.flip(2),'pool')))
        self.assertFalse(torch.equal(x,encode(c.flip(2),'joint')))
        c[0,0,2,0] += 9
        c[0,0,3,0] += 19
        for a in ('joint','pool'):
            t = encode(c,a).view_as(c).double()
            for d in (2,3):
                self.assertTrue(torch.allclose(t.sum(d),2*c.sum(d).double()/352,atol=1e-6,rtol=1e-5))
        self.assertFalse(encode(c*0,'pool').any())
        self.assertRaises(ValueError,encode,c,'Pool')

    def test_half(self):
        t = torch.tensor([2.,-4.],requires_grad=True)
        self.assertTrue(torch.equal(t,half(t)))
        self.assertEqual(torch.autograd.grad(half(t).sum(),t)[0].tolist(),[.5,.5])

    def test_switches(self):
        self.assertEqual(len(ALL),48)
        for ds,arm in itertools.product(WIDTH,SWITCH):
            key = Key(ds,arm,1111)
            for sw in itertools.product(('nearest','area'),('sample','raw'),(False,True),(None,'joint','pool')):
                if key in ALL and sw==SWITCH[arm]:
                    key.check(sw)
                else:
                    self.assertRaises(ValueError,key.check,sw)

    def test_position(self):
        p = coordinates('cpu')
        for i,j in [(0,0),(11,12),(1,3)]:
            ref = [fn((x+.5)*10000**(-l/128))*.1 for x in (i,j)
                   for l in range(128) for fn in (math.sin,math.cos)]
            self.assertTrue(torch.allclose(p[14*i+j].double(),torch.tensor(ref,dtype=torch.double),
                                           atol=1e-6,rtol=1e-5))


class ModuleTests(unittest.TestCase):
    @torch.no_grad()
    def test_registration(self):
        state = torch.get_rng_state()
        seen = {}
        for key in ALL:
            model = Model(key,SWITCH[key.arm])
            reg = model.registration()
            for group in ('common','extra'):
                entries = {n:r for n,r in reg.items() if ('.lsce_encoder.' in n)==(group=='extra')}
                if not entries:
                    continue
                i = key.ds,key.seed,group
                self.assertEqual(seen.setdefault(i,digest(entries)),digest(entries))
            if SWITCH[key.arm][3]:
                k = WIDTH[key.ds]
                enc = model.detector.semantic_cross_fusion.lsce_encoder
                self.assertFalse(enc.out.weight.any())
                with isolated(key.seed+7001):
                    w = torch.nn.init.xavier_uniform_(torch.empty(64,4*k,1,1))
                mat = torch.tensor([[1,-1,-1,1],[1,1,-1,-1],[1,-1,1,-1],[1,1,1,1]],dtype=torch.double)
                ref = (mat @ w.view(64,4,k).double()/2).float()
                self.assertTrue(torch.equal(ref,enc.stem.weight.view_as(ref)))
                del enc
            del model
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    @torch.no_grad()
    def test_mixed(self):
        q = torch.linspace(-1,1,3*196*512).view(3,196,512)
        for ds in WIDTH:
            z0 = {}
            for key in (k for k in ALL if k.seed==1111 and k.ds==ds):
                f = Model(key,SWITCH[key.arm]).eval().detector.semantic_cross_fusion
                a = fixture(ds)
                x = batch(key,a)
                z,r = fusion(f,key,q,x)
                self.assertEqual(r['pad'].shape,(3,198))
                self.assertFalse(r['pad'].any())
                self.assertEqual(r['rho'].flatten().tolist(),
                                 (torch.tensor([0,0,1/196]).tolist() if key.arm=='NN' else [0,1/65536,1/65536]))
                self.assertTrue(torch.equal(z[0],q[0]))
                self.assertEqual(float(r['gate'][0]),0.)
                self.assertEqual(bool(r['gate'][1]>0),key.arm!='NN')
                self.assertEqual(r['post'][2,0].item(),dict(S=5,C=6,M=2)[ds])
                self.assertEqual(r['pre'][2,0].item(),5 if ds=='S' else 0)
                if key.arm!='NN':
                    self.assertTrue(torch.equal(r['memory'][:,196],r['B'].mean(1)))
                if key.arm in ('P','G'):
                    z0[key.arm] = z
                if SWITCH[key.arm][3]:
                    self.assertTrue(torch.equal(z,z0['G' if key.arm=='H' else 'P']))
                self.assertEqual(bool(r['position'].any()),SWITCH[key.arm][2])
                self.assertTrue(torch.equal(r['memory'][:,-1],f.fallback_token[:,0].expand(3,-1)))
                if key.arm == 'Full':
                    self.assertRaises(ValueError,fusion,f,key._replace(arm='Pool'),q,x)

    @torch.no_grad()
    def test_invalid(self):
        q = torch.ones(3,196,512)
        for ds in WIDTH:
            key = Key(ds,'Full',1111)
            f = Model(key,SWITCH[key.arm]).eval().detector.semantic_cross_fusion
            a = fixture(ds)
            v = np.ones_like(a,bool)
            v[0] = False
            v[1,0,0] = False
            v[2,:18,:18] = False
            x = batch(key,a,v)
            z,r = fusion(f,key,q,x)
            self.assertTrue(torch.equal(z[0],q[0]))
            self.assertTrue(r['pad'][:,0].all())
            self.assertFalse(r['R'][:,0].any())
            self.assertTrue(torch.equal(r['B'][2,0],r['T'][2,0]))
            self.assertTrue(torch.equal(r['memory'][:,196],r['B'].mean(1)))
            a[~v] = 101
            self.assertTrue(torch.equal(z,fusion(f,key,q,batch(key,a,v))[0]))

    @torch.no_grad()
    def test_nonzero_exit(self):
        q = torch.linspace(-1,1,196*512).view(1,196,512)
        a = fixture('C')[:1]
        a[0,:9,:9] = 1
        results = []
        for arm in ('Full','Pool'):
            key = Key('C',arm,1111)
            f = Model(key,SWITCH[arm]).eval().detector.semantic_cross_fusion
            enc = f.lsce_encoder
            enc.stem.weight.zero_()
            enc.stem.weight[0,1] = 1
            for block in enc.blocks:
                block.conv.weight.zero_()
            enc.out.weight[0,0] = 1
            z,r = fusion(f,key,q,batch(key,a))
            self.assertEqual(r['R'][0,0,0].item(),.5 if arm=='Full' else .125)
            results.append(z)
        self.assertFalse(torch.equal(*results))

    @torch.no_grad()
    def test_white_and_slot(self):
        k = Key('C','Full',1111)
        f = Model(k,SWITCH[k.arm]).eval().detector.semantic_cross_fusion
        x = batch(k,np.ones((1,256,256),np.int64))
        q = torch.ones(1,196,512)
        _,r = fusion(f,k,q,x)
        self.assertEqual(r['rho'].item(),1.)
        x['fine'][0,0,1] += 1
        self.assertRaises(ValueError,fusion,f,k,q,x)
        x['ids'][0,0,0] = 6
        self.assertRaises(ValueError,fusion,f,k,q,x)

    @torch.no_grad()
    def test_local_losses(self):
        k = Key('C','Full',1111)
        m = Model(k,SWITCH[k.arm])
        a = torch.zeros(1,1024,14,14)
        x = batch(k,fixture('C')[:1])
        self.assertRaises(ValueError,m.detector,a,a,x)
        m.eval()
        # Isolate auxiliary kernels and the unweighted CE. No business encoder,
        # decoder, generation or model forward.
        feat = torch.tensor([[1.,0.]])
        con = contrastive(m.detector,feat,feat)
        ind = independence(m.detector,feat,feat,con)
        self.assertTrue(torch.isfinite(con))
        self.assertEqual(ind.item(),0.)
        self.assertFalse(m.detector.loss_ind_applicable)
        self.assertAlmostEqual(m.detector.GaussianKernelMatrix(torch.eye(2)/math.sqrt(2))[0,1].item(),
                               math.exp(-1),places=6)
        scores = torch.linspace(-.5,.5,3*860).view(1,3,860)
        loss = m.speaker._caption_loss(scores.view(-1,860),torch.tensor([5,3,-1]))
        self.assertEqual(scores.shape,(1,3,860))
        ref = -scores.log_softmax(-1)[0,[0,1],[5,3]].mean()
        self.assertTrue(torch.allclose(loss,ref))
