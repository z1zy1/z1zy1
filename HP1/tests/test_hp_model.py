import unittest,torch,copy,tempfile,os
from pathlib import Path
from unittest.mock import patch
from torch.nn import functional as F
from test_lsce_model import data,fuse,capture,close
from utils import hp_protocol as hp,lsce_protocol as old
from utils.lsce_engine import build
from utils.config_validation import validate_resolved_config

def pair(row):
    cfg=hp.config(row,Path.cwd()/'fixture')
    ref,=[r for r in old.matrix(row['stage'],arm='h',seed=row['seed'],dataset=row['dataset'])]
    h=build(old.config(ref,Path.cwd()/'history'),'cpu')
    with hp.scope(cfg,'cpu',lambda:None):
        p=build(cfg,'cpu')
        print(row['logical_key'],hp.initial(p,h[0].lsce_initial,h[-1]),hp.digest(p[-1]),hp.digest(p[0].lsce_initial))
    return cfg,h,p

def independent(q):
    i=torch.arange(196)
    freq=10000.**(-torch.arange(128,dtype=torch.double)/128)
    xy=torch.stack([i//14,i%14],1).double()+.5
    t=xy[:,:,None]*freq
    return torch.stack([t.sin(),t.cos()],3).reshape(196,1,512).float()*.1

class Model(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
    def test_six(self):
        for row in hp.matrix('formal'):pair(row)
    def test_identity(self):
        c=hp.config(hp.matrix('trial')[0],Path.cwd()/'fixture')
        validate_resolved_config(c,phase='train')
        with self.assertRaises(ValueError):build(c,'cpu')
        with self.assertRaises(ValueError):hp.validate(c,'test')
        for name,v in [('lsce_arm','h'),('protocol_id',old.PROTOCOL),('position','off'),('seed',2222)]:
            x=copy.deepcopy(c);x.train[name]=v
            with self.assertRaises(ValueError):validate_resolved_config(x,phase='train')
        with self.assertRaises(RuntimeError):
            with hp.scope(c,'trial',lambda:None) as a:
                hp.guard(c,'val')
                with self.assertRaises(ValueError):hp.guard(c,'test')
                raise RuntimeError
        self.assertFalse(a['live'])
        with self.assertRaises(ValueError):hp.guard(c)
    def test_position(self):
        for row in hp.matrix('trial'):
            c,h,p=pair(row)
            a,b=[m[0].semantic_cross_fusion for m in (h,p)]
            with torch.no_grad():
                a.lsce_encoder.out.weight.normal_(0,.01)
                a.gamma.fill_(.25)
                b.load_state_dict(a.state_dict())
            q=torch.randn(2,196,512)
            y=torch.zeros(2,256,256,dtype=torch.long)
            y[0,30:60,85:150]=1
            y[0,0,0]=-1
            x=data(row['dataset'],y)
            def grad(f):
                torch.manual_seed(923)
                z=fuse(f.train(),q,x)
                (z*q).sum().backward()
                return [z]+[t.grad for t in f.parameters() if t.grad is not None]
            with patch('models.semantic_resnet.coordinates',return_value=torch.zeros(196,512)):
                l,r=grad(a),grad(b)
                self.assertEqual(len(l),len(r))
                self.assertTrue(all(torch.equal(u,v) for u,v in zip(l,r)))
                self.assertGreater(b.lsce_encoder.stem.weight.grad.norm(),0)
            def observe(f):
                f.eval();f.lsce_diagnostics=True
                rec={}
                with torch.no_grad(),capture(f,rec):rec['z']=fuse(f,q,x)
                rec['gate']=f.last_reliability_gate
                return rec
            l,r=observe(a),observe(b)
            self.assertTrue(torch.equal(r['z'][1],q[1]))
            self.assertFalse(torch.equal(l['z'][0],r['z'][0]))
            self.assertTrue(((r['gate'][0]>0)&(r['gate'][0]<1)).all())
            pe=independent(q)*(~l['padding'][:,:196]).T.unsqueeze(-1)
            def audit(t):
                for k in ('q','gate','padding'):self.assertTrue(torch.equal(l[k],t[k]))
                for k,w in zip(('k','v'),a.attention.in_proj_weight.chunk(3)[1:]):
                    self.assertTrue(torch.equal(t[k][196:],l[k][196:]))
                    diff=t[k][:196]-l[k][:196]
                    close(diff,pe,k)
                    close(F.linear(diff,w),F.linear(pe,w),'projected '+k)
            audit(r)
            for key in ('k','v','q','axis','scale','global'):
                t={k:v.clone() for k,v in r.items()}
                if key in ('k','v'):t[key]=l[key]
                elif key=='q':t['q']+=pe
                elif key=='global':t['k'][196]+=1
                else:t['k'][:196]=l['k'][:196]+(pe*.1 if key=='scale' else pe.roll(256,2))
                with self.assertRaises(AssertionError):audit(t)
