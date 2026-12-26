"""Synthetic tensor and metadata checks only. No Engine, optimizer or CUDA runs."""
import copy
import unittest
from types import SimpleNamespace as NS

import torch
from hp13 import training as tr
from hp13.design import FORMAL, Key, POINTS, TRIAL, cursor, digest, lr


class TrainingChecks(unittest.TestCase):
    def test_lr_all_indices(self):
        for u in range(1,10001):
            self.assertEqual(.0002*tr.factor(u-1),lr(u))
        self.assertEqual(.0002*tr.factor(10000),lr(10000))
        for step,x in zip([1,2,500,501,10000],[4e-7,8e-7,2e-4,2e-4,1e-5]):
            self.assertAlmostEqual(lr(step),x,places=20)
        for bad in (True,0,10001,1.):
            self.assertRaises(ValueError,lr,bad)

    def test_cursor_counts(self):
        for ds,n,tail,last in (('S',264,22,319630),('C',213,31,319954),('M',213,31,319954)):
            self.assertEqual(cursor(ds,n-1),(0,n-1,32*(n-1)))
            self.assertEqual(cursor(ds,n),(1,0,32*(n-1)+tail))
            self.assertEqual(cursor(ds,n+1),(1,1,32*n+tail))
            self.assertEqual(cursor(ds,10000)[2],last)
            for u in (500,501,639,640,*POINTS):
                expected = u*32-u//n*(32-tail)
                self.assertEqual(cursor(ds,u)[2],expected)

    def test_interval(self):
        for k in TRIAL:
            for a,b in ((0,650),(640,651),(650,651),(640,650)):
                tr.interval(k,'trial',a,b)
            self.assertRaises(ValueError,tr.interval,k,'trial',0,651)
            self.assertRaises(ValueError,tr.interval,k,'compat',0,2)
        for k in FORMAL:
            for end in POINTS:
                tr.interval(k,'formal',end-1000,end)
            self.assertRaises(ValueError,tr.interval,k,'formal',640,1640)
        self.assertRaises(ValueError,tr.interval,Key('C','NN',1111),'formal',0,1000)
        self.assertRaises(ValueError,tr.interval,FORMAL[-1],'trial',0,650)

    def test_private_resume_needs_receipt(self):
        # Stop at the permission predicate. No iterator, state load or update.
        engine = NS(key=TRIAL[0],purpose='trial',permit=NS(run=NS()),loaded=True,parent='fixture')
        with self.assertRaisesRegex(ValueError,'unapproved trial recovery'):
            tr.Engine.segment(engine,640,650,None,None,None)

    def test_trial_overlap(self):
        rows = {u:dict(step=u,before='A',after='B',grad='G',adam='M',scheduler=u,
                       rng='R',inputs='I',cursor='C',forward='F',loss=0.,lr=lr(u),
                       branch={},loader='L',rolling='J') for u in range(641,652)}
        short = {651:rows[651]}
        main = {u:r for u,r in rows.items() if u != 651}
        self.assertEqual(tr.compare_trial(main,short,rows),digest(list(rows.values())))
        self.assertRaises(ValueError,tr.compare_trial,main,{},rows)
        for u in (641,650,651):
            altered = copy.deepcopy(rows)
            altered[u]['adam'] = 'x'
            with self.assertRaisesRegex(ValueError,'split %d adam'%u):
                tr.compare_trial(main,short,altered)

    def test_semantic_fingerprint(self):
        t = torch.tensor([1.,2.])
        obj = {'model':t, 'rng':[t.numpy()]}
        detached = tr.cpu_copy(obj)
        self.assertEqual(tr.fingerprint(detached),tr.fingerprint(obj))
        t[1] = 0.
        self.assertNotEqual(tr.fingerprint(detached),tr.fingerprint(obj))
        self.assertNotEqual(tr.fingerprint(t),tr.fingerprint(t.double()))
        self.assertRaises(ValueError,tr.finite,[torch.tensor(float('nan'))])
        tr.finite([torch.tensor(True),torch.tensor(4)])
        self.assertRaises(ValueError,tr.parts,{1:0,'1':0})

    def test_support(self):
        p = dict(X=torch.tensor([[[1.,1.,0.],[0.,0.,1.]],[[0.,1.,0.],[0.,0.,1.]]]),
                 valid=torch.tensor([[True,False],[True,False]]),rho=torch.tensor([[0.],[.5]]))
        raw,changed = tr.support(p)
        self.assertEqual(raw.tolist(),[True,True,False])
        self.assertEqual(changed.tolist(),[False,True,False])
        # Past support allows current motion without a present gradient.
        tr.columns(changed,raw,raw,raw,changed,raw)
        self.assertRaises(ValueError,tr.columns,raw,raw,raw,raw,changed,raw)
        self.assertRaises(ValueError,tr.columns,changed,raw,raw,raw,changed,changed)
        self.assertEqual(tr.pack(raw),'c0')

    def test_branch_history(self):
        t = tr.Tracker(Key('C','NN',1111),'cpu')
        self.assertEqual(t.events,{})
        self.assertEqual(t.observe({},None,None,{},1),{})
        t.finish([])
        for k,n in ((Key('C','Pool',1111),8),(Key('S','H',1111),196),(Key('M','Full',1111),12)):
            tracker = tr.Tracker(k,'cpu')
            self.assertEqual(tracker.events['support'].shape,(n,))
            self.assertRaises(ValueError,tracker.finish,[])

    def test_embedding_predicate(self):
        g = torch.zeros(8,1)
        x = {'semantic':dict(coarse=torch.tensor([[[3,2]]]))}
        self.assertEqual(tr.embedding_rows(Key('C','P',1111),x,{},g),'82')
        g[6] = 1
        self.assertEqual(tr.embedding_rows(Key('C','Full',1111),x,{},g),'82')
        g[1] = 1
        self.assertRaises(ValueError,tr.embedding_rows,Key('C','Pool',1111),x,{},g)
        p = dict(pre=torch.tensor([[0]]),post=torch.tensor([[6]]))
        self.assertRaises(ValueError,tr.embedding_rows,Key('C','NN',1111),{},p,g)

    def test_tail_and_teacher(self):
        key = Key('S','NN',1111)
        t = torch.zeros(22,23,dtype=torch.long)
        t[:,:3] = torch.tensor([2,7,3])
        target = torch.full_like(t,-1)
        target[:,:2] = t[:,1:3]
        b = dict(ids=list(map(str,range(22))), draw=torch.arange(66).view(22,3),
                 before=None,after=None,semantic=None,tokens=t,mask=t!=0,target=target)
        tr.validate_batch(key,b,264)
        tr.validate_batch(key,b,1,True)
        self.assertRaises(ValueError,tr.validate_batch,key,b,265)
        self.assertRaises(ValueError,tr.validate_batch,key,dict(b,changeflag=False),264)
        target[0,2] = 0
        self.assertRaises(ValueError,tr.validate_batch,key,b,264)

    def test_annotated_state(self):
        key = Key('S','NN',1111)
        x = dict(step=640,uid=key.uid,purpose='trial',binding={'input':'a'},mode='dummy',
                 cursor=list(cursor('S',640)),next=641,groups=['p'],training=[True,True],
                 parent=None,lr=lr(641),rolling='c'*64,events={})
        def check(v):
            tr.validate_state(key,'trial',v,{'input':'a'},'dummy',None,['p'])
        check(x)
        for k,v in [('step',639),('uid','alias'),('mode','bad'),('purpose','formal'),
                    ('next',642),('groups',[]),('training',[True,False]),('events',{'x':1}),
                    ('binding',{'input':'b'}),('parent','bad'),('lr',lr(1)),('cursor',[0,0,0])]:
            self.assertRaises(ValueError,check,dict(x,**{k:v}))

    def test_scheduler_state(self):
        opt = NS(param_groups=[dict(betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False,
                                    initial_lr=.0002,lr=lr(2))])
        sch = NS(base_lrs=[.0002],last_epoch=1,get_last_lr=lambda:[lr(2)])
        self.assertEqual(tr.schedule(opt,sch,1),lr(2))
        self.assertRaises(ValueError,tr.schedule,opt,sch,2)
        opt.param_groups[0]['eps'] = 1e-6
        self.assertRaises(ValueError,tr.schedule,opt,sch,1)

    def test_adam_state(self):
        p = torch.zeros(2)
        st = dict(step=2,exp_avg=p.clone(),exp_avg_sq=p.clone())
        opt = NS(state={p:st})
        tr.moments(opt,{'p':p},2)
        self.assertRaises(ValueError,tr.moments,opt,{'p':p},3)
        st['exp_avg_sq'][0] = -1.
        self.assertRaises(ValueError,tr.moments,opt,{'p':p},2)
