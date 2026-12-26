"""Synthetic metadata only. No actual input lock, worker or training loop."""
import copy
import math
import random
import tempfile
import unittest
from pathlib import Path

from hp13 import sampling as s, reuse as r
from hp13.design import HISTORY, SEEDS, Key, POINTS, cursor, digest, lr
from hp13.evaluation import METRICS

C = Key('C','NN',1111)
S = Key('S','Full',1111)
H = digest('synthetic')


def lock():
    return dict(train=dict(seed=1111),model=dict(num_semantic_classes=7),
                data=dict(dataset='levir_cc', seed_workers=True, num_workers=8,
                          isolate_loader_rng=True, num_semantic_classes=7,
                          semantic_diff_only=True, semantic_diff_binary=True,
                          semantic_unknown_change_class=6,
                          train=dict(batch_size=32, seq_per_img=1),
                          val=dict(batch_size=64), test=dict(batch_size=1)))


def fake_report():
    obj = lock()
    fields, issues = s.n05_fields(1111,obj,obj,obj,obj,dict(obj,model=dict(num_semantic_classes=8)))
    hashes = dict.fromkeys(['resolved_config','request_config','cfg','actual_model_config',
                            'supplement_training_provenance','run_summary'],H)
    return dict(run=s._run(1111),seed=1111,training=s.C_TRAIN,input=s.C_INPUT,source=s.C_SOURCE,
                runtime=s.C_RUNTIME.copy(),configured=True,execution=True,hashes=hashes,fields=fields,
                issues=issues,sampling='reconstruction-only',worker_execution='unobserved')


def fixtures():
    train = [dict(id='im%d'%i,global_index=3*i,start=i*2,end=i*2+1) for i in range(32)]
    tokens = {str(i):[2,15,3] for i in range(64)}
    batch = dict(step=1,worker=0,seed=128,ids=[x['id'] for x in train],
                 refs=[[i,i*2] for i in range(32)])
    return train,tokens,batch


class N05(unittest.TestCase):
    def test_approved_fields(self):
        report = fake_report()
        self.assertFalse(report['issues'])
        self.assertEqual(s.require_n05(report,1111), digest(report))
        self.assertRaises(ValueError,s.require_n05,report,2222)
        self.assertRaises(ValueError,s.verified_n05,report,1111)

    def test_override_zero_and_type(self):
        for value,kind in ((0,'mismatch'),(4,'mismatch'),(False,'type'),('8','type'),(None,'type')):
            a = lock()
            a['data']['num_workers'] = value
            fields,issues = s.n05_fields(1111,a,a,a,a,dict(a,model=dict(num_semantic_classes=8)))
            self.assertIn('lock:'+kind+':data.num_workers',issues)
            self.assertIs(fields['lock']['data.num_workers'],value)
            self.assertNotIn('resolved:conflict',issues)

    def test_missing_and_conflict(self):
        a,b,c = lock(),lock(),lock()
        del b['data']['num_workers']
        c['data']['train']['seq_per_img'] = 2
        c['train']['seed'] = 2222
        _,issues = s.n05_fields(1111,a,b,c,a,dict(a,model=dict(num_semantic_classes=8)))
        for tag in ('resolved:missing:data.num_workers','resolved:conflict','request:conflict',
                    'request:mismatch:data.train.seq_per_img','request:mismatch:train.seed'):
            self.assertIn(tag,issues)

    def test_role_and_record(self):
        for field,override in [('execution',False),('configured',False),('source',H),
                               ('input',s.C_TRAIN),('training',s.C_INPUT),('sampling','observed')]:
            self.assertRaises(ValueError,s.require_n05,dict(fake_report(),**{field:override}),1111)
        for flag in ('data.seed_workers','data.isolate_loader_rng','data.num_workers'):
            x = fake_report()
            x['fields']['actual'][flag] = False
            self.assertRaises(ValueError,s.require_n05,x,1111)

    def test_wrong_training_digest_before_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'training.json').write_text('synthetic')
            with self.assertRaisesRegex(ValueError,'training digest'):
                s.audit_n05(tmp,1111)


class Plan(unittest.TestCase):
    def test_same_tokens_wrong_slot_and_rng(self):
        train,tokens,expected = fixtures()
        good = s._verify_row(C,expected,expected,train,tokens)
        proof = dict(seed=1111,ds='S',batch_hashes={'1':s._verify_row(S,expected,expected,train,tokens)})
        rows = s.release(S,proof,1,expected,train,tokens)
        self.assertEqual(rows[0]['target'],[15,3]+[-1]*21)
        self.assertEqual(rows[0]['mask'],[True]*3+[False]*20)
        wrong = copy.deepcopy(expected)
        wrong['refs'][0][1] += 1
        self.assertEqual(s.checked_batch(S,wrong,train,tokens)[0]['tokens'],rows[0]['tokens'])
        for bad in (wrong,dict(expected,worker=1),dict(expected,seed=127)):
            self.assertRaises(ValueError,s._verify_row,C,bad,expected,train,tokens)
            self.assertRaises(ValueError,s.release,S,proof,1,bad,train,tokens)
        self.assertRaises(ValueError,s.release,C,proof,1,expected,train,tokens)
        self.assertRaises(ValueError,s.release,S,proof,2,expected,train,tokens)
        fake = dict(seed=1111,ds='C',n05=fake_report(),batch_hashes={'1':good})
        self.assertRaises(ValueError,s.release,C,fake,1,expected,train,tokens)

    def test_r6_coverage_and_inclusive(self):
        train,tokens,batch = fixtures()
        rng = random.Random(batch['seed'])
        batch['refs'] = [[i,rng.randint(r['start'],r['end'])] for i,r in enumerate(train)]
        self.assertEqual({slot%2 for _,slot in batch['refs']},{0,1})
        record = dict(step=1,common=dict(step=1,ids=batch['ids'],draws=batch))
        self.assertEqual(next(s._observed_batches(S,train,[record])),batch)
        batch['refs'][0][1] ^= 1
        self.assertRaises(ValueError,next,s._observed_batches(S,train,[record]))
        batch['worker'] = 1
        self.assertRaises(ValueError,next,s._observed_batches(S,train,[record]))

    def test_old_generator_offsets_and_iterator_order(self):
        # Fake indices only. No dataset, labels, DataLoader workers or training.
        train = [dict(id=str(i),global_index=i,start=i,end=i) for i in range(6815)]
        report = fake_report()
        gen = s._c_generators(C.seed,report)
        self.assertEqual([gen[p].initial_seed() for p in ('train','val','test')],[1212,1313,1414])
        events = []
        old = next(s._old_c(C,train,report,events))
        actual = next(s.candidate_batches(C,train,n05=report))
        self.assertEqual(old,actual)
        self.assertEqual((events[0][0],events[0][1],events[0][2]),('train',1,actual['seed']))
        self.assertTrue(all(i == slot for i,slot in actual['refs']))
        report['fields']['lock']['data.num_workers'] = 0
        self.assertRaises(ValueError,next,s.candidate_batches(C,train,n05=report))

    def test_s_and_c_tail(self):
        train,tokens,batch = fixtures()
        for key,step,size in ((S,264,22),(C,213,31)):
            tail = dict(batch,step=step,ids=batch['ids'][:size],refs=batch['refs'][:size])
            self.assertEqual(len(s.checked_batch(key,tail,train,tokens)),size)
            self.assertRaises(ValueError,s.checked_batch,key,dict(batch,step=step),train,tokens)

    def test_bad_s_anchor_and_scope(self):
        self.assertEqual(set(s.S_PLAN),set(map(str,SEEDS)))
        proof = dict(ds='S',seed=S.seed,exposures=319630,steps=10000,
                     batch_hashes={str(i):H for i in range(1,10001)},
                     schedule_hashes={str(i):H for i in range(1,10001)},
                     n05=None,sampling='r6-observed',plan=H,workers=H)
        proof['stream'] = digest(proof)
        with self.assertRaisesRegex(ValueError,'historical scope'):
            s.validate_plan(S,proof)


def fake_update(u, ids):
    nonzero = ['detector.semantic_cross_fusion.reliability_gate.2.bias']
    layer = dict.fromkeys(('Q','Z','T','near','valid','changed','pre','post','memory','position',
                           'pad','rho','summary','gate','word','mask','target'),H)
    return dict(step=u,forward_step=u-1,cursor=list(cursor('C',u)),ids=digest(ids),draw=H,
                inputs=dict(ids=ids),loss={'ce':1},lr=lr(u),temperature=[.07,.07],forward=layer,
                before=H,after=H,grad=H,adam=H,scheduler=H,loader=H,rng=H,adam_before=H,
                scheduler_before=H,nonempty=1,backward=nonzero,update=nonzero[:])


class Reuse(unittest.TestCase):
    def test_nonempty_vs_forward(self):
        ids = [str(i) for i in range(32)]
        rows = [fake_update(i,ids) for i in (1,2)]
        proof = dict(prefix=[[digest(ids),H]]*2)
        self.assertEqual(r.compare_updates(C,rows,proof),[1,2])
        rows[0]['nonempty'] = 0
        rows[1]['update'] = ['detector.temp']
        with self.assertRaisesRegex(ValueError,'no effective nonempty'):
            r.compare_updates(C,rows,proof)
        self.assertRaises(ValueError,r.compare_updates,C,rows*2,proof)
        rows[1]['draw'] = digest('different slot')
        self.assertRaises(ValueError,r.compare_updates,C,rows,proof)

    def test_ten_point_selection_and_partial_utility(self):
        rows = [dict(uid=S.uid,split='val',step=u,weight=digest(u),receipt=H,
                     metrics=dict.fromkeys(METRICS,1 if u==10000 else .5)) for u in POINTS]
        item = dict(rows=rows,ranking=[10000]+list(POINTS[:-1]),step=10000,weight=digest(10000))
        self.assertEqual(r.old_selection(S,item,item['weight'])['raw'],10)
        rows[0]['utility'] = r.utility(rows[0].pop('metrics'))
        self.assertEqual(r.old_selection(S,item,item['weight'])['utility_only'],1)
        bad = dict(item,rows=[dict(x,uid=C.uid) for x in rows])
        self.assertRaisesRegex(ValueError,'missing original scores',r.old_selection,C,bad,item['weight'])
        self.assertRaises(ValueError,r.old_selection,S,item,H)
        rows[1]['metrics']['CIDEr'] = math.nan
        self.assertRaises(ValueError,r.old_selection,S,item,item['weight'])
        self.assertRaises(ValueError,r.old_selection,S,dict(item,rows=rows[1:]),item['weight'])

    def test_val_level(self):
        ids = [str(i) for i in range(1190)]
        old = r.val_signature('S',ids,['']*1190,'synthetic')
        self.assertEqual(r.compare_val(old,dict(old,tokens=H)),'text-only')
        self.assertRaises(ValueError,r.compare_val,old,dict(old,bounds=H))
        self.assertRaises(ValueError,r.compare_val,dict(old,tokens=H),old)
        self.assertRaises(ValueError,r.val_signature,'S',ids,['']*1189,'synthetic')

    def test_m_evidence(self):
        pair = dict(old=H,comparison=H)
        m = Key('M','P',1111)
        p = dict(uid=m.uid,scorer=H,receipt=H,input_index=H,common_count=92,boundaries=125,
                 lr_count=10000,common=pair,boundary_stream=pair,schedule=pair)
        self.assertEqual(r.m_scope(m,p)['evidence'],'125 boundaries')
        self.assertRaises(ValueError,r.m_scope,m,dict(p,boundaries=10000))
        arm = Key('M','Pool',1111)
        q = dict(p,uid=arm.uid,extra_count=8,updates=10000,exposures=319954,
                 extra=pair,stream=pair)
        self.assertEqual(r.m_scope(arm,q)['stream'],H)
        self.assertRaises(ValueError,r.m_scope,arm,dict(q,extra_count=7))
        nn = Key('M','NN',1111)
        g = Key('M','G',1111)
        self.assertEqual(r.m_scope(nn,dict(p,uid=nn.uid,updates=2,validation_ids=1333,
                                          training=pair,inference=pair))['updates'],2)
        short = dict(p,uid=g.uid,updates=20,loader_steps=list(range(1,11))+[1001],
                     training=pair,loader=pair)
        self.assertEqual(r.m_scope(g,short)['updates'],20)
        self.assertRaises(ValueError,r.m_scope,g,dict(short,updates=1001))
        linked = [dict(uid=k.uid,scope=dict(common=H,boundaries=H,schedule=H,extra=H,stream=H))
                  for k in HISTORY if k.ds=='M']
        self.assertTrue(r.m_links(linked))
        linked[-1]['scope']['stream'] = digest('other')
        self.assertRaises(ValueError,r.m_links,linked)

    def test_no_arbitrary_identity_or_partial_group(self):
        self.assertEqual(set(r.PINS), {k.uid for k in HISTORY})
        self.assertRaises(ValueError,r.group,{C:{}})
        self.assertRaises(ValueError,r.group,{C:{},S:{},Key('M','G',1111):{}})
        bogus = dict.fromkeys(('weight','prediction','reference','score','val_prediction','val_score',
                               'initial','backend','source','input','vocab','plan',
                               'optimizer','config','recipe'),H)
        self.assertRaises(ValueError,r.identity_check,C,dict(bogus,uid=C.uid))
