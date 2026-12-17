import unittest,tempfile,os,hashlib
from utils.lsce_selection import *
from utils.p0_report import bind_cider

class Flow(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.base=Path(self.tmp.name).resolve()
        (self.base/'fixture-only').touch()
        self.ref=self.base/'ref'
        self.ref.write_bytes(b'{}')
        self.calls=[0,0]
    def tearDown(self):
        for p in self.base.rglob('*'):
            if p.is_file():p.chmod(0o644)
        self.tmp.cleanup()
    def generate(self):
        self.calls[0]+=1
        return [dict(image_id='i',caption='x')]
    def grade(self,ref,pred,ids,scorer):
        self.calls[1]+=1
        return dict(metrics=dict.fromkeys(METRICS,1.),cider=bind_cider(ids,[1.],1.,1.),
            prediction_sha256=sha(pred),reference_sha256=sha(ref),scorer=scorer)
    def evaluate(self,folder,token):
        return bundle(folder,token,['i'],self.ref,sha(self.ref),'fixture',self.generate,self.grade)
    def plan(self):
        rows=matrix('formal')
        return Ledger(self.base,dict(protocol=PROTOCOL,base=str(self.base),matrix='H123',stage='formal',
           fixture=True,rows=rows,initial={r['logical_key']:'init' for r in rows},scorer='fixture'),True)
    def simulate(self,req,n):
        run=Path(req['train_path'])
        points=[]
        for u in range(1000,n*1000+1,1000):
            f=run/('step-%05d'%u)
            f.mkdir(parents=True)
            w=f/'model.pt'
            b=binding(req,u)
            commit(w,b)
            info=dict(binding=b,path=str(w),step=u,sha256=sha(w),size=w.stat().st_size,config_digest=req['config_digest'])
            commit(f/'model.metadata.json',info)
            p=dict(self.evaluate(f,digest(info)),point_id=digest(b),iter=u,checkpoint=info)
            commit(f/'point.json',p);points.append(p)
        if n==10:commit(run/'complete.json',dict(points=points,lock=digest(req),steps=10000))
    def test_C10_lifecycle(self):
        ledger=self.plan()
        inspect=lambda req:read(Path(req['train_path'])/'complete.json')
        def reload_model(req,p):
            b=binding(req,p['iter'])
            raw=load_bytes(p['checkpoint'],Path(req['train_path']),p['iter'],b,req['config'])
            check(json.loads(raw)==b,'embedded')
        with self.assertRaises(ValueError):require_test({})
        with self.assertRaises(ValueError):Ledger(self.base,ledger.plan)
        with self.assertRaises(ValueError):Ledger(self.base,dict(ledger.plan,rows=ledger.plan['rows'][:-1]),True)
        with self.assertRaises(ValueError):Ledger(self.base,dict(ledger.plan,rows=ledger.plan['rows']*2),True)
        for j,k in enumerate(ledger.keys,1):
            i=1;req=ledger.start(k,i)
            with self.assertRaises(ValueError):ledger.start(k,i)
            if j==7:
                before={x:sha(ledger.accepted(x)) for x in list(ledger.keys)[:6]}
                self.simulate(req,5)
                with self.assertRaises(ValueError):select([{}]*0)
                ledger.terminal(k,1,'after five')
                ledger=self.plan()
                i=2;req=ledger.start(k,i)
                self.assertEqual(before,{x:sha(ledger.accepted(x)) for x in before})
            self.simulate(req,10)
            ledger.terminal(k,i)
            if j==7:ledger=self.plan()
            ledger.accept(k,i,inspect)
            with self.assertRaises(ValueError):ledger.start(k,i+1)
        self.assertEqual(self.calls,[245,245])
        index=ledger.index(inspect)
        commit(self.base/'success.index.json',index)
        receipt=freeze(ledger,reload_model,self.base/'external.json')
        self.assertEqual(len(read(self.base/'validation-recomputed.json')),240)
        self.assertEqual(sha(self.base/'plan.lock.json'),ledger.h)
        with self.assertRaises(ValueError):ledger.external(k,dict(receipt,test='invalid'))
        self.assertFalse((self.base/'evaluations').exists())
        for key in ledger.keys:
            request,p,target=ledger.external(key,receipt)
            self.assertEqual(p['iter'],1000)
            reload_model(request,p)
            self.evaluate(target,digest(p))
        self.assertEqual(self.calls,[269,269])
        with self.assertRaises(ValueError):load_bytes(p['checkpoint'],Path(request['train_path']),1000,'wrong',request['config'])
        with self.assertRaises(ValueError):put(self.base/'plan.lock.json',{})
        self.assertEqual(receipt,freeze(ledger,reload_model,self.base/'external.json'))
        self.assertEqual(self.calls,[269,269])
    def test_C10_commit(self):
        from unittest.mock import patch
        import utils.lsce_ledger as m
        for j,name in enumerate(['prediction.identity.json','score.intent.json','score.identity.json']):
            f=self.base/str(j)
            commit(f/'evaluation.json',{})
            def stop(path,x):
                if path.name==name:raise InterruptedError
                return commit(path,x)
            self.calls=[0,0]
            with patch.object(m,'commit',stop),self.assertRaises(InterruptedError):self.evaluate(f,'k')
            result=self.evaluate(f,'k')
            self.assertEqual(self.evaluate(f,'k'),result)
            self.assertEqual(self.calls,[1,1])
            with self.assertRaises(ValueError):self.evaluate(f,'other')
            with self.assertRaises(ValueError):check_bundle(f,dict(result,score_path=1.),'k',['i'],self.ref,sha(self.ref),'fixture')
        commit(self.base/'orphan/score.json',{})
        with self.assertRaises(ValueError):self.evaluate(self.base/'orphan','k')
    def test_C10_old_entry(self):
        import subprocess,sys
        r=matrix('formal')[0]
        run=self.base/r['logical_key']
        cfg=config(r,run)
        file=self.base/'cfg.json'
        commit(file,cfg)
        for script,args in [('scripts/select_best_snapshot_p1.py',['--exp-dir',str(run)]),
                            ('train_card_spot.py',['--cfg',str(file),'--model','sgc_card','--output_dir',str(run)]),
                            ('test_card_spot.py',['--cfg',str(file),'--model','sgc_card','--result_json',str(run/'pred.json')])]:
            done=subprocess.run([sys.executable,'-B',script,*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            self.assertTrue(done.returncode and ('LSCE reserved' in done.stdout or 'LSCE controller required' in done.stdout),done.stdout[-950:])
            self.assertFalse(run.exists())
    def test_C10_alt_fixture(self):
        import itertools
        from utils.lsce_report import blind_plan
        arms=('l1','l2','l3')
        keys=[]
        for d,ds in enumerate(DATA):
            for i,s in enumerate(SEEDS):
                j=(i+d)%3
                for a in arms[j:]+arms[:j]:
                    k='%s_%s_%s'%(ds,s,a)
                    points=[dict(iter=u,metrics=dict.fromkeys(METRICS,1.),point_id=k+str(u)) for u in range(1000,10001,1000)]
                    keys.append(dict(key=k,arm=a,selected=select(points)))
        check(len(set(x['key'] for x in keys))==18 and {x['arm'] for x in keys}==set(arms),'alt fixture')
        commit(self.base/'fixture18.json',dict(keys=keys,blind=blind_plan(False),fixture=True))
    def test_C10_config(self):
        from utils.a0_p0_protocol import reject_legacy
        from utils.config_validation import validate_resolved_config
        for stage,n in [('trial',8),('formal',24)]:
            self.assertEqual(len(matrix(stage)),n)
            for r in matrix(stage):
                c=config(r,self.base/r['logical_key'])
                with self.assertRaises(ValueError):reject_legacy(c)
                c.train.p0_arm='grid'
                with self.assertRaises(ValueError):validate_resolved_config(c,phase='train')
        for x in (-1,math.nan,math.inf):
            with self.assertRaises(ValueError):numbers(dict.fromkeys(METRICS,x))
        table=[]
        for row in matrix('formal'):
            a=row['arm']
            table.append(dict(row,metrics=dict(dict.fromkeys(METRICS,1.),CIDEr=1.00049 if a=='h' else 1.0001,SPICE=2. if a=='l3' else 1.)))
        self.assertEqual([r['arm'] for r in rank(table)['combined']],['l3','h','l1','l2'])
        alt=[r for r in matrix('formal') if r['arm']!='h']
        self.assertEqual(len(alt),18)
        with self.assertRaises(ValueError):Ledger(self.base,dict(self.plan().plan,rows=alt),True)
        capacity(48<<30,60000,24<<30,10)
        for free,n,bytes_ in [(12,60000,4),(48,200,2),(48,60000,32)]:
            with self.assertRaises(ValueError):capacity(free<<30,n,bytes_<<30,100)

