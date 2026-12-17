import unittest,tempfile,threading,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from utils.hp_flow import drive,keys,index
from utils.hp_store import Journal,initialize,put,identity,sha,encode,parse,inventory
from utils.hp_freeze import freeze
from utils.lsce_ledger import binding
from utils.p0_report import bind_cider
from utils.lsce_protocol import METRICS
import torch

class Crash(Exception):pass

def proof(pre,status):return dict(state=status,idle=True,cost=1,reason='positive fixture evidence')
def ok(*args):return True

def pointset(req,folder):
    out=[]
    for step in range(1000,10001,1000):
        f=folder/('step-%05d'%step)
        b=binding(req,step);buf=io.BytesIO()
        torch.save(dict(binding=b,arm='hp',state=torch.nn.Linear(1,1).state_dict()),buf)
        raw=buf.getvalue()
        put(f/'model.pt',raw)
        info=dict(binding=b,step=step,path=str(f/'model.pt'),sha256=sha(raw),size=len(raw),config_digest=identity(req['config']))
        pred=[dict(image_id='one',caption='synthetic')]
        m=dict.fromkeys(METRICS,.5)
        score=dict(binding=identity(info),metrics=m,cider=bind_cider(['one'],[.5],.5,.5),ids=identity(['one']),
                   prediction_sha256=identity(pred),reference_sha256='ref',scorer='synthetic')
        p=dict(iter=step,checkpoint=info,point_id=identity(b),score_path=str(f/'score.json'),score_sha256=identity(score),
               prediction=str(f/'prediction.json'),metrics=m,binding=identity(info),prediction_sha256=identity(pred))
        for name,obj in [('point',p),('model.metadata',info),('prediction',pred),('score',score)]:put(f/(name+'.json'),encode(obj))
        out.append(p)
    result=dict(steps=10000,lock=identity(req),points=out)
    put(folder/'complete.json',encode(result))
    return result

class Flow(unittest.TestCase):
    def make(self,retries=0):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name).resolve()
        paths=[root/x for x in 'rsh']
        for p in paths:p.mkdir()
        self.calls=[];self.stop=None
        def hook(name):
            if self.stop==name:self.stop=None;raise Crash(name)
        self.rows=keys('formal')
        self.k=next(iter(self.rows))
        self.base=dict(initial='i',scorer='synthetic',ids=['one'],reference='ref')
        policy=dict(failed=retries,unstarted=1,cancel=1)
        plan=dict(zip(('root','store','heads'),map(str,paths)))
        plan.update(batch='synthetic',fixture=True,analysis='pending',rows=self.rows,retry=dict.fromkeys(('formal','predict','score'),policy))
        self.j=Journal(*paths,initialize(plan),hook)
    def runop(self,op='score',repair=False):
        def compute(req,f):
            self.calls.append(req['call'])
            return pointset(req,f) if op=='formal' else dict(value='test')
        base=self.base
        if op=='score':
            if not any(x.startswith('predict/') for x in self.j.events):self.runop('predict')
            parent=self.j.get('predict/'+self.k+'/d001/receipt')
            base=dict(base,prediction_sha256=parent['result'],prediction_call=parent['call'])
        with self.j.writer():
            return drive(self.j,op,self.k,base,ok,compute,ok,repair=repair,proof=proof)
    def snap(self):
        j=self.j
        return len(j.events),j.head,identity(inventory(j.root)),len(inventory(j.root)),len(self.calls)
    def test_interruptions(self):
        for stop in ['dispatch','request','intent','permit','start','return','product','complete','publish','link','receipt','journal','file']:
            with self.subTest(stop=stop):
                self.make();self.runop('predict');self.stop=stop
                with self.assertRaises(Crash):self.runop()
                before=self.snap()
                for i in range(2):
                    try:
                        with self.j.writer():
                            parent=self.j.get('predict/'+self.k+'/d001/receipt')
                            base=dict(self.base,prediction_sha256=parent['result'],prediction_call=parent['call'])
                            drive(self.j,'score',self.k,base,ok,ok,ok,repair=True)
                        reason='verified'
                    except ValueError as e:reason=str(e)
                    after=self.snap()
                    print('boundary',stop,i,before,after,reason)
                    self.assertEqual(before[-1],after[-1])
                    if i:self.assertEqual(before,after)
                    before=after
                if stop in ('complete','publish','link','receipt'):self.assertIn('score/'+self.k+'/d001/receipt',self.j.events)
                else:self.assertNotEqual(reason,'verified')
    def test_retry(self):
        for allow in (0,1):
            self.make(allow)
            self.runop('predict')
            self.stop='start'
            with self.assertRaises(Crash):self.runop()
            self.runop(repair=True)
            before=self.snap()
            def recover(_):
                try:self.runop()
                except (OSError,ValueError) as e:return str(e)
            with ThreadPoolExecutor(2) as pool:reasons=list(pool.map(recover,range(2)))
            if allow:self.runop()
            else:
                with self.assertRaisesRegex(ValueError,'budget'):self.runop()
            print('race',allow,before,self.snap(),reasons)
            self.assertEqual(sum('/predict/' in c for c in self.calls),1)
            self.assertEqual(len(self.calls),1+allow)
    def test_rollback(self):
        self.make();self.runop()
        p=next(self.j.root.rglob('result.json'));p.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'rollback'):self.runop()
        self.make();self.runop()
        (self.j.heads/'000000001').write_bytes(b'0'*64)
        with self.assertRaises(ValueError):self.runop()
        self.make();self.j.anchor='replacement'
        with self.assertRaises(ValueError):self.runop()
    def test_six_and_prefix(self):
        self.make()
        for stop in ('dispatch','intent'):
            self.stop=stop
            with self.assertRaises(Crash):self.runop('formal')
            self.runop('formal',True)
        j=self.j
        for self.k in self.rows:self.runop('formal')
        self.assertEqual(len(self.calls),6)
        loaded=[]
        def load(req,p,b):
            obj=torch.load(io.BytesIO(b),map_location='cpu')
            self.assertEqual(obj['binding'],binding(req,p['iter']))
            self.assertEqual(obj['arm'],'hp')
            torch.nn.Linear(1,1).load_state_dict(obj['state'],strict=True)
            loaded.append(p['iter'])
        with j.writer():
            idx=index(j,'formal')
            self.assertEqual(idx[next(iter(self.rows))]['attempt'],'a002')
            inputs=dict.fromkeys(self.rows,self.base)
            for step in ('selection','frozen','test.lock'):
                before=self.snap();self.stop=step
                with self.assertRaises(Crash):freeze(j,inputs,ok,load,'freeze')
                print('prefix',step,before,self.snap())
            self.assertEqual(loaded,[1000]*6)
            freeze(j,inputs,ok,None,'admit')
            j.record('later',{})
            for _ in range(2):freeze(j,inputs,ok)
            p=next(j.root.rglob('step-02000/model.pt'))
            p.write_bytes(b'replaced');(p.parent/'model.metadata.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'rollback'):freeze(j,inputs,ok)
