import unittest,tempfile,copy,shutil,os
from pathlib import Path
from unittest.mock import patch
import test_hp_flow as fixture
import test_hp_window as times
from utils.hp_flow import drive
from utils.hp_window import session,window
from utils.hp_store import Journal,identity,inventory,parse,encode
from utils.hp_tables import export
from utils.hp_protocol import matrix,config,scope,guard
from utils.hp_audit import technical,stream
from utils.hp_history import invariants
from utils.hp_freeze import validate_result
from utils.hp_analysis import costs,baseline
from scripts.hp_recovery import stats,utility,archive
from utils.lsce_protocol import METRICS
from utils.p0_report import bind_cider

class Recovery(unittest.TestCase):
    def setUp(self):
        self.f=fixture.Flow()
        self.f.make()
        self.addCleanup(self.f.doCleanups)
        self.j=self.f.j
    def test_tree_reset(self):
        f=self.f
        with self.j.writer():
            with self.assertRaisesRegex(ValueError,'orphan score'):
                drive(self.j,'score',f.k,{},fixture.ok,fixture.ok,fixture.ok)
        f.runop('formal')
        before=f.snap()
        # Swap synthetic result tree with the actual empty pre-dispatch snapshot.
        root=self.j.root
        root.rename(root.with_name('preserved'))
        root.mkdir()
        for _ in range(2):
            with self.assertRaisesRegex(ValueError,'rollback') as e:f.runop('formal')
            print('tree rollback',before,f.snap(),str(e.exception))
            self.assertEqual(f.snap()[-2:],(0,1))
    def test_child_scope(self):
        c=config(matrix('trial')[0],self.j.root/'fixture')
        with scope(c,'trial',lambda:None) as lease:
            other=copy.copy(lease)
            with patch('os.getpid',return_value=lease['pid']+1),patch('os.getppid',return_value=lease['pid']):
                guard(c,'train',worker=True)
                with self.assertRaises(ValueError):guard(c,'train')
        self.assertEqual(other['shared'].value,0)
        with self.assertRaises(ValueError):guard(c,'train',worker=True)
        with self.assertRaises(ValueError):
            with scope(c,'trial',lambda:None,manifest=[]):pass
    def test_session(self):
        case=times.Window()
        case.setUp()
        observed=[]
        def observe(op):
            observed.append(op)
            return case.state if op=='begin' else case.mon
        def sample(i,chunk):return dict(rows=case.rows[i*69:i*69+69])
        budgets=[]
        with self.j.writer():
            def funds(n):budgets.append(n);return n
            report=session(self.j,case.policy,case.seq,funds,sample,observe)
            self.assertEqual(budgets,[6]+[1]*6)
            self.assertEqual(len(report['pairs']),384)
            with self.assertRaises(ValueError):session(self.j,case.policy,case.seq,funds,sample,observe)
            e=self.j.get('window/end')
            for _ in range(2):
                self.assertEqual(window(case.rows,case.seq,case.policy,e['monitor'],e['end']),report)
                self.j.publish('window/receipt','evidence/timing/receipt.json',dict(end=identity(e)))
            self.assertEqual(observed.count('check'),12)
            path=self.j.root/'tables'
            export(path,dict(latency=case.rows))
            with self.assertRaises(ValueError):export(path,dict(latency=case.rows[::-1]))
    def test_val_score(self):
        from utils.hp_train import val_score,sha
        from utils.hp_store import inventory
        root=self.j.root
        ref=root/'ref.json'
        ref.write_bytes(b'{}')
        calls=[]
        def grade(ref,pred,ids,scorer):
            calls.append(1)
            return dict(metrics=dict.fromkeys(METRICS,1.),cider=bind_cider(ids,[1.],1.,1.),
                        prediction_sha256=sha(pred),reference_sha256=sha(ref),scorer=scorer)
        args=(root,'ck',['x'],ref,sha(ref),'fixture',[dict(image_id='x',caption='synthetic')],grade)
        receipt=val_score(*args)
        self.assertEqual(receipt['score_sha256'],inventory(root)['score.json'])
        with self.assertRaises(ValueError):val_score(*args)
        self.assertEqual(calls,[1])
    def test_half_pair(self):
        case=times.Window();case.setUp()
        calls=[]
        def sample(i,chunk):
            calls.append(i)
            if i:raise fixture.Crash
            return dict(rows=case.rows[:69])
        with self.j.writer():
            with self.assertRaises(fixture.Crash):session(self.j,case.policy,case.seq,fixture.ok,sample,lambda _:case.state)
            self.assertIn('window/00/commit',self.j.events)
            self.assertNotIn('window/end',self.j.events)
            for _ in range(2):
                with self.assertRaises(ValueError):session(self.j,case.policy,case.seq,fixture.ok,sample,fixture.ok)
            self.assertEqual(calls,[0,1])
    def test_sources(self):
        m=dict.fromkeys(METRICS,0.)
        b=dict(reference='ref',scorer='s',ids=['x'])
        x=dict(prediction_sha256='h',reference_sha256='ref',scorer='s',metrics=m,cider=bind_cider(['x'],[0],0,0))
        self.assertEqual(validate_result(x,b,'h'),{'x':0.})
        with self.assertRaises(ValueError):validate_result(x,b,'other')
        with self.assertRaises(ValueError):validate_result(dict(x,metrics=dict(m,CIDEr=float('inf'))),b,'h')
        self.assertLess(utility(m),0)
        self.assertEqual(str(stats(.99,1,.96,1,1,0)['I']),'0.03')
        self.assertIsNone(baseline(self.j.root,'second_cc',dict(qualified=False)))
        self.assertEqual(costs('second_cc',[],1,1,dict(h=dict(model_ms=0)))['savings']['h/model_ms']['difference'],'1')
        m=dict(samples=[dict(split='test',rgb='same')],audit_sha256='one',transform_sha256='two')
        invariants(m,dict(m,audit_sha256='new'))
        with self.assertRaises(ValueError):invariants(m,dict(m,samples=[dict(split='test',rgb='wrong')]))
        p=self.j.root
        self.assertEqual(archive(p,{'a.pt':dict(root='/r',remote='/r/a.pt',length=1,sha256='bad')})['a.pt']['recovery'],'index-only')
        (p/'complete.json').write_bytes(encode(dict(stable=150)))
        (p/'coverage.json').write_bytes(encode({'move/out.weight':dict(first=650)}))
        with self.assertRaisesRegex(ValueError,'successor'):technical(p,dict(updates=650))
