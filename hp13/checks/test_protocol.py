"""Proof/state fixtures only: no authorized jobs or real services."""
import copy
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from ..design import ALL,FORMAL,TRIAL,HISTORY,SWITCH,Key,canonical,digest,manifest,sha
from .. import storage, protocol, resources, dispatch
from ..jobs import supplement_steps, compare, verify_release, generation_rows
from . import fixtures as fx
from ..scoring import authorization
from ..sampling import N05_PINS
from ..pixels import checked_bytes

H = digest('fixture')


def request(k,op):
    role,split,_ = protocol.RULES[op]
    stages = set('A01 A02 A03 B01 B02 B03 E01 supplement F03 C04 coverage previous_key N05 previous_candidate'.split())
    stages.update(protocol.RULES[op][2].split())
    stages.update('B04.test B04.val projection E02 C05.contract actions previous_trial'.split())
    evidence = dict.fromkeys(stages,H)
    if k.ds=='C':
        evidence['N05'] = N05_PINS[k.seed]
    return dict(protocol='HP13-v1.2-r2',request='example',batch='fiction',role=role,split=split,
                key=list(k),uid=k.uid,design=digest(manifest()),switches=SWITCH[k.arm],op=op,
                attempt=1,supplements=[264],start=0,step=1000,expires=time.time()+1800,package=H,scope=H,
                payload=H,environment=H,data=H,workers=8,weight=H,order=1,suspended=False,
                evidence=evidence,technical=k.uid.replace('U1-','T11-'))


def attach_freeze(r,ids):
    r.update(ids=ids,vocab=H)
    table = dict(items={k.uid:dict(weight=H,step=1000,ids=ids,package=H,data=H,environment=H,
                                   vocab=H,request='q%d'%i) for i,k in enumerate(FORMAL)},scope=H,proof=H,history={},scorers={'S':H,'C':H})
    table['items'][r['uid']]['request'] = 'example'
    r['frozen'] = table
    r['evidence']['G02'] = digest(table)
    return digest([r['uid'],table['items'][r['uid']],digest(table),r['evidence']['TEST']])


class Scope(unittest.TestCase):
    def test_design(self):
        rows = manifest()
        self.assertEqual((len(rows),len(FORMAL),len(TRIAL),len(HISTORY)),(48,24,8,24))
        self.assertEqual([k.group for k in TRIAL[:2]],['S-Pool','C-Full'])
        self.assertEqual(sorted(k for k in FORMAL if k.seed==1111),sorted(TRIAL))
        self.assertEqual(len({k.uid for k in ALL}),48)
        for k in ALL:
            self.assertEqual(k.old_step is None,k in FORMAL)
        for i,k in enumerate(FORMAL,1):
            r = dict(request(k,'formal'),order=i)
            self.assertEqual(protocol.validate(r),k)
            for bad in [dict(workers=0),dict(uid='U1-C-Full-2222' if k.ds=='S' else 'x'),
                        dict(attempt=2),dict(role='generate'),dict(protocol='HP13_v15'),
                        dict(step=2000),dict(split='test'),dict(suspended=True)]:
                self.assertRaises(ValueError,protocol.validate,dict(r,**bad))

    def test_full_signatures(self):
        history = {k.uid:H for k in HISTORY}
        first = protocol.signoff('candidate',history,common=fx.common())
        t = fx.trials(digest(first))
        final = protocol.signoff('authorize',history,digest(first),t,H,common=fx.common())
        self.assertEqual(final['formal'],[k.uid for k in FORMAL])
        self.assertRaises(ValueError,protocol.signoff,'authorize',history,H,t,H,common=fx.common())
        self.assertRaises(ValueError,protocol.signoff,'authorize',history,digest(first),{},H,common=fx.common())
        self.assertRaises(ValueError,protocol.signoff,'candidate',{})
        for k in TRIAL:
            r = dict(request(k,'trial'),step=650)
            protocol.validate(r)
            r['evidence'].pop('D04.candidate')
            self.assertRaises(ValueError,protocol.validate,r)
        r = request(FORMAL[0],'formal')
        r['evidence'].pop('D04.formal')
        self.assertRaises(ValueError,protocol.validate,r)

    def test_legacy_boundary(self):
        k = HISTORY[0]
        r = dict(request(k,'compat'),step=2)
        self.assertEqual(protocol.validate(r),k)
        for bad in [dict(step=3),dict(start=1),dict(workers=4),dict(attempt=2)]:
            self.assertRaises(ValueError,protocol.validate,dict(r,**bad))
        self.assertEqual(supplement_steps('S',264),[264])
        self.assertEqual(supplement_steps('C',1),[213])
        self.assertEqual(supplement_steps('C',5),[5,213])
        self.assertRaises(ValueError,compare,dict(layer='a'),dict(layer='b'))
        with patch.object(protocol.Run,'guard',return_value=None):
            # Isolated action counter, no model, job or optimizer.
            run = object.__new__(protocol.Run)
            run.active,run.key,run.req,run.issued,run.extra = True,k,r,set(),{264}
            lease = run.issue('old')
            lease.check(k,'compat',1,'step')
            lease.reference(k,0)
            lease.check(k,'compat',2,'step')
            lease.reference(k,1)
            self.assertRaises(ValueError,lease.check,k,'compat',3,'step')
            self.assertRaises(ValueError,run.issue,'old')
            self.assertRaises(ValueError,run.issue,'new',3)
            one = run.issue('old',264)
            self.assertRaises(ValueError,one.check,k,'compat',1,'step')
            one.check(k,'compat',1,'forward')
            self.assertRaises(ValueError,one.check,k,'compat',1,'forward')

    def test_n05_required(self):
        key = Key('C','NN',1111)
        r = dict(request(key,'compat'),step=2)
        del r['evidence']['N05']
        self.assertRaises(ValueError,protocol.validate,r)

    def test_real_entry_denies(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'unissued'
            self.assertRaises((ValueError,FileNotFoundError),dispatch.open_request,str(path))
            self.assertRaises(ValueError,dispatch.open_request,None)
            self.assertRaises(ValueError,authorization,None)
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_role_view(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            p = path/'a'
            p.mkdir()
            (path/'old').write_bytes(b'old-root')
            (p/'link').symlink_to(path/'old')
            for ref in ('../old','link',path/'old'):
                self.assertRaises(ValueError,protocol.boundary,p,ref)
            self.assertRaises(ValueError,protocol.safe_id,'../other')
            self.assertRaises(ValueError,checked_bytes,p,dict(id='i',phase='B'),'A','i')
            self.assertRaises(ValueError,generation_rows,TRIAL[0],'val',[dict(reference='hidden')])

    def test_same_words_wrong_slot(self):
        k = FORMAL[0]
        row = [dict(id='x',slot=3,tokens=[2,5,3])]
        entry = [dict(step=1,ids=['x']),row]
        proof = dict(ds=k.ds,seed=k.seed,batch_hashes={'1':digest(entry)})
        verify_release(k,proof,1,entry)
        row[0]['slot'] = 4
        self.assertRaises(ValueError,verify_release,k,proof,1,entry)

    def test_freeze_selection(self):
        k = FORMAL[0]
        req = dict(request(k,'test'),lock=H,selection=[k.uid,1000,H],frozen_request='example')
        attach_freeze(req,H)
        protocol.validate(req)
        for fields in [dict(request='other'),dict(ids=digest('other')),dict(weight=digest('x')),
                       dict(step=2000),dict(selection=[H,1000,H])]:
            self.assertRaises(ValueError,protocol.validate,dict(req,**fields))
        for old in HISTORY:
            self.assertRaises(ValueError,protocol.validate,dict(req,uid=old.uid,key=list(old),
                              switches=SWITCH[old.arm],selection=[old.uid,1000,H]))
        self.assertEqual(storage.logical(req),storage.logical(dict(req,batch='renamed',request='other')))
        self.assertNotEqual(storage.invariant(req),storage.invariant(dict(req,environment=digest('wrong'))))


class CommitTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.ids = ['x','y']
        self.binding = dict(ids=digest(self.ids),weight=H,backend=H)
        self.empty = dict(buffer=[2]+[0]*22,text='',length=0,event=None)

    def journal(self,n,binding=None):
        j = storage.Journal(self.root/'journal',binding or self.binding,self.ids,n,lambda:None)
        self.addCleanup(j.close)
        return j

    def test_prefix_and_score_failure(self):
        j = self.journal(1)
        j.begin(0)
        j.commit(0,'x',self.empty)
        j.close()
        self.assertRaises(ValueError,self.journal,1)
        self.assertRaises(ValueError,self.journal,2,dict(self.binding,backend=digest('wrong')))
        b = self.journal(2)
        self.assertRaises(ValueError,b.begin,0)
        b.begin(1)
        self.assertRaises(ValueError,b.commit,1,'x',self.empty)
        b.commit(1,'y',self.empty)
        seal,pred,rows = b.seal()
        self.assertTrue(all(r['missing'] for r in rows))
        self.assertEqual(seal['prediction'],digest(pred))
        b.close()
        self.assertRaises(ValueError,self.journal,3)
        score = dict(request(FORMAL[0],'testscore'),seal=seal,ids=seal['ids'],reference=H,
                     prediction=digest(pred),selection=[FORMAL[0].uid,1000,H],attempt=2,previous=1)
        seal['issued'] = attach_freeze(score,seal['ids'])
        score['evidence'].update(recovery=H,H01=digest(seal))
        protocol.validate(score)
        self.assertRaises(ValueError,protocol.validate,dict(score,prediction=H))
        seal['issued'] = H
        score['evidence']['H01'] = digest(seal)
        self.assertRaises(ValueError,protocol.validate,score)

    def test_ambiguous(self):
        j = self.journal(1)
        j.begin(0)
        j.close()
        self.assertRaises(ValueError,self.journal,2)

    def test_tampered(self):
        j = self.journal(1)
        j.begin(0)
        j.commit(0,'x',self.empty)
        with j.db:
            j.db.execute('UPDATE entries SET h=?',(H,))
        j.close()
        self.assertRaises(ValueError,self.journal,2)

    def test_staging_and_readback(self):
        dst = self.root/'committed'
        def stop(path):
            raise ValueError('interrupted')
        self.assertRaises(ValueError,storage.publish,dst,lambda f:f.write(b'a'),stop,lambda:None)
        self.assertFalse(dst.exists())
        self.assertEqual(len(list(self.root.iterdir())),1)
        storage.record(dst,{'bytes':1},lambda:None)
        self.assertRaises(ValueError,storage.record,dst,{'bytes':2},lambda:None)
        alias = self.root/'alias'
        os.link(dst,alias)
        self.assertEqual(resources.allocated([dst,alias]),dst.stat().st_blocks*512)

    def test_rolling(self):
        for k in (FORMAL[3],FORMAL[-1]):
            records = []
            for i in range(3):
                item = dict(uid=k.uid,step=1000*(i+1),state=dict(sha=digest(i)),model=dict(sha=H),
                            parent=digest(records[-1]) if records else None,
                            identity=dict(batch='this',op='formal'))
                records.append(item)
            approve = digest(['this',k.uid,'two-generations',records])
            self.assertEqual(storage.retirement_candidate(records,k.uid,'this',approve),digest(0))
            self.assertRaises(ValueError,storage.retirement_candidate,records,k.uid,'this',None)
            records[-1]['parent'] = H
            self.assertRaises(ValueError,storage.retirement_candidate,records,k.uid,'this',approve)

    def test_physical_claims(self):
        root = self.root/'HP13-24-M0'/'generate'
        root.mkdir(parents=True)
        with patch.object(protocol.Run,'guard',return_value=None):
            run = object.__new__(protocol.Run)
            run.req = dict(request(FORMAL[0],'test'),registry=str(root))
            run.out,run.identity = self.root,H
            with storage.attempt(run):
                storage.record(run.work/'result.json',{},run.guard)
            run.req['attempt'] = 2
            with self.assertRaises(ValueError):
                with storage.attempt(run):
                    self.fail('duplicate attempt')
            run.req.update(request='again',batch='other',attempt=1)
            with self.assertRaises(sqlite3.IntegrityError):
                with storage.attempt(run):
                    self.fail('reissued')


class BudgetTests(unittest.TestCase):
    def test_scenarios(self):
        self.assertEqual(len({(s,c,m) for s in (True,False) for c in (True,False)
                              for m in range(7)}),28)
        for s in (True,False):
            for c in (True,False):
                for m in range(7):
                    a = resources.estimate(s,c,list(SWITCH)[:m],generations=2)
                    self.assertEqual(a['formal'],24+3*(s+c+m))
                    self.assertEqual(a['trial']*662,a['trial_updates'])
        x = resources.estimate(generations=2)
        self.assertEqual([x[k] for k in ('updates','train_pairs','trial_updates','trial_pairs',
            'max_updates','max_decode','scores','event_bytes','gib')],
            [240000,7674036,5296,169363,245320,355873,278,2289024,61.35])
        self.assertEqual(resources.estimate()['gib'],115.35)

    def test_space(self):
        mib = resources.MiB
        x = dict(resident=mib,cache=0,failed=0,other=0,exit=2048*mib,archive=0,quota=4000*mib,
                 inode_need=50,inode_quota=100,staging=0,third=240*mib,static=0,handles=0,
                 static_verified=True,copy_permit=None)
        resources.check_space(x,3000*mib,100)
        for y in [dict(handles=1000*mib),dict(archive=2049*mib),dict(static_verified=False),
                  dict(inode_quota=49),dict(quota=2500*mib)]:
            self.assertRaises(ValueError,resources.check_space,dict(x,**y),3000*mib,100)

    def test_balance(self):
        x = dict(billed=2,unsettled=1,balance=5,cap=7,gpu_used=0,cpu_used=0,gpu_left=0,cpu_left=0,
                 gpu_limit=1800,cpu_limit=0,gpu_rate=2,cpu_rate=1,quantum=60,exit_seconds=1800,
                 price_until=3000,deadline=2200,other_cost=0,controller='x',handover='y',mode='gpu')
        self.assertEqual(resources.check_budget(x,1),2)
        for y in [dict(exit_seconds=1500),dict(cap=3),dict(balance=0),dict(price_until=0)]:
            self.assertRaises(ValueError,resources.check_budget,dict(x,**y),1)

    def test_attempt_accounting(self):
        x = dict(request='a',attempt=1,status='failed',cost=4,seconds=6)
        y = dict(x,attempt=2,status='done')
        self.assertEqual(resources.reconcile([x,y])['physical'],2)
        self.assertRaises(ValueError,resources.reconcile,[x,x])
        self.assertRaises(ValueError,resources.reconcile,[y,dict(y,attempt=3)])
