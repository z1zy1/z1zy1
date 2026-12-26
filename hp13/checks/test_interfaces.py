"""Projection and grant boundaries with fictional packets only."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .. import dispatch, jobs, protocol, storage
from ..design import FORMAL, HISTORY, TRIAL, SWITCH, Key, digest, canonical, sha
from ..model import Model
from . import fixtures as fx
from .test_protocol import request, attach_freeze, H


class Interfaces(unittest.TestCase):
    def test_initial_config(self):
        key = Key('C','NN',1111)
        m = Model(key,SWITCH[key.arm])
        expected = dict(uid=key.uid,dataset='levir_cc',seed=1111,workers=8,batches=[32,64,1],
                        seq_per_img=1,switches=list(SWITCH['NN']),width=2,vocab=860,length=41,
                        data_classes=7,classes=[8,8])
        self.assertEqual(jobs.configuration(key,expected,m),expected)
        for override in (dict(data_classes=8),dict(classes=[7,8]),dict(width=3),dict(workers=0)):
            self.assertRaises(ValueError,jobs.configuration,key,dict(expected,**override),m)
        q = dict(request(key,'initial'),step=0)
        protocol.validate(q)
        del q['evidence']['N05']
        self.assertRaises(ValueError,protocol.validate,q)

    def test_window_indices(self):
        for ds,n,last in [('S',1190,38),('C',1333,53)]:
            ids = list(range(n))
            normal = jobs.windows(ds,ids,'val')
            self.assertEqual(sum(normal,[]),ids)
            self.assertEqual(len(normal[-1]),last)
            self.assertEqual(jobs.windows(ds,ids,'reload'),[normal[0],normal[len(normal)//2],normal[-1]])
            self.assertEqual(jobs.windows(ds,ids,'test',n-2),[[n-2],[n-1]])
            self.assertRaises(ValueError,jobs.windows,ds,ids,'val',1)

    def test_reject_swapped_manifest(self):
        k = FORMAL[0]
        r = dict(request(k,'test_input'),selection=[k.uid,1000,H])
        attach_freeze(r,H)
        protocol.validate(r)
        self.assertRaises(ValueError,protocol.validate,dict(r,data=digest('other')))
        with tempfile.TemporaryDirectory() as tmp:
            data = canonical(dict(metadata={},ids=['fake'],rows=[{'file':'swap'}]))
            (Path(tmp)/'payload.json').write_bytes(data)
            run = SimpleNamespace(req=dict(r,payload=sha(data)),key=k,view=Path(tmp))
            self.assertRaisesRegex(ValueError,'manifest',dispatch.payload,run)

    def test_distinct_d04(self):
        first = {k.uid:digest(k.uid) for k in HISTORY}
        a = digest(protocol.signoff('candidate',first,common=fx.common()))
        trials = fx.trials(a)
        b = digest(protocol.signoff('authorize',first,a,trials,H,common=fx.common()))
        r = dict(request(FORMAL[0],'formal'),history=first,trials=trials,common=fx.common())
        r['evidence'].update({'D04.candidate':a,'D04.formal':b,'E03':digest(trials),'E04':H})
        protocol.verify_decisions(r)
        r['evidence']['D04.formal'] = a
        self.assertRaises(ValueError,protocol.verify_decisions,r)

    def test_anchor_once(self):
        a,b = [dict(request(Key('C','NN',s),'anchor'),ids=H,prediction=H,reference=H,
                    step=Key('C','NN',s).old_step) for s in (1111,3333)]
        for r in (a,b):
            protocol.validate(r)
        self.assertEqual(storage.logical(a),storage.logical(b))

    def test_package(self):
        self.assertTrue(protocol.hex64(protocol.package()))
        self.assertEqual(set(protocol.RULES),set(dispatch.SCHEMA)|set(protocol.WEIGHT))

    def test_inventory(self):
        from ..inputs import token_projection
        key = FORMAL[0]
        row = dict(id='x',index=1,global_index=5,ds='S',split='train',assets={})
        inventory = [H]*8438
        inventory[1] = digest(row)
        jobs.verify_assets(key,{'x':row},inventory,digest(inventory))
        self.assertRaises(ValueError,jobs.verify_assets,key,{'x':dict(row,global_index=6)},
                          inventory,digest(inventory))
        bounds = [dict(id='t',start=11)]
        self.assertEqual(token_projection(bounds,{'t':['a','b']},{'a':5}),{'11':[2,5,3],'12':[2,1,3]})

    def test_coverage(self):
        import torch
        from ..training import strata
        raw = torch.tensor([[[0,0]],[[0,8]],[[16,0]]])
        probe = dict(changed=torch.tensor([[False],[False],[True]]),rho=torch.tensor([0.,.5,.5]))
        a = strata(Key('S','Full',1111),raw,probe)
        self.assertTrue(a['mixed'])
        self.assertEqual(a['miss'],[False,True,False])
        self.assertEqual(a['same'],[False,True,True])
        self.assertRaises(ValueError,strata,Key('S','NN',1111),raw,probe)
        probe['rho'][1] = 0
        self.assertEqual(strata(Key('S','NN',1111),raw,probe)['hit'],[False,False,True])

    def test_closeout(self):
        from ..resources import closeout
        bill = dict(mode='running',billed=0,unsettled=1,human_seconds=10,
                    calendar_seconds=20,instance_seconds=5)
        inv = dict(inventory=H,allocated=700,retention='all',roles_exited=False)
        r = dict(request='a',uid=FORMAL[0].uid,op='test',split='test',weight=H,start=0,step=1000,seconds=1,cost=1,
                 package=H,data=H,updates=0,pairs=0,physical_calls=1,attempt=1,decoded=27,status='failed')
        done = dict(r,attempt=2,decoded=1200,status='done',receipt=H)
        out = closeout([r,done],bill,inv)
        self.assertEqual(out['per_key'][r['uid']]['decoded'],1227)
        self.assertTrue(out['open_bill'] and out['missing'])
        self.assertRaises(ValueError,closeout,[r,dict(done,decoded=1227)],bill,inv)
        self.assertRaises(ValueError,closeout,[],dict(bill,mode='stopped',stop_receipt=''),inv)

    def test_prior_result_or_active_request(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.object(protocol.Run,'guard',return_value=None):
            run = object.__new__(protocol.Run)
            run.out,run.identity = Path(tmp),H
            registry = run.out/'HP13-24-M0'/'score'
            registry.mkdir(parents=True)
            run.req = dict(request(FORMAL[0],'valscore'),registry=str(registry))
            with self.assertRaisesRegex(RuntimeError,'partial'):
                with storage.attempt(run):
                    run2 = object.__new__(protocol.Run)
                    run2.req,run2.out,run2.identity = dict(run.req,attempt=2),run.out,H
                    with self.assertRaisesRegex(ValueError,'unresolved'):
                        with storage.attempt(run2):
                            self.fail('parallel retry')
                    (run.work/'shared.json').write_text('{}')
                    raise RuntimeError('partial')
            with self.assertRaisesRegex(ValueError,'recover existing'):
                with storage.attempt(run2):
                    self.fail('reissue')
