"""Pure in-memory release frames. No socket, process, filesystem or grant."""
import io
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from .. import release as wire
from ..design import Key, SWITCH, canonical, digest


class Frame:
    def __init__(self,pid,uid,data=b''):
        self.cred = wire.CREDENTIALS.pack(pid,uid,12)
        self.source = io.BytesIO(data)
        self.sent = b''
        self.endpoint = None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        return False

    def connect(self,addr):
        self.endpoint = addr

    def getsockopt(self,*args):
        return self.cred

    def settimeout(self,t):
        if t<=0:
            raise AssertionError

    def recv(self,n):
        return self.source.read(min(n,131))

    def sendall(self,data):
        self.sent += data

    def shutdown(self,how):
        pass


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.key = k = Key('C','NN',1111)
        self.schedule = {str(u):['picture_%d_%d'%(u,i) for i in range(32)] for u in (1,2,4)}
        self.entries = {}
        for u,names in self.schedule.items():
            self.entries[u] = [dict(step=int(u),ids=names),
                               [dict(id=name,slot=i,tokens=[2,17,3]) for i,name in enumerate(names)]]
        proof = dict(ds=k.ds,seed=k.seed,
                     batch_hashes={u:digest(e) for u,e in self.entries.items()},
                     schedule_hashes={u:digest(ids) for u,ids in self.schedule.items()})
        proof['stream'] = digest(proof)
        self.proof = proof
        self.req = dict(op='compat',key=list(k),uid=k.uid,switches=SWITCH[k.arm],
                        request='example',attempt=1,split='train',start=0,step=2,
                        supplements=[4],expires=1.e11,suspended=False,worker=42,
                        delivery=dict(supervisor_pid=11,worker_pid=41),
                        evidence={'C05.offline':proof['stream']})
        self.run = NS(req=self.req,key=k,resume_commit=None,guard=lambda:None,view=None)
        assets = {i:dict(assets={'A':dict(file='a/'+i)}) for ids in self.schedule.values() for i in ids}
        self.p = dict(proof=proof,schedule=self.schedule,assets=assets)
        self.view = [('payload.json',False),('a',True)]+[('a/'+x,False) for x in assets]
        self.source = io.BytesIO(b''.join(canonical(self.entries.get(str(u),[]))+b'\n'
                                           for u in (1,2,3,4)))
        self.intents = []
        self.out = wire.Outlet(self.req,proof,self.schedule,self.source,
                               lambda step:True,self.reserve)
        self.nonce = b'n'*32

    def reserve(self,item):
        self.intents.append(item)
        return True

    def send(self,channel):
        with patch.object(wire.os,'getpid',return_value=11),patch.object(wire.os,'geteuid',return_value=0):
            return self.out.serve_one(channel)

    def receive(self,channel,u):
        with patch.object(wire,'_inventory',return_value=self.view), \
             patch.object(wire.socket,'socket',return_value=channel), \
             patch.object(wire.os,'getpid',return_value=41), \
             patch.object(wire.os,'geteuid',return_value=42), \
             patch.object(wire.os,'urandom',return_value=self.nonce):
            if not hasattr(self.run,'delivery_window'):
                self.assertEqual(wire.validate(self.run,self.p),[1,2,4])
            return wire.current(self.run,self.p,u)

    def test_round_trip_and_quota(self):
        for u in [1,2,4]:
            # Each fake exchange carries one complete batch only.
            req = self.out.window.request(u,self.nonce.hex())
            incoming = Frame(41,42,canonical(req))
            intent = self.send(incoming)
            outgoing = Frame(11,0,incoming.sent)
            entry = self.receive(outgoing,u)
            self.assertEqual(entry,self.entries[str(u)])
            self.assertEqual(set(json.loads(incoming.sent)),{'entry','request'})
            self.assertEqual(outgoing.endpoint,wire.address(self.req))
            self.assertEqual(json.loads(outgoing.sent),req)
            self.assertEqual(intent,dict(req,entry=digest(entry)))
            with self.assertRaisesRegex(ValueError,'release out of order'):
                self.send(Frame(41,42,canonical(req)))
        self.assertEqual([v['step'] for v in self.intents],[1,2,4])

    def test_identity_before_read(self):
        req = self.out.window.request(1,self.nonce.hex())
        for field,value in [('uid','different'),('attempt',2),('stream',digest(0)),('request','new')]:
            with self.assertRaisesRegex(ValueError,'grant mismatch'):
                self.send(Frame(41,42,canonical(dict(req,**{field:value}))))
        for pid,uid in [(41,0),(42,42)]:
            with self.assertRaisesRegex(ValueError,'release peer'):
                self.send(Frame(pid,uid,canonical(req)))
        with self.assertRaisesRegex(ValueError,'out of order'):
            self.send(Frame(41,42,canonical(dict(req,step=2))))
        self.out.guard = lambda step: False
        with self.assertRaisesRegex(ValueError,'authorization'):
            self.send(Frame(41,42,canonical(req)))
        self.assertEqual((self.source.tell(),self.intents),(0,[]))

    def test_bad_source_and_projection(self):
        bad = dict(self.schedule)
        bad['1'] = bad['1'][::-1]
        with self.assertRaisesRegex(ValueError,'schedule IDs'):
            wire.Window(self.req,self.proof,bad,None)
        bogus = self.entries['1']
        bogus[1][0]['slot'] += 1
        self.out.source = io.BytesIO(canonical(bogus)+b'\n')
        query = Frame(41,42,canonical(self.out.window.request(1,self.nonce.hex())))
        with self.assertRaisesRegex(ValueError,'release batch'):
            self.send(query)
        self.assertEqual((query.sent,self.intents),(b'',[]))

    def test_peer_and_challenge(self):
        channel = Frame(11,42)
        with self.assertRaisesRegex(ValueError,'release peer'):
            self.receive(channel,1)
        self.assertEqual(channel.sent,b'')
        self.setUp()
        wrong = self.out.window.request(1,digest('old'))
        reply = dict(request=wrong,entry=self.entries['1'])
        with self.assertRaisesRegex(ValueError,'release echo'):
            self.receive(Frame(11,0,canonical(reply)),1)
        with self.assertRaisesRegex(ValueError,'out of order'):
            self.receive(Frame(11,0,canonical(reply)),1)

    def test_minimal_view_and_wrong_worker(self):
        wire.check_view(self.p,self.view)
        for forbidden in ('segment.jsonl.gz','released.jsonl.gz','a/other'):
            with self.assertRaisesRegex(ValueError,'view excess'):
                wire.check_view(self.p,self.view+[(forbidden,False)])
        with self.assertRaisesRegex(ValueError,'view missing'):
            wire.check_view(self.p,self.view[:-1])
        with self.assertRaisesRegex(ValueError,'feature set'):
            wire.check_view(dict(self.p,assets={}),self.view)
        with patch.object(wire.os,'getpid',return_value=99),patch.object(wire.os,'geteuid',return_value=42):
            with self.assertRaisesRegex(ValueError,'main process'):
                wire.validate(self.run,self.p)
        self.assertFalse(hasattr(self.run,'delivery_window'))
        with self.assertRaisesRegex(ValueError,'formal range'):
            wire.Window(dict(self.req,op='formal'),self.proof,self.schedule,None)

    def test_failed_intent_or_frame_size(self):
        self.out.reserve = lambda record:False
        req = Frame(41,42,canonical(self.out.window.request(1,self.nonce.hex())))
        with self.assertRaisesRegex(ValueError,'release intent'):
            self.send(req)
        self.assertEqual(req.sent,b'')
        over = Frame(41,42,b'x'*(wire.MAX_REQUEST+1))
        with self.assertRaisesRegex(ValueError,'frame size'):
            self.send(over)
        self.assertEqual(self.intents,[])
