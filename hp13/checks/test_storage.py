"""Synthetic durability faults. No operator, real checkpoint or dataset access."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from .. import storage
from ..design import TRIAL, digest, canonical, cursor, sha


H = digest('fixture')
ROW = dict(text='kept',buffer=[1,0],length=1,event=None)


class JournalFaults(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'rows'
        self.ids = ['i','j']
        self.binding = dict(ids=digest(self.ids))
        self.j = storage.Journal(self.path,self.binding,self.ids,1,lambda:None)
        self.addCleanup(self.j.close)
        for i,uid in enumerate(self.ids):
            self.j.begin(i)
            self.j.commit(i,uid,ROW)

    def blocked(self,why):
        with self.assertRaisesRegex(ValueError,why):
            self.j.seal()
        self.assertEqual(self.j.db.execute('SELECT COUNT(*) FROM seal').fetchone(),(0,))

    def tamper(self,rehash,**fields):
        db = self.j.db
        raw,h = db.execute('SELECT payload,h FROM entries WHERE i=1').fetchone()
        changed = canonical(dict(json.loads(raw),**fields))
        with db:
            db.execute('UPDATE entries SET payload=?,h=? WHERE i=1',(changed,sha(changed) if rehash else h))

    def test_text_same_session(self):
        self.tamper(False,text='changed')
        self.blocked('changed journal bytes')

    def test_recomputed_tail(self):
        self.tamper(True,text='other')
        self.blocked('changed journal head')

    def test_recomputed_parent(self):
        self.tamper(True,parent=H)
        self.blocked('ambiguous prefix')

    def test_missing_intent(self):
        with self.j.db:
            self.j.db.execute('DELETE FROM intent WHERE i=1')
        self.blocked('execution uncertain')

    def test_different_attempt(self):
        with self.j.db:
            self.j.db.execute('UPDATE intent SET a=2 WHERE i=1')
        self.blocked('intent attempt')

    def test_inconsistent_missing(self):
        self.tamper(True,missing=False)
        self.blocked('ambiguous prefix')

    def test_only_event_missing(self):
        seal,pred,rows = self.j.seal()
        self.assertEqual([x['caption'] for x in pred],['kept','kept'])
        self.assertTrue(all(x['missing'] for x in rows))
        self.assertEqual(seal['prediction'],digest(pred))
        with self.assertRaisesRegex(ValueError,'sealed'):
            self.j.seal()
        with self.assertRaisesRegex(ValueError,'sealed'):
            storage.Journal(self.path,self.binding,self.ids,2,lambda:None)


class Interrupted(unittest.TestCase):
    def fake(self,op,role):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        registry = root/'HP13-24-M0'/role
        registry.mkdir(parents=True)
        k = TRIAL[0]
        r = dict(uid=k.uid,key=list(k),op=op,role=role,attempt=1,batch='B',request='r',
                 package=H,split='test',start=0,step=650,registry=str(registry),
                 segment_identity=H,ids=digest(['i']),vocab=H,evidence={'G02':H,'TEST':H,'B04.test':H},
                 frozen=dict(items={k.uid:dict(vocab=H)}))
        return SimpleNamespace(req=r,key=k,out=root,guard=lambda:None,identity=H)

    def test_publication_and_post_link(self):
        for linked in (True,False):
            run = self.fake('input','audit')
            obj = dict(answer='completed')
            with self.assertRaisesRegex(RuntimeError,'outage'):
                with storage.attempt(run):
                    if linked:
                        storage.finish(run,obj)
                    else:
                        storage._note(run,'result',obj)
                    raise RuntimeError('outage')
            run.req['attempt'] = 2
            with storage.attempt(run):
                self.assertEqual(run.adopted,obj)
                storage.finish(run,run.adopted)

    def test_sealed_test_taken_over(self):
        run = self.fake('test','generate')
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            with storage.attempt(run):
                j = storage.Journal(run.out/'predictions.sqlite',storage.test_binding(run.req),
                                    ['i'],1,run.guard)
                try:
                    j.begin(0)
                    j.commit(0,'i',ROW)
                    storage.seal_context(run,dict(model=H,temperature=[[1,1]]))
                    seal,pred,rows = j.seal()
                finally:
                    j.close()
                raise RuntimeError('interrupted')
        run.req['attempt'] = 2
        with storage.attempt(run):
            self.assertEqual(run.adopted['seal'],seal)
            self.assertEqual(run.adopted['prediction'],pred)
            self.assertEqual(storage._read(run.work/'events.json'),rows)
            storage.finish(run,run.adopted)

    def test_anchor_partial(self):
        run = self.fake('anchor','score')
        with self.assertRaisesRegex(RuntimeError,'outage'):
            with storage.attempt(run):
                first = run.work
                for name in ('original','cold'):
                    storage.score_intent(run,name)
                    (first/name).mkdir()
                    storage.finish_score(run,name,dict(request='r',attempt=1,layout=name,
                                                       attempt_dir=str(first/name)))
                raise RuntimeError('outage')
        run.req['attempt'] = 2
        with storage.attempt(run):
            self.assertEqual(list(run.recovered),['original','cold'])
            self.assertEqual(run.layout_paths['cold'],first/'cold')
            self.assertEqual(run.layout_paths['warm'],run.work/'warm')
            with self.assertRaisesRegex(ValueError,'completed score layout'):
                storage.score_intent(run,'cold')
            self.assertFalse((run.work/'cold').exists())
            storage.finish(run,dict(status='synthetic'))

    def test_known_failure_and_no_duplicate_layout(self):
        from subprocess import CalledProcessError
        run = self.fake('anchor','score')
        with self.assertRaisesRegex(RuntimeError,'outage'):
            with storage.attempt(run):
                storage.score_intent(run,'original')
                origin = run.work/'original'
                origin.mkdir()
                (origin/'started.json').write_bytes(b'{}')
                argv = ['mock',str(origin/'access.allow'),str(origin/'opens')]
                storage.score_failed(run,'original',CalledProcessError(1,argv))
                raise RuntimeError('outage')
        run.req['attempt'] = 2
        with storage.attempt(run):
            self.assertEqual(run.recovered,{})
            self.assertIsNone(run.adopted)
            storage.score_intent(run,'original')
            storage.finish(run,dict(status='synthetic'))

    def test_unknown_generation(self):
        run = self.fake('val','generate')
        with self.assertRaisesRegex(RuntimeError,'outage'):
            with storage.attempt(run):
                storage.generation_intent(run)
                raise RuntimeError('outage')
        run.req['attempt'] = 2
        with self.assertRaisesRegex(ValueError,'unresolved generation'):
            with storage.attempt(run):
                self.fail('reissued')
        self.assertFalse((run.out/'a0002').exists())

    def test_score_execution_uncertain(self):
        run = self.fake('anchor','score')
        with self.assertRaisesRegex(RuntimeError,'outage'):
            with storage.attempt(run):
                storage.score_intent(run,'original')
                (run.work/'original').mkdir()
                (run.work/'original'/'started.json').write_bytes(b'{}')
                raise RuntimeError('outage')
        run.req['attempt'] = 2
        with self.assertRaisesRegex(ValueError,'recover existing'):
            with storage.attempt(run):
                self.fail('physical reissue')
        self.assertFalse((run.out/'a0002').exists())

    def trial(self,run,end,close):
        commits,traces = {},{}
        parent,rolling = None,H
        path = run.work/'trajectory.jsonl.gz'
        with gzip.open(path,'xb') as stream:
            for u in range(1,end+1):
                row = dict(step=u)
                row['rolling'] = rolling = digest([rolling,row])
                stream.write(canonical(row)+b'\n')
                if u>640:
                    traces[str(u)] = row
                if u in (640,650):
                    obj = dict(identity=storage.physical(run.req),uid=run.key.uid,step=u,parent=parent)
                    for key in (('state',) if u==640 else ('state','model')):
                        data = canonical([key,u])
                        obj[key] = dict(step=u,parts=H,sha=sha(data))
                        base = '%05d.%s.'%(u,key)
                        (run.work/(base+'pt')).write_bytes(data)
                        (run.work/(base+'proof')).write_bytes(canonical(obj[key]))
                    (run.work/('%05d.committed'%u)).write_bytes(canonical(obj))
                    commits[str(u)] = obj
                    parent = digest(obj)
        if close:
            output = dict(start=0,end=end,identity=storage.physical(run.req),parent=parent,
                          cursor=list(cursor(run.key.ds,end)),rolling=rolling,restore=None,
                          binding=dict(uid=run.key.uid),commits=commits,traces=traces)
            storage.stage_segment(run,output)
            if close!='stage-only':
                storage.finish_segment(run,output,path)
        raise RuntimeError('after work')

    def test_unclosed_and_verified_end(self):
        for closed in (True,False,'stage-only'):
            run = self.fake('trial','train')
            with self.assertRaisesRegex(RuntimeError,'after work'):
                with storage.attempt(run):
                    self.trial(run,650,closed)
            run.req['attempt'] = 2
            if closed:
                with storage.attempt(run):
                    self.assertEqual(run.adopted['end'],650)
                    self.assertEqual(run.adopted['identity']['attempt'],1)
                    storage.finish(run,run.adopted)
            else:
                with self.assertRaisesRegex(ValueError,'unresolved completed segment'):
                    with storage.attempt(run):
                        self.fail('replayed completed work')
                self.assertFalse((run.out/'a0002').exists())

    def test_preserve_640(self):
        run = self.fake('trial','train')
        with self.assertRaisesRegex(RuntimeError,'after work'):
            with storage.attempt(run):
                self.trial(run,640,False)
        run.req['attempt'] = 2
        with storage.attempt(run):
            self.assertIsNone(run.adopted)
            self.assertEqual((len(run.resume_rows),run.resume_commit['step']),(640,640))
            with self.assertRaisesRegex(ValueError,'recovery prefix'):
                storage.check_prefix(run,dict(committed_prefix=dict(end=0,hashes={})))
            storage.check_prefix(run,dict(committed_prefix=dict(end=640,hashes=run.prior_steps)))
            storage.finish(run,dict(status='synthetic'))
