"""Synthetic source boundaries only. Neither authorization nor any job is issued."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from .. import dispatch as d, evaluation as ev, lineage as l, protocol as pr, reuse, jobs
from ..design import FORMAL,HISTORY,TRIAL,POINTS,Key,canonical,digest,sha
from . import fixtures as f
from .fixtures import H
from .test_protocol import request,attach_freeze


def audit_fixture(data):
    k = next(k for k in FORMAL if k.ds==data['ds'])
    split = data['split']
    ids = digest(data['ids'])
    r = dict(request(k,'testscore' if split=='test' else 'valscore'),ids=ids,
             reference=digest(data['reference']),prediction=digest(data['prediction']))
    if split=='test':
        attach_freeze(r,ids)
    file = dict(ordered=ids,generation_vocab=H,reference=r['reference'],projection=H)
    t = l.ticket(k,split,file,H,r['evidence'].get('G02'))
    r['evidence']['B04.'+split] = digest(t)
    return k,r,t


def archive(k):
    ident = dict.fromkeys('initial backend source input vocab plan optimizer recipe'.split(),H)
    ident.update(uid=k.uid,config=digest({}))
    fields = 'weight prediction reference score val_prediction val_score'.split()
    ident.update({n:digest([k,n]) for n in fields})
    pin = digest([k.uid,k.old_step]+[ident[n] for n in fields])
    return ident,pin


def old_val(k):
    ident,pin = archive(k)
    ids = ['v%d'%i for i in range(1190)]
    c = f.shared(k)
    sig = reuse.val_signature('S',ids,['']*1190,'json')
    binding = dict(uid=k.uid)
    origin = reuse.val_origin(k,ident,sig,c,binding,'json',digest(ids))
    r = dict(request(k,'compatval'),configuration={},ids=digest(ids),step=k.old_step,
             vocab=H,weight=ident['weight'])
    r['evidence'].update(original=digest(origin),**{'C05.contract':digest(c),'C05.offline':c['stream']})
    p = dict(origin=origin,contract=c,original=sig,serializer='json',identity=ident,binding=binding,
             rows=[dict(id=i) for i in ids])
    v = dict(origin=origin,original=sig,current=dict(sig,tokens=H),backend=H,
             model=dict(uid=k.uid,step=k.old_step,purpose='compatval',weight=r['weight'],
                        binding=digest(binding)))
    return r,p,v


class Handoffs(unittest.TestCase):
    def test_val_original_seed_and_token_level(self):
        k,j = Key('S','Full',1111),Key('S','Full',2222)
        with patch.dict(reuse.PINS,{i.uid:archive(i)[1] for i in (k,j)}):
            r,p,v = old_val(k)
            d.historical_link(k,r,p)
            wrong,other,validation = old_val(j)
            with self.assertRaisesRegex(ValueError,'historical identity'):
                d.historical_link(k,wrong,other)
            check = lambda x:reuse.validation_check(k,x,p['identity'],p['contract'],p['origin'])
            self.assertEqual(check(v),'text-only')
            with self.assertRaisesRegex(ValueError,'original VAL source'):
                check(validation)
            with self.assertRaisesRegex(ValueError,'wrong VAL model'):
                check(dict(v,model=validation['model']))
            with self.assertRaisesRegex(ValueError,'historical VAL projection'):
                d.historical_link(k,r,dict(p,serializer='other'))
            recorded = dict(v['original'],tokens=H)
            signed = dict(v['origin'],tokens=True,signature=digest(recorded))
            vv = dict(v,original=recorded,origin=signed)
            self.assertEqual(reuse.validation_check(k,vv,p['identity'],p['contract'],signed),'tokens+text')
            with self.assertRaisesRegex(ValueError,'original VAL source'):
                reuse.validation_check(k,dict(vv,original=v['original']),p['identity'],p['contract'],signed)

    def test_c_seed_pin_and_contract_before_model(self):
        k = Key('C','NN',1111)
        r = dict(request(k,'compatval'),step=k.old_step)
        c = f.shared(k)
        e = r['evidence']
        e.update(original=H,**{'C05.contract':digest(c),'C05.offline':c['stream']})
        pr.validate(r)
        l.authorized_plan(k,c,e)
        with self.assertRaisesRegex(ValueError,'N05 seed pin'):
            pr.validate(dict(r,evidence=dict(e,N05=l.N05_PINS[2222])))
        with self.assertRaisesRegex(ValueError,'C05 contract'):
            l.authorized_plan(k,c,dict(e,**{'C05.offline':H}))
        with patch.object(jobs,'generate') as gen, TemporaryDirectory() as tmp:
            data = canonical(dict(rows=[],words={},proof={},binding={},audit={},serializer='js',
                                  original={},identity={},origin={},contract=f.shared(Key('C','NN',2222))))
            (Path(tmp)/'payload.json').write_bytes(data)
            with self.assertRaisesRegex(ValueError,'common stream identity'):
                d.payload(NS(req=dict(r,payload=sha(data)),key=k,view=Path(tmp)))
            gen.assert_not_called()

    def test_trial_parent_score_and_reuse(self):
        k = TRIAL[0]
        docs = f.trials(H)
        r,p = f.trial(k,H)
        self.assertEqual(l.technical(k,r,p),docs[k.uid])
        for field,part,expected in [('from650','restore','last parent'),('from640','restore','last parent'),
                                    ('main','uid','segment identity'),('raw','generation','raw scoring identity')]:
            q,x = copy.deepcopy((r,p))
            if field=='main':
                x[field]['identity'][part] = TRIAL[1].uid
            else:
                x[field][part] = H
            q['evidence']['trialscore' if field=='raw' else field] = digest(x[field])
            with self.assertRaisesRegex(ValueError,expected):
                l.technical(k,q,x)
        with self.assertRaisesRegex(ValueError,'segment identity'):
            l.technical(k,*f.trial(TRIAL[1],H))
        for field in ('from640','from650','main','raw'):
            with self.assertRaises(KeyError):
                l.technical(k,r,{n:v for n,v in p.items() if n!=field})
        first = {x.uid:digest(x) for x in HISTORY}
        a = digest(pr.signoff('candidate',first,common=f.common()))
        docs = f.trials(a)
        z = docs[k.uid]
        z['parents'] = docs[TRIAL[1].uid]['parents']
        z['seal'] = digest({n:v for n,v in z.items() if n!='seal'})
        with self.assertRaisesRegex(ValueError,'duplicate technical'):
            pr.signoff('authorize',first,a,docs,H,common=f.common())
        with self.assertRaisesRegex(ValueError,'E03 trial document'):
            pr.signoff('authorize',first,a,{x.uid:H for x in TRIAL},H,common=f.common())

    def test_generation_score_model_and_split(self):
        k = FORMAL[0]
        a = f.segment(k,0,1000,'formal')
        g,raw,r,p,_,_ = f.val(k,a)
        r['evidence'].update({'F01.segment':digest(p['segment']),'F02.segment':a['parent']})
        l.training_link(k,r,p)
        with self.assertRaisesRegex(ValueError,'training model binding'):
            l.training_link(k,r,dict(p,proof=dict(p['proof'],sha=H)))
        sr = dict(r,op='valscore',plan=H,initial=H,prediction=g['prediction'],
                  evidence={'val':digest(g),'B04.val':g['audit']})
        l.score_link(k,sr,g)
        with self.assertRaisesRegex(ValueError,'generation to score'):
            l.score_link(k,dict(sr,weight=H),g)
        ledger = [f.candidate(k,t) for t in POINTS]
        raw = [f.artifact(k,t) for t in POINTS]
        self.assertEqual(ev.select(k,ledger,raw)['step'],1000)
        with self.assertRaisesRegex(ValueError,'independent raw'):
            ev.select(k,ledger,copy.deepcopy(ledger))
        raw[0]['raw']['split'] = 'test'
        with self.assertRaisesRegex(ValueError,'raw scoring identity'):
            ev.select(k,ledger,raw)
        raw[0]['raw']['split'] = 'val'
        raw[0]['raw']['request'] = 'another'
        with self.assertRaisesRegex(ValueError,'artifact drift'):
            ev.select(k,ledger,raw)

    def test_original_targets_and_freeze(self):
        winners,reloads = {},{}
        for k in FORMAL:
            a = f.segment(k,0,1000,'formal')
            g,_,r,p,model,targets = f.val(k,a)
            rows = [f.candidate(k,t) for t in POINTS]
            winners[k.uid] = ev.select(k,rows,[f.artifact(k,t) for t in POINTS])
            reloads[k.uid] = f.reload_proof(k,winners[k.uid])
            authority = winners[k.uid]['reload']
            p.update(generation=g,targets=targets,winner=authority)
            r['evidence']['G01'] = digest(authority)
            ev.reload_link(k,r,p)
        self.assertTrue(ev.freeze(winners,reloads,f.histories(),H))
        with self.assertRaisesRegex(ValueError,'first VAL targets'):
            ev.reload_link(k,r,dict(p,targets=dict(rows=['fake'],sha256=digest(['fake']))))
        with self.assertRaisesRegex(ValueError,'first VAL targets'):
            ev.reload_link(k,dict(r,environment=digest('other')),p)
        reloads[k.uid]['proof'] = digest(k.uid)
        with self.assertRaisesRegex(ValueError,'original VAL vs reload'):
            ev.freeze(winners,reloads,f.histories(),H)

    def test_signed_history_vs_rehashed_evidence(self):
        rows = f.histories()
        r = dict(history=d.decisions(rows),common=f.common(),op='freeze',evidence={})
        self.assertEqual(d.history_match(r,rows),r['history'])
        prior = rows[HISTORY[0].uid]
        prior['evidence'] = digest('downgraded')
        prior['decision'] = digest({n:v for n,v in prior.items() if n!='decision'})
        with self.assertRaisesRegex(ValueError,'signed history drift'):
            d.review(NS(req=r),dict(histories=rows))

    def test_approved_vocab_and_references(self):
        from .test_evaluation import synthetic_payload
        data = synthetic_payload('S','test')
        k,r,t = audit_fixture(data)
        l.verify_ticket(k,r,t)
        changed = copy.deepcopy(data['reference'])
        changed['annotations'][0]['caption'] = 'replacement'
        with self.assertRaisesRegex(ValueError,'audited reference'):
            l.verify_ticket(k,dict(r,reference=digest(changed)),t)
        gen = dict(r,op='test',role='generate')
        words = {'5':'road','6':'house'}
        gen['frozen']['items'][k.uid]['vocab'] = gen['vocab'] = t['vocab'] = digest(words)
        gen['evidence']['B04.test'] = digest(t)
        l.verify_ticket(k,gen,t)
        with self.assertRaisesRegex(ValueError,'audited generation'):
            l.verify_ticket(k,dict(gen,vocab=digest({'5':'house','6':'road'})),t)
        with self.assertRaisesRegex(ValueError,'frozen vocabulary'):
            l.verify_ticket(k,dict(gen,evidence=dict(gen['evidence'],**{'B04.test':digest(dict(t,vocab=H))})),
                            dict(t,vocab=H))

    def test_prior_key_segment_and_trial(self):
        k,j = FORMAL[:2]
        prev = l.completion(f.candidate(k,10000))
        r = dict(op='formal',start=0,evidence={'previous_key':digest(prev)},batch='fiction',
                 package=H,common=f.common())
        l.predecessor(j,r,dict(previous=prev))
        bad = dict(prev,step=9000)
        r['evidence']['previous_key'] = digest(bad)
        with self.assertRaisesRegex(ValueError,'formal predecessor'):
            l.predecessor(j,r,dict(previous=bad))
        a = f.segment(k,0,1000,'formal')
        prev = l.completion(f.candidate(k,1000))
        r.update(start=1000,evidence=dict(previous_candidate=digest(prev),restore=a['parent']))
        l.predecessor(k,r,dict(previous=prev,binding=a['binding']))
        r['evidence']['restore'] = H
        with self.assertRaisesRegex(ValueError,'candidate restore'):
            l.predecessor(k,r,dict(previous=prev,binding=a['binding']))
        docs = f.trials(H)
        r.update(op='trial',start=0,evidence={'D04.candidate':H,'E02':H})
        for prior in TRIAL[:2]:
            row = docs[prior.uid]
            r['evidence']['previous_trial'] = digest(row)
            if prior==TRIAL[0]:
                l.predecessor(TRIAL[1],r,dict(previous=row))
            else:
                with self.assertRaisesRegex(ValueError,'trial document'):
                    l.predecessor(TRIAL[1],r,dict(previous=row))

    def test_archived_points_and_M(self):
        k = Key('S','Full',1111)
        i,_ = archive(k)
        rows,index = [],{}
        for t in POINTS:
            row = dict(step=t,uid=k.uid,split='val',receipt=digest(t),weight=H,utility=.2)
            kind = 'utility'
            if t==k.old_step:
                del row['utility']
                row.update(metrics=dict.fromkeys(ev.METRICS,1.),weight=i['weight'],receipt=i['val_score'])
                kind = 'metrics'
            rows.append(row)
            index[str(t)] = dict(uid=k.uid,split='val',step=t,weight=row['weight'],kind=kind,
                                 file=row['receipt'],value=digest(row[kind]),config=i['config'],
                                 prediction=i['val_prediction'])
        a = dict(points=index,identity=digest(i),uid=k.uid)
        reuse.archive_check(k,i,dict(rows=rows),a,digest(a))
        rows[0]['receipt'] = H
        with self.assertRaisesRegex(ValueError,'archive point'):
            reuse.archive_check(k,i,dict(rows=rows),a,digest(a))
        k = Key('M','G',1111)
        h = dict(zip(('input_index','scorer'),reuse.M_ORIGIN['G']),loader_steps=list(range(1,11))+[1001])
        from ..scoring import M_ENV
        a.update(uid=k.uid,normalized=M_ENV,comparison=digest(h),loader_steps=h['loader_steps'])
        reuse.archive_check(k,i,dict(rows=[]),a,digest(a),h)
        h['loader_steps'] = list(range(2,12))+[1001]
        a['comparison'] = digest(h)
        with self.assertRaisesRegex(ValueError,'G loader origin'):
            reuse.archive_check(k,i,dict(rows=[]),a,digest(a),h)

    def test_action_exception_charged(self):
        k = HISTORY[0]
        proof = dict(batch_hashes={str(i):digest(i) for i in [1,2,264]},stream=H)
        actions = jobs.actions(k,proof,[264])
        self.assertEqual([(a['route'],a['step']) for a in actions[-2:]],[('old',264),('new',264)])
        with TemporaryDirectory() as tmp:
            run = NS(work=Path(tmp),req=dict(attempt=1,request='fake'),guard=lambda:None)
            with self.assertRaisesRegex(RuntimeError,'fixture'):
                jobs.measure(run,actions[-2],22,lambda:(_ for _ in ()).throw(RuntimeError('fixture')))
            self.assertEqual(sorted(x.suffix for x in run.work.iterdir()),['.intent','.uncertain'])
            self.assertEqual(jobs.measure(run,actions[-1],22,lambda:H),H)
            self.assertTrue((run.work/'00264-new.done').is_file())

    def test_hidden_slot_and_temperature(self):
        for word in (-1,999,1,False):
            with self.assertRaisesRegex(ValueError,'hidden return slot'):
                ev.audit_event([2,0,word]+[0]*20,'',{},ev.event_bytes([0,5,3]))
        jobs.temperature(.7,.5,.7)
        for args in [(.7,.6,.7),(.3,.3,.4),(.01,.5,.01)]:
            with self.assertRaisesRegex(ValueError,'in-memory temperature'):
                jobs.temperature(*args)

    def test_rolling_trace_not_just_equal_rows(self):
        k = TRIAL[1]
        r,p = f.trial(k,H)
        for name in ('main','from640'):
            p[name]['traces']['645']['grad'] = H
            r['evidence'][name] = digest(p[name])
        with self.assertRaisesRegex(ValueError,'trial rolling chain'):
            l.technical(k,r,p)

    def test_compatibility_observation_and_actions(self):
        from .test_sampling import fake_update
        from ..training import observation_sources
        k = Key('C','NN',1111)
        ids = list(map(str,range(32)))
        rows = [fake_update(u,ids) for u in (1,2)]
        for x in rows:
            x['forward']['D'] = H
            x['observations'] = observation_sources(k,set(x['forward'])-{'word','mask','target'})
            x.update(connected=H,adam_reference=H)
        trace = {n:rows[0][n] for n in ('forward','rng','loss','temperature','observations')}
        trace.update(forward_step=0,inputs=dict(ids=ids[:-1]),nonempty=1)
        i = dict(initial=H,plan=H,backend=H,source=H)
        proof = dict(prefix=[[digest(ids),digest('synthetic')]]*2,plan=H,stream=H,
                     batch_hashes={str(u):digest(u) for u in (1,2,213)})
        x = dict(i,uid=k.uid,compared=True,old_source=H,updates=rows,first_nonempty=1,
                 supplement=[dict(step=213,trace=trace)],actions=jobs.actions(k,proof,[213]))
        self.assertEqual(reuse.compare_compat(k,x,proof,i),[1,2])
        with self.assertRaisesRegex(ValueError,'action coverage'):
            reuse.compare_compat(k,dict(x,actions=x['actions'][:-1]),proof,i)
        del rows[1]['adam_reference']
        with self.assertRaisesRegex(ValueError,'missing digest'):
            reuse.compare_compat(k,x,proof,i)

    def test_reviews_are_not_authorization(self):
        from .test_resources import Capacity
        rows = f.histories()
        hist = d.decisions(rows)
        proofs = {gate:digest({k.uid:hist[k.uid] for k in HISTORY if k.ds==ds})
                  for gate,ds in zip(('D01','D02','D03'),'SCM')}
        a = d.review(NS(req=dict(op='candidate',evidence=proofs)),dict(history=rows))
        docs = f.trials(digest(a))
        instance = Capacity()
        instance.setUp()
        capacity,limits = instance.capacity,instance.limits
        index = {uid:digest(v) for uid,v in docs.items()}
        capacity['trial_index'] = index
        evidence = {'D04.candidate':digest(a),'E03':digest(docs),'E04':digest(capacity),
                    'resume_index':digest(index)}
        r = dict(op='authorize',package=H,batch='fiction',history=hist,common=f.common(),
                 limits=limits,evidence=evidence)
        p = dict(history=rows,trials=docs,capacity=capacity)
        final = d.review(NS(req=r),p)
        self.assertEqual(len(final['formal']),24)
        changed = copy.deepcopy(docs)
        x,y = changed[TRIAL[0].uid],changed[TRIAL[1].uid]
        x['parents'],y['parents'] = y['parents'],x['parents']
        for item in (x,y):
            item['seal'] = digest({n:v for n,v in item.items() if n!='seal'})
        evidence['E03'] = digest(changed)
        with self.assertRaisesRegex(ValueError,'technical source'):
            d.review(NS(req=r),dict(p,trials=changed))

    def test_revocation_precedes_read(self):
        run = object.__new__(pr.Run)
        run.active = True
        run.path = Path('/fiction')
        run.req = dict(expires=1)
        with patch.object(pr,'trusted') as read,self.assertRaisesRegex(ValueError,'revoked'):
            run.guard()
        read.assert_not_called()
        run.req = dict(expires=1.e12)
        run.identity = digest(run.req)
        with patch.object(pr,'trusted',return_value=dict(run.req,suspended=True)) as read, \
                patch.object(pr,'reserve') as reserve,self.assertRaisesRegex(ValueError,'revoked'):
            run.guard()
        reserve.assert_not_called()
        self.assertEqual(read.call_count,1)

    def test_event_disagreement_preserves_text(self):
        item = dict(missing=False,event=ev.event_bytes([3]),buffer=[2]+[0]*22,text='',length=0)
        self.assertEqual(d.diagnose_one(item,{})['end'],1)
        self.assertEqual(d.diagnose_one(dict(item,missing=True),{}),dict(unverified=True))
        self.assertEqual(d.diagnose_one(dict(item,missing=True,event=None),{}),dict(unverified=True))

    def test_c05_signed_plan_drift(self):
        k = Key('C','P',2222)
        c = f.shared(k)
        for field in ('stream','inventory','common','plan','initial'):
            bad = dict(c,**{field:digest('replaced')})
            gates = {'C05.contract':digest(c),'N05':c['n05'],'C05.offline':bad['stream']}
            with self.assertRaisesRegex(ValueError,'C05 contract'):
                l.authorized_plan(k,bad,gates)
