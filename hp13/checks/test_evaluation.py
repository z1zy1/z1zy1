"""Synthetic events and isolated arithmetic, no model, file scorer or Java invocation."""
import copy
import inspect
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from hp13 import analysis as a, evaluation as e, scoring as s
from .fixtures import candidate, artifact, reload_proof
from hp13.design import FORMAL, HISTORY, POINTS, SEEDS, SIZES, digest


def fake_output(choices, size=23):
    # No learned operations: deterministic control codes only.
    import torch

    class Fake:
        training = False
        seq_length = size

        @staticmethod
        def core(ids, mask, z, diagonal_mask):
            return int(mask[0].sum().item())-1,None

        @staticmethod
        def logit(index):
            tensor = torch.zeros(1,size,8)
            tensor[0,index,1] = 100
            tensor[0,index,choices[index]] = 10
            return tensor

    return e.greedy(Fake(),torch.zeros(1),{5:'token'})[0]


def synthetic_payload(ds,split):
    ids = ['id-%d'%i for i in range(SIZES[ds][1 if split=='val' else 2])]
    count = [2]+[3]*3+[4]*5+[5]*1218 if (ds,split)==('S','test') else [5]*len(ids)
    rows = []
    for i,n in zip(ids,count):
        for _ in range(n):
            rows.append(dict(image_id=i,id=len(rows),caption='same'))
    return dict(ds=ds,split=split,ids=ids,prediction=[dict(image_id=i,caption='') for i in ids],
                reference=dict(images=[dict(id=i) for i in ids],annotations=rows))


class DecoderTests(unittest.TestCase):
    def audit(self,row):
        return e.audit_event(row['buffer'],row['text'],{5:'token'},row['event'])

    def test_empty_collision(self):
        first = fake_output([3])
        zero = fake_output([0,3])
        self.assertEqual(first['buffer'],zero['buffer'])
        self.assertEqual(first['text'],'')
        self.assertEqual(self.audit(first)['end'],1)
        self.assertIsNone(self.audit(first)['zero'])
        self.assertEqual(self.audit(zero)['zero'],1)
        self.assertEqual(self.audit(zero)['end'],2)

    def test_sep(self):
        r = fake_output([4,5,3])
        self.assertEqual((r['length'],r['text']),(2,' token'))
        self.assertEqual(self.audit(r)['visible'],1)

    def test_last(self):
        for size in (23,41):
            last = fake_output([5]*(size-1)+[3],size)
            end = fake_output([5]*size,size)
            self.assertEqual(last['buffer'],end['buffer'])
            self.assertEqual(self.audit(end)['internal'],'limit')
            self.assertEqual(self.audit(last)['end'],size)
            self.assertEqual(self.audit(last)['slots'],size-1)
            self.assertEqual(self.audit(last)['stop'],'exhausted')
            self.assertLessEqual(len(bytes.fromhex(last['event'])),64)

    def test_bad_evidence(self):
        row = fake_output([5,0,3])
        for event in (None,'00',e.event_bytes([5,5,3])):
            with self.assertRaises(ValueError):
                self.audit(dict(row,event=event))
        with self.assertRaises(ValueError):
            e.event_bytes([3,5])

    def test_reloads(self):
        for ds in ('S','C','M'):
            ids = list(range(SIZES[ds][1]))
            rows = [dict(buffer=[2]+[0]*(22 if ds=='S' else 40),length=0,text='') for _ in ids]
            proof = e.targets(ds,ids,rows)
            self.assertEqual([x['position'] for x in proof['rows']],
                             [1,595,1190] if ds=='S' else [1,667,1333])
            batches = [(order,[rows[i] for i in order]) for _,order in e.reload_batches(ds,ids)]
            self.assertEqual(sum(len(y) for _,y in batches),166 if ds=='S' else 181)
            self.assertEqual(e.verify_reload(ds,ids,proof,batches),proof['sha256'])
            batches[-1][0].reverse()
            with self.assertRaises(ValueError):
                e.verify_reload(ds,ids,proof,batches)


class SelectTests(unittest.TestCase):
    def setUp(self):
        self.key = FORMAL[3]
        self.rows = [candidate(self.key,t) for t in POINTS]
        self.raw = [artifact(self.key,t) for t in POINTS]

    def test_selection(self):
        winner = e.select(self.key,self.rows,list(reversed(self.raw)))
        self.assertEqual(winner['step'],1000)
        self.rows[-1] = candidate(self.key,10000,1.+1.e-13)
        self.raw[-1] = artifact(self.key,10000,1.+1.e-13)
        self.assertEqual(e.select(self.key,self.rows,self.raw)['step'],10000)

    def test_missing_duplicate(self):
        for rows in (self.rows[:-1],self.rows[1:]+[self.rows[1]]):
            with self.assertRaises(ValueError):
                e.select(self.key,rows,copy.deepcopy(rows))

    def test_score_rejection(self):
        for v in (-1,True,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                e.utility(dict(self.rows[0]['metrics'],CIDEr=v))
        changed = copy.deepcopy(self.raw)
        changed[0]['raw']['weight'] = digest(0)
        with self.assertRaises(ValueError):
            e.select(self.key,self.rows,changed)

    def test_freeze(self):
        winners,reloads = {},{}
        for k in FORMAL:
            rows = [candidate(k,t) for t in POINTS]
            winner = e.select(k,rows,[artifact(k,t) for t in POINTS])
            winners[k.uid] = winner
            reloads[k.uid] = reload_proof(k,winner)
        history = {k.uid:dict(step=k.old_step,decision=digest(k.uid)) for k in HISTORY}
        self.assertEqual(len(e.freeze(winners,reloads,history,digest('scope'))),64)
        reloads[FORMAL[-1].uid]['step'] = 9000
        with self.assertRaises(ValueError):
            e.freeze(winners,reloads,history,digest('scope'))
        reloads[FORMAL[-1].uid]['step'] = 1000
        del history[HISTORY[0].uid]
        with self.assertRaises(ValueError):
            e.freeze(winners,reloads,history,digest('scope'))


class ScoreTests(unittest.TestCase):
    def test_empty_and_duplicates(self):
        p = synthetic_payload('S','test')
        counts = s.validate(p)
        self.assertEqual(sum(counts.values()),6121)
        p['prediction'][0]['event'] = 'forbidden'
        with self.assertRaises(ValueError):
            s.validate(p)
        del p['prediction'][0]['event']
        p['reference']['annotations'].pop()
        with self.assertRaises(ValueError):
            s.validate(p)

    def test_ref_reorder(self):
        p = synthetic_payload('C','val')
        from ..lineage import verify_ticket
        from .test_handoffs import audit_fixture
        k,r,t = audit_fixture(p)
        verify_ticket(k,r,t)
        before = digest(p)
        p['reference']['annotations'].reverse()
        self.assertNotEqual(before,digest(p))
        with self.assertRaisesRegex(ValueError,'audited reference'):
            verify_ticket(k,dict(r,reference=digest(p['reference'])),t)
        with TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'score authorization'):
                s.authorization(None)
            self.assertFalse(list(Path(d).iterdir()))

    def test_order(self):
        ids = ['z','a','b']
        metric = {k:1. for k in e.METRICS}
        cv = dict(ids=ids,values=[.5,1.5,1.])
        sp = dict(input=sorted(ids),output=sorted(ids),java=['b','z','a'],values=[0.,1.,2.],mapped=[2.,0.,1.])
        self.assertEqual(s.vectors(ids,metric,cv,sp),[1.,2.,0.])
        with self.assertRaises(ValueError):
            s.vectors(ids,metric,dict(cv,ids=sorted(ids)),sp)
        with self.assertRaises(ValueError):
            s.vectors(ids,metric,cv,dict(sp,java=ids))

    def test_compatibility(self):
        from .test_scoring import anchor_fixture
        history,results,_ = anchor_fixture()
        self.assertTrue(s.compatibility(history,*results))
        results[-1]['cider']['values'] = [1.,1.]
        with self.assertRaises(ValueError):
            s.compatibility(history,*results)

    def test_normalization(self):
        key = 'tokenizer/tmp9llbj3qv'
        item = dict(packages={'a/pycocoevalcap':{key:s.EXCEPTION},'b/pycocotools':{}})
        self.assertEqual(s.normalize(item)['packages']['pycocoevalcap'],{})
        item['packages']['a/pycocoevalcap'][key]='other'
        self.assertIn(key,s.normalize(item)['packages']['pycocoevalcap'])
        compile(inspect.getsource(s._receiver),'receiver','exec')


class AnalysisTests(unittest.TestCase):
    def test_differences(self):
        rows = {arm:{str(seed):{k:float(i) for k in e.METRICS} for seed in SEEDS}
                for i,arm in enumerate(('Full','P','Pool','H','G','NN'))}
        result = a.comparisons('S',rows)
        self.assertEqual(result['Full-Pool']['CIDEr']['negative'],3)
        self.assertEqual(result['interaction']['CIDEr']['zero'],3)
        del rows['P']['1111']
        self.assertIsNone(a.comparisons('M',rows)['Full-P'])
        with self.assertRaises(ValueError):
            a.comparisons('C',rows)

    def test_binary64(self):
        # 1 and 1+2^-52 straddle an exactly rounded median of 1.
        nonempty = {'y':True,'a':True,'x':False}
        out = a.choose({'y':1.,'a':1.+2**-52,'x':0.},nonempty)
        self.assertEqual(out['positive']['selected'],'y')
        self.assertEqual(out['empty']['selected'],'x')
        self.assertIsNone(out['negative'])
        tie = a.choose({'y':1.,'a':3.,'x':0.},nonempty)
        self.assertEqual(tie['positive']['selected'],'a')

    def test_case_identity(self):
        def local(ds,old,current,vectors,grouping):
            try:
                basis = a.basis(ds,old,current)
            except (ValueError,TypeError,KeyError):
                basis = None
            return a.cases(ds,old,current,vectors,grouping,authority=basis)
        ids = list(map(str,range(1333)))
        grouping = {x:True for x in ids}
        current = dict(grouping=digest(grouping),ids=digest(ids),seed=1111,split='val')
        vectors = dict(ids=ids,Full=dict.fromkeys(reversed(ids),1.),Pool=dict.fromkeys(ids,2.))
        for arm in ('Full','Pool'):
            signed = dict(ids=ids,values=[vectors[arm][i] for i in ids])
            current[arm] = dict(uid='U1-M-'+arm+'-1111',step=8000,weight=digest(arm),
                                prediction=digest([arm,'prediction']),vector=digest(signed))
        self.assertEqual(local('M',dict(current,P='new'),current,vectors,grouping)['action'],'retain')
        changed = dict(current,Full=dict(current['Full'],weight=digest('old')))
        self.assertEqual(local('M',changed,current,vectors,grouping)['action'],'select')
        self.assertIsNone(local('M',current,current,{},grouping))
        self.assertIsNone(local('M',current,current,dict(vectors,ids=ids[::-1]),grouping))
        self.assertIsNone(local('M',current,dict(current,Full='stale'),vectors,grouping))
        vectors['Pool']['2'] = 3.
        self.assertIsNone(local('M',current,current,vectors,grouping))
        updated = dict(current,Pool=dict(current['Pool'],vector=digest(dict(
            ids=ids,values=[vectors['Pool'][i] for i in ids]))))
        self.assertEqual(local('M',current,updated,vectors,grouping)['action'],'select')

    def test_sensitivity(self):
        ids = list(range(1227))
        r = a.sensitivity('S',ids,dict.fromkeys(ids,1.),1.,
                          dict(ds='S',reverse_train=ids[:246],reverse_val=ids[-31:]))
        self.assertEqual(r['primary']['kept']['count'],950)
        self.assertEqual(a.diagnose('C',{1},set(),.001),('miss',True))
        with self.assertRaises(ValueError):
            a.partition(ids,dict.fromkeys(ids,1.),ids[:5],2.)
