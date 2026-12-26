"""Synthetic I01 metadata, no prediction text, real groups or metrics."""
import unittest

from hp13 import analysis as a
from hp13.design import FORMAL, HISTORY, Key, SEEDS, SIZES, digest


def case_fixture():
    ids = ['f%d'%i for i in range(SIZES['M'][1])]
    flags = {i:j!=0 for j,i in enumerate(ids)}
    vectors = dict(ids=ids,Full=dict.fromkeys(ids,1.),Pool=dict.fromkeys(ids,1.))
    vectors['Full'].update(f1=0.,f2=2.)
    case = dict(grouping=digest(flags),ids=digest(ids),seed=1111,split='val')
    for arm in ('Full','Pool'):
        k = Key('M',arm,1111)
        vector = dict(ids=ids,values=[vectors[arm][i] for i in ids])
        case[arm] = dict(uid=k.uid,step=k.old_step,weight=digest(arm),
                         prediction=digest(k.uid),vector=digest(vector))
    return case,vectors,flags


def ledger():
    frozen = dict(items={k.uid:{} for k in FORMAL},history={k.uid:digest([k.uid,'old']) for k in HISTORY})
    source = dict(ds='M',selected={},controls={},scores=dict(val={},test={}),frozen=frozen)
    p = dict(rows=dict(val={},test={}),sources=source,diagnostics=[],parents=[],cases={},sensitivity=[])
    for split,n in zip(('val','test'),SIZES['M'][1:]):
        ids = [split+str(i) for i in range(n)]
        for seed in SEEDS:
            for arm in ('Full','Pool'):
                key = Key('M',arm,seed)
                uid = key.uid
                value = (1 if arm=='Full' else 2) + seed/10000
                model = dict(uid=uid,step=key.old_step,weight=digest([uid,'weight']))
                old = dict(model,val_prediction=digest([uid,'val-file']),val_score=digest([uid,'v']),
                           prediction=digest([uid,'test-file']),score=digest([uid,'t']))
                old['decision'] = digest(old)
                frozen['history'][uid] = old['decision']
                source['selected'][uid] = old
                prefix = 'val_' if split=='val' else ''
                raw = dict(model,ds='M',split=split,ids=digest(ids),reference=digest([split,'ref']),
                           score_file=old[prefix+'score'],prediction_file=old[prefix+'prediction'],
                           prediction=digest([uid,split]),metrics=dict.fromkeys(a.METRICS,value),
                           cider=dict(ids=ids,values=[value]*n))
                source['scores'][split][uid] = a.score_source(raw)
                p['rows'][split][uid] = dict(raw,receipt=digest(raw),vector=digest(raw['cider']),
                        idf=a.corpus('M',split,digest(ids),digest([split,'ref'])))
    decisions = {k.uid:frozen['history'][k.uid] for k in HISTORY if k.ds=='M'}
    evidence = {'G02':digest(frozen),'D03':digest(decisions),'H02':digest(source['scores']['test']),
                'I01.sources':digest(source)}
    return p,evidence


class SourceTests(unittest.TestCase):
    def test_cases_only_approved_change(self):
        item,vec,flags = case_fixture()
        authority = a.basis('M',item,item)
        def compare(old,new,approved=authority):
            return a.cases('M',old,new,vec,flags,authority=approved)
        self.assertEqual(compare(dict(item,P='changed'),item)['action'],'retain')
        for name in ('Pool','Full','ids','grouping'):
            incomplete = {k:v for k,v in item.items() if k!=name}
            self.assertIsNone(compare(incomplete,item))
            self.assertIsNone(compare(item,incomplete))
        wrong = dict(item,Full=dict(item['Full'],step=1000))
        self.assertIsNone(compare(wrong,wrong,a.basis('M',wrong,wrong)))
        changed = dict(item,Pool=dict(item['Pool'],prediction=digest('changed')))
        self.assertIsNone(compare(item,changed))
        self.assertEqual(compare(item,changed,a.basis('M',item,changed))['action'],'select')

    def test_full_case_chain(self):
        p,e = ledger()
        source = p['sources']
        groups = [[[],[],0.]]*689+[[[1],[],.001]]*27+[[[1,2],[1],.5]]*12+[[[1],[1],.3]]*605
        data = {'val%d'%i:g for i,g in enumerate(groups)}
        p['diagnostics'] = data
        source['controls']['diagnostics'] = digest(data)
        current = dict(seed=1111,split='val',ids=digest(list(data)),
                       grouping=digest({k:bool(v[0]) for k,v in data.items()}))
        source['legacy'] = {}
        for arm in ('Full','Pool'):
            uid = Key('M',arm,1111).uid
            row = source['scores']['val'][uid]
            endpoint = {k:row[k] for k in ('uid','step','weight','prediction','vector')}
            current[arm] = endpoint
            source['legacy'][uid] = endpoint
        p['cases'] = dict(current=current,old=dict(current,P='changed'))
        source['cases'] = a.basis('M',current,current)
        e['I01.sources'] = digest(source)
        self.assertEqual(a.report('M',p,e)['cases']['action'],'retain')
        del p['cases']['old']['Full']
        result = a.report('M',p,e)
        self.assertIsNone(result['cases'])
        self.assertIn('cases',result['missing'])

    def test_new_selection_scoring_origin(self):
        k = Key('C','P',1111)
        selected = dict(uid=k.uid,step=2000,weight=digest(k.uid))
        frozen = dict(items={x.uid:{} for x in FORMAL},
                      history={x.uid:digest(x.uid) for x in HISTORY},scorers={'C':digest('e02')})
        val = dict(prediction=digest('p'),vector=digest('v'),receipt=digest('r'),e02=digest('e02'))
        frozen['items'][k.uid] = dict(selected,val_prediction=val['prediction'],
                val_vector=val['vector'],val_scoring=val['receipt'])
        source = dict(frozen=frozen,selected={k.uid:selected},scores=dict(val={k.uid:val},test={}))
        a._frozen('C',source,dict(G02=digest(frozen)))
        val['vector'] = digest('another')
        with self.assertRaisesRegex(ValueError,'G02 VAL receipt'):
            a._frozen('C',source,dict(G02=digest(frozen)))

    def test_missing_inventory(self):
        p,e = ledger()
        result = a.report('M',p,e)
        self.assertFalse(result['complete'])
        self.assertEqual(result['comparisons']['Full-Pool']['CIDEr']['negative'],3)
        self.assertIsNone(result['comparisons']['Full-P'])
        self.assertTrue({'sensitivity','diagnostics','cases'}<=set(result['missing']))

    def test_original_file_vs_projection(self):
        p,e = ledger()
        uid = 'U1-M-Pool-1111'
        p['sources']['scores']['val'][uid]['score_file'] = digest('wrong')
        p['rows']['val'][uid]['score_file'] = digest('wrong')
        e['I01.sources'] = digest(p['sources'])
        with self.assertRaisesRegex(ValueError,'historical receipt origin'):
            a.report('M',p,e)
        p['sources']['selected'][uid]['weight'] = digest('wrong')
        e['I01.sources'] = digest(p['sources'])
        with self.assertRaisesRegex(ValueError,'G02 historical decision'):
            a.report('M',p,e)

    def test_wrong_uid_and_relabel(self):
        p,e = ledger()
        rows = p['rows']['test']
        left,right = ('U1-M-Full-1111','U1-M-Full-2222')
        rows[left],rows[right] = rows[right],rows[left]
        with self.assertRaisesRegex(ValueError,'analysis identity'):
            a.report('M',p,e)
        rows[left],rows[right] = rows[right],rows[left]
        rows[left]['metrics'],rows[right]['metrics'] = rows[right]['metrics'],rows[left]['metrics']
        with self.assertRaisesRegex(ValueError,'independent score source'):
            a.report('M',p,e)
        rows[left]['split'] = 'val'
        with self.assertRaisesRegex(ValueError,'analysis identity'):
            a.report('M',p,e)

    def test_groups_and_idf(self):
        p,e = ledger()
        d = dict(ds='M',rgb=['test%d'%i for i in range(5)])
        tags = [[[],[],0.]]*689+[[[1],[],.001]]*27+[[[1,2],[1],.5]]*12+[[[1],[1],.3]]*605
        p['diagnostics'] = {'val%d'%i:t for i,t in enumerate(tags)}
        p['sensitivity'] = d
        p['sources']['controls'] = {k:digest(p[k]) for k in ('diagnostics','sensitivity')}
        e['I01.sources'] = digest(p['sources'])
        result = a.report('M',p,e)
        self.assertEqual(result['diagnostics']['low']['count'],27)
        self.assertEqual(result['diagnostics']['miss']['paired']['Full-Pool']['negative'],3)
        self.assertEqual(result['sensitivity']['primary_kept']['Full-Pool']['negative'],3)
        d['rgb'][0] = 'test10'
        with self.assertRaisesRegex(ValueError,'group membership'):
            a.report('M',p,e)
        d['rgb'][0] = 'test0'
        p['rows']['test']['U1-M-Pool-1111']['idf'] = digest('subset')
        with self.assertRaisesRegex(ValueError,'full IDF'):
            a.report('M',p,e)

    def test_parent_equal_and_retained(self):
        ids = [str(i) for i in range(1190)]
        parents = {v:min(i//2,594) for i,v in enumerate(ids)}
        parents['1189'] = 595
        removed = ids[:224:2]+ids[1:11:2]
        item = a.parent_analysis(ids,dict.fromkeys(ids,1.),parents,removed)
        self.assertEqual((item['n'],item['equal'],item['retained']),(966,1.,1.))
