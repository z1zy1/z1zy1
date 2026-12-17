"""C10 analysis controls. Deliberately synthetic outcomes only."""
from utils.lsce_report import *
import unittest

class Report(unittest.TestCase):
    def test_quality(self):
        q=quality({i:(x,2,1) for i,x in zip(SEEDS,[1.7,1.7,2.1])})
        self.assertEqual(q['full']['state'],'pass')
        self.assertEqual(q['sensitivity'],'flip')
        self.assertTrue(q['leave_out']['3333']['flip'])
        self.assertEqual(quality({i:(1.8,2,1) for i in SEEDS})['full']['state'],'pass')
        self.assertEqual(quality({i:(1.7,2,1) for i in SEEDS})['full']['state'],'fail')
        self.assertEqual(quality({i:(1,1,1) for i in SEEDS})['full']['state'],'na')
        self.assertEqual(quality({1111:(1,1,1)})['full']['state'],'pending')
        q=quality({1111:(2,1,1),2222:(2,1,1),3333:(2,2,1)})
        self.assertEqual(q['leave_out']['3333']['state'],'na')
        self.assertEqual(q['sensitivity'],'incomplete')
        d=direction(dict(zip(SEEDS,[-1,-1,3])))
        self.assertEqual(d['3333']['state'],'flip')
        self.assertEqual(direction(dict(zip(SEEDS,[-1,1,3])))['3333']['state'],'zero_transition')
        self.assertEqual([verdict(x,'pass') for x in ['pass','fail','na']],['pass','fail','unresolved'])

    def test_limits(self):
        self.assertEqual(budget(500000,18000000,[3*2**30]*3,15,10,13,10)['state'],'pass')
        self.assertEqual(budget(500001)['state'],'fail')
        self.assertEqual(budget(peaks=[None,3*2**30+1])['state'],'fail')
        self.assertEqual(budget(500000)['state'],'pending')
        self.assertEqual(saving(3,2)['state'],'increased')
        self.assertEqual(saving(2,2)['state'],'same')
        self.assertEqual(saving(1,0)['state'],'pending')
        self.assertEqual(p95([0,10]),dec('9.5'))
        self.assertEqual(series({1111:dec('1'),2222:dec('2')})['mean'],None)
        self.assertEqual(series({1111:dec('1'),2222:dec('2'),3333:dec('3')})['sd'],'1')

    def test_blind(self):
        r=[('pending',None,None),('excluded',None,None)]
        r.extend([('eligible',x,y) for x,y in [(None,'unknown'),('wrong','pending'),('unknown','wrong'),
            ('correct','unknown'),('unknown','unknown'),('correct','wrong'),('correct','wrong'),
            ('wrong','correct'),('wrong','wrong'),('correct','correct')]])
        a=blind_counts([(i,ref,x,y) for i,(ref,x,y) in enumerate(r)])
        b=blind_counts([(i,ref,y,x) for i,(ref,x,y) in enumerate(r)])
        self.assertEqual((a['N'],a['E'],a['J']),(12,10,5))
        self.assertEqual(a['counts']['pending_pair'],2)
        self.assertEqual(a['rates']['corrected'],[2,5,.4])
        self.assertEqual(b['rates']['corrected'],[1,5,.2])
        self.assertEqual(a['coverage'],[5,12,5/12])
        self.assertEqual(a['conditional'],b['conditional'])
        self.assertEqual(a['conditional'],[5,10,.5])
        self.assertEqual(blind_counts([])['coverage'],[0,0,None])
        self.assertEqual(blind_counts([(1,'pending',None,None)])['coverage'],[0,1,0])
        self.assertEqual(blind_counts([(1,'eligible','unknown','correct')])['counts']['only_x_unknown'],1)
        self.assertEqual(blind_counts([(1,'eligible','correct','unknown')])['counts']['only_y_unknown'],1)
        self.assertEqual(blind_plan()['objects'],52983)
        self.assertEqual(blind_plan(False)['objects'],45414)
        self.assertEqual(len(blind_plan(False)['pairs']),5)
        self.assertNotIn('h',''.join(blind_plan(False)['pairs']))

    def test_identity(self):
        d={k:dec(i) for i,k in enumerate(ARMS+('G','P','R','RP'))}
        self.assertEqual(compare(d)['I_L-I_R'],0)
        del d['G']
        self.assertIn('I_L-I_R',compare(d))
        self.assertNotIn('I_L',compare(d))
        ids=['a','b']
        c=dict(ids=ids,values=[1,2],corpus=1.5,cider_id_order_sha=digest(ids),binding_sha256=digest([ids,[1,2],1.5]))
        self.assertEqual(bound_scores(c,1.5,ids),{'a':1,'b':2})
        with self.assertRaises(ValueError):bound_scores(dict(c,values=[2,1]),1.5,ids)
        for x in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):utility(dict.fromkeys(METRICS,x))

    def test_full_synthetic_summary(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            records=[]
            prior=[]
            costs=[]
            for ds,name in DATA.items():
                # Pre-registered grouping only. No real sample reads, texts or model output.
                group=read(PROJECT/'configs/a0_grid_validation_groups.json')['datasets'][name]
                val=sorted(i for keys in group['validation_strata'].values() for i in keys)
                if ds=='second_cc':
                    spec=group['overlap']['reversed_input_matches']
                    test=sorted(set(spec['train_to_test'])|set(spec['val_to_test']))
                else:
                    test=group['overlap']['train_to_test_rgb']
                test=test+['synthetic-%d'%i for i in range(950 if ds=='second_cc' else 1924)]
                for seed in SEEDS:
                    for arm in ARMS+tuple(HISTORY.values()):
                        row=dict(dataset=ds,seed=seed,arm=arm,small=val[:38 if ds=='second_cc' else 56])
                        row['paired']={s:dict(whole='yes',image='yes') for s in ('val','test')}
                        for split,ids in [('val',val),('test',test)]:
                            score=2 if arm=='RP' else 2.1 if arm=='l3' and split=='val' else 1
                            row['val_metrics' if split=='val' else 'metrics']=dict.fromkeys(METRICS,score)
                            values=[score]*len(ids)
                            row[split+'_cider']=dict(ids=ids,values=values,corpus=score,
                                cider_id_order_sha=digest(ids),binding_sha256=digest([ids,values,score]))
                        row['points']=[dict(step=i,metrics=row['val_metrics']) for i in range(1000,10001,1000)]
                        if arm=='G':
                            row['test_cider']=None
                            row['paired']['test']['image']='missing'
                        (records if arm in ARMS else prior).append(row)
                        if arm not in ('G','R'):
                            costs.append(dict(dataset=ds,arm=arm,seed=seed,elapsed=30,max_allocated=100,
                                              total=10000,added=10,latency=[dict(sample=i,model_ms=1,read_ms=2) for i in val[:64]]))
            h=publish(path/'historical.json',prior)
            a=publish(path/'analysis.lock.json',analysis())
            publish(path/'references.lock.json',dict(mode='fixture',analysis=a,historical=h))
            result=summary(path,records,path/'historical.json',costs)
            for ds in DATA:
                r=result['datasets'][ds]
                self.assertEqual(r['quality']['full']['state'],'pass')
                self.assertEqual(r['cost']['l3']['P_budget']['state'],'pending')
                self.assertTrue(r['TEST_disagreement']['CIDEr'])
            self.assertEqual(result,summary(path,records,path/'historical.json',costs))
            self.assertEqual(len(list(csv.DictReader(io.StringIO((path/'reconstruction.csv').read_text(encoding='utf-8-sig'))))),60)

if __name__=='__main__':
    unittest.main()
