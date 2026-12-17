"""No real predictions or test data. Check locked strata with synthetic captions."""
from pathlib import Path
import copy
import json
import tempfile
import unittest

from utils.p0_report import (ARMS,DATASETS,PROJECT,SEEDS,METRICS,bind_cider,checked_values,
                             statistics,preregister,registered,judgments,summary,validation_groups)


class Report(unittest.TestCase):
    def test_binding(self):
        b=bind_cider(['a','c','b'],[.1,.5,.3],.3,.3)
        self.assertEqual(checked_values(b,.3,['c','a','b'])['c'],.5)
        for column in ('ids','values'):
            bad=copy.deepcopy(b)
            bad[column].reverse()
            with self.assertRaises(ValueError):
                checked_values(bad,.3,['a','b','c'])
        with self.assertRaises(ValueError):
            bind_cider(['a','a'],[.1,.3],.2,.2)
        with self.assertRaises(ValueError):
            bind_cider(['a','b'],[.1,.3],.2,.2000002)
        with self.assertRaises(ValueError):
            checked_values(b,.3,['a','c','d'])

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            groups=validation_groups(PROJECT)
            refs={}
            rows=[]
            for ds,g in groups.items():
                ids=sorted(g['ids'])
                refs[ds]=d/(ds+'.json')
                refs[ds].write_text(json.dumps({'annotations':[dict(image_id=x,caption='ref')
                                                    for x in ids for _ in range(5)]}))
                for split in ('val','test'):
                    if split=='test':
                        if ds=='second_cc':
                            hit=g['overlap']['reversed_input_matches']
                            ids=sorted(set(hit['train_to_test'])|set(hit['val_to_test']))+list(map(str,range(950)))
                        else:
                            ids=list(g['overlap']['train_to_test_rgb'])+list(map(str,range(1924)))
                    (d/(ds+split)).write_text(json.dumps([dict(image_id=x,caption='pred') for x in ids]))
                for arm in ARMS:
                    for seed in SEEDS:
                        metrics={m:1+ARMS.index(arm)/10 for m in METRICS}
                        rows.append(dict(dataset=ds,seed=seed,arm=arm,metrics=metrics,val_metrics=metrics,
                                         val_prediction=d/(ds+'val'),test_prediction=d/(ds+'test')))
            a=preregister(d,refs)
            self.assertEqual(a,preregister(d,refs))
            report=summary(d,rows)
            self.assertEqual(report['manual'],'pending')
            self.assertEqual(report['validation_ranking']['combined'][0]['arm'],'rn101_pos')
            self.assertTrue(all(float(x['mean'])==0 for x in statistics(rows) if x['comparison']=='interaction'))
            with self.assertRaises(ValueError):
                statistics(rows[:-1]+[rows[0]])
            units,blind=registered(d)
            ds=DATASETS[0]
            sample=next(iter(units[ds]))
            def verdict(status):
                return dict(status=status,evidence='synthetic',reviewer='test_only')
            reference={ds:{sample:{'road':verdict('eligible')}}}
            reviews={code:{'road':verdict({'grid':'wrong_class','rn101':'correct',
                     'rn101_pos':'wrong_direction','grid_pos':'omission'}[arm])}
                     for code,(dataset,x,seed,arm) in blind.items() if dataset==ds and x==sample}
            counts=judgments(d,reference,reviews)
            self.assertEqual(sum(x['denominator'] for x in counts.values()),15)
            self.assertEqual(sum(x['corrected'] for x in counts.values()),3)
            self.assertEqual(sum(x['new_error'] for x in counts.values()),3)
            self.assertEqual(sum(x['persistent_error'] for x in counts.values()),9)

