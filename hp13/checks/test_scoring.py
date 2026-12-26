"""R17. Pure fictional observations. No subprocess, evaluator or runtime discovery."""
import copy
import unittest

from hp13.design import digest
from hp13 import scoring as s


def anchor_fixture():
    packages = {'a/pycocoevalcap':{'eval.py':digest('eval')},'b/pycocotools':{'coco.py':digest('tool')}}
    package = dict(packages=packages)
    deps = dict(package=package,normalized=digest(s.normalize(package)))
    runtime = dict(modules={'@static/m.py':digest('module')},libraries={'/fake.so':digest('lib')},
                   python='isolated',version='v',encoding='utf-8',java='fake-1')
    metrics = {k:1. for k in s.METRICS}
    old = dict(ds='C',split='val',source=digest('old-score'),inputs=digest('old-val'),metrics=metrics,
               environment=dict(modules={'@old/m.py':digest('module')}))
    results = []
    binaries = {'/java.so':digest('jdk')}
    for layout in ('original','cold','warm'):
        results.append(dict(old,request='anchor',attempt=1,attempt_dir=layout,layout=layout,
                            normalized=deps['normalized'],tokens=digest('slots'),raw=digest(package),
                            dependencies=digest(deps),runtime=copy.deepcopy(runtime),
                            opened_binaries=dict(binaries),opened=digest(binaries),
                            environment=dict(cwd=layout),cache_output=digest(layout),
                            cache_input=digest('cold') if layout=='warm' else digest({}),
                            cider=dict(ids=['b','a'],values=[0.,2.]),
                            spice=dict(input=['a','b'],output=['a','b'],java=['b','a'],
                                       values=[0.,2.],mapped=[2.,0.],original_order=[0.,2.])))
    return old,results,deps


class E02Tests(unittest.TestCase):
    def test_approved_and_library_change(self):
        old,results,deps = anchor_fixture()
        proof = s.compatibility(old,*results)
        self.assertEqual(s.approved('C',deps,proof,digest(proof)),results[0]['runtime'])
        with self.assertRaisesRegex(ValueError,'dependency substitution'):
            s.approved('C',dict(deps,guard_sha256=digest('new')),proof,digest(proof))
        results[0]['runtime']['libraries']['/fake.so'] = digest('other')
        with self.assertRaisesRegex(ValueError,'libraries drift'):
            s.compatibility(old,*results)
        for r in results:
            r['runtime']['libraries']['/fake.so'] = digest('other')
        changed = s.compatibility(old,*results)
        with self.assertRaisesRegex(ValueError,'E02 authorization'):
            s.approved('C',deps,changed,digest(proof))

    def test_opened_binary_replacement(self):
        old,r,_ = anchor_fixture()
        r[1]['opened_binaries']['/java.so'] = digest('swapped')
        with self.assertRaisesRegex(ValueError,'binary inventory'):
            s.compatibility(old,*r)
        r[1]['opened'] = digest(r[1]['opened_binaries'])
        with self.assertRaisesRegex(ValueError,'isolation'):
            s.compatibility(old,*r)

    def test_spice_per_image(self):
        old,results,_ = anchor_fixture()
        sp = results[2]['spice']
        sp.update(java=['a','b'],values=[2.,0.])
        self.assertTrue(s.compatibility(old,*results))
        sp.update(values=[0.,2.],mapped=[0.,2.],original_order=[2.,0.])
        with self.assertRaisesRegex(ValueError,'SPICE vector drift'):
            s.compatibility(old,*results)

    def test_anchor_cold_and_old_identity(self):
        old,r,_ = anchor_fixture()
        r[2]['attempt'] = 2
        self.assertTrue(s.compatibility(old,*r))
        with self.assertRaisesRegex(ValueError,'historical environment'):
            s.compatibility(dict(old,environment={}),*r)
        r[2]['cache_input'] = digest('foreign')
        with self.assertRaisesRegex(ValueError,'warm provenance'):
            s.compatibility(old,*r)
