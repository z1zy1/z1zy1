"""Synthetic state dictionaries only. Never deserialize a checkpoint."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import copy
import unittest

import torch
from torch import nn

from hp13 import checkpoints as ck
from hp13.design import Key, SWITCH
from hp13.model import Model, branch, construction_streams


class CheckpointChecks(unittest.TestCase):
    def test_formal_binding_and_registration(self):
        # The only external dependencies replaced here are the trusted hashes.
        # No historical metadata, file or model is read.
        k = Key('S','Pool',1111)
        rng = construction_streams()
        model = Model(k,SWITCH[k.arm])
        self.assertEqual(model.construction_rng,dict(before=rng,after=rng))
        common = model.common_manifest
        extra,source = ck.reference_branch(k)
        initial = dict(seed=k.seed,dataset='second_cc',arm='hp',source=source,
                       trainable_names=sorted([n for n in common if n!=ck.BUFFER]+list(extra)),
                       common=common,extra=extra)
        h = ck.historical_digest(initial)
        info = dict(version='v15',identity=['HP13','second_cc','hp',49,'C','v1.5'],
                    seed=k.seed,key='HP13_formal_hp_second_cc_1111',initial=h,
                    config='example',plan=ck.S_FORMAL_PLAN[0],environment='cpu',
                    data='fixture',protocol='synthetic')
        binding = dict(info,chain=ck.historical_digest(info))
        with patch.dict(ck.INITIAL,S=(h,)),patch.dict(ck.BINDING,S=(binding['chain'],)):
            reg = ck.check_initial(model,dict(initial=initial,binding=binding))
            self.assertEqual(reg['initial'],h)
            self.assertEqual(reg['historical_binding'],binding['chain'])
            m = reg['manifest']
            self.assertEqual(m['optimizer_order'],list(dict(model.named_parameters())))
            self.assertEqual(set(m['unused']),ck.UNUSED)
            self.assertEqual(set(m['origins']),set(m['state_order']))
            self.assertEqual((len(m['common']),len(m['branch']),len(m['buffers'])),(91,8,1))
            self.assertEqual(m['origins'][ck.BRANCH+'stem.weight'],'haar7001')
            other = copy.deepcopy(reg)
            other['construction_rng']['before']['cpu'] = 'other'
            with self.assertRaisesRegex(ValueError,'constructor streams'):
                ck.c04_digest(other)
            other['construction_rng']['after']['cpu'] = 'other'
            self.assertEqual(ck.c04_digest(other),ck.c04_digest(reg))
            other['manifest']['optimizer_order'].reverse()
            self.assertNotEqual(ck.c04_digest(other),ck.c04_digest(reg))
            for edit,cause in [({'plan':ck.S_FORMAL_PLAN[1]},'formal plan'),
                               ({'config':'other'},'formal chain')]:
                changed = dict(info,**edit)
                changed['chain'] = ck.historical_digest(changed)
                with self.assertRaisesRegex(ValueError,cause):
                    ck.check_initial(model,dict(initial=initial,binding=changed))

    def test_strict_install(self):
        with ck.isolated(31):
            m = NS(detector=nn.Linear(2,3),speaker=nn.Linear(1,1))
        det = {k:torch.zeros_like(v) for k,v in m.detector.state_dict().items()}
        sp = {k:torch.ones_like(v) for k,v in m.speaker.state_dict().items()}
        before = ck.fingerprint(m.detector.state_dict())
        for wrong in (dict(sp,extra=1),dict(sp,weight=sp['weight'].double()),
                      dict(sp,bias=torch.zeros(3)),dict(sp,weight=torch.tensor([[float('nan')]]))):
            self.assertRaises(ValueError,ck.install,m,det,wrong)
            self.assertEqual(ck.fingerprint(m.detector.state_dict()),before)
        self.assertEqual(ck.install(m,det,sp),ck.fingerprint([det,sp]))
        self.assertTrue(torch.equal(m.speaker.bias,sp['bias']))

    def test_model_only(self):
        k = Key('S','NN',1111)
        base = dict(step=1000,uid=k.uid,purpose='formal',binding={'batch':'b'})
        expected = dict(base,weight='1'*64)
        pure = dict(base,det={'a':torch.zeros(1)},sp={'b':torch.zeros(1)})
        proof = dict(sha='1'*64,step=1000,parts=ck.fingerprint(pure))
        ck.check_request(k,expected,proof,'model.pt',100)
        self.assertEqual(ck.unpack(pure,k,expected,proof),(pure['det'],pure['sp']))
        for change in ({'purpose':'trial'},{'step':2000},{'binding':{}},{'uid':'else'},{'opt':{}}):
            self.assertRaises(ValueError,ck.unpack,dict(pure,**change),k,expected,proof)
        for change in ({'weight':'a'*64},{'step':2000},{'purpose':'compatval'}):
            self.assertRaises(ValueError,ck.check_request,k,dict(expected,**change),proof,'model.pt',100)

    def test_s_format(self):
        key = Key('S','Full',2222)
        obj = dict(step=8000,binding='chain',det={'x':torch.ones(1)},sp={'y':torch.zeros(1)})
        expected = dict(step=8000,purpose='compatval',binding={'chain':'chain'})
        proof = {'parts': {k:ck.historical_digest(ck.historical_parts(v)) for k,v in obj.items()}}
        self.assertEqual(ck.unpack(obj,key,expected,proof),(obj['det'],obj['sp']))
        self.assertRaises(ValueError,ck.unpack,obj,key,expected,{'parts':{}})
        self.assertRaises(ValueError,ck.unpack,dict(obj,extra=0),key,expected,proof)

    def test_c_format(self):
        key = Key('C','NN',3333)
        expected = dict(step=3000,purpose='compatval',binding={'rows':8})
        obj = dict(change_detector_state={},speaker_state={},model_cfg={'rows':8},global_step=3000)
        self.assertEqual(ck.unpack(obj,key,expected,{}),({},{}))
        self.assertRaises(ValueError,ck.unpack,dict(obj,model_cfg={'rows':7}),key,expected,{})
        self.assertRaises(ValueError,ck.unpack,dict(obj,global_step=4000),key,expected,{})

    def test_independent_haar(self):
        for ds,width,arm in (('S',49,'Full'),('C',2,'Pool'),('M',3,'H')):
            key = Key(ds,arm,1111)
            before = torch.get_rng_state()
            expected,source = ck.reference_branch(key)
            self.assertEqual(len(expected),8)
            self.assertEqual(source['mapped'],expected[ck.BRANCH+'stem.weight']['sha256'])
            module = branch(width,SWITCH[arm][3],key.seed)
            actual = {ck.BRANCH+k:v for k,v in ck.registration(module).items()}
            ck.match_registration(expected,actual)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            self.assertRaises(ValueError,ck.match_registration,expected,dict(actual,bad={}))

    def test_c_projected_original_name(self):
        # Test only the filename/metadata relationship, independent of real locks.
        k = Key('C','NN',1111)
        original = 'dense_local_levir_cc_seed1111_checkpoint_8000.pt'
        weight = 'a'*64
        proof = dict(filename=original,step=8000,sha256=weight,
                     checksum=weight+'  '+original+'\n',size_bytes=32)
        ck.c_sidecar(k,8000,weight,proof,'model.pt',32)
        for bad in (dict(proof,filename='model.pt'),dict(proof,checksum=weight+'  model.pt'),
                    dict(proof,step=7000),dict(proof,size_bytes=31)):
            self.assertRaises(ValueError,ck.c_sidecar,k,8000,weight,bad,'model.pt',32)
