"""Small in-memory projections, no historical manifests or real captions."""
import io
import json
import os

import numpy as np
from PIL import Image
from hp13 import pixels
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py

from hp13 import inputs as i
from hp13.design import FORMAL, digest


def sample(slot=11,token=5,length=3):
    buf = io.BytesIO()
    with h5py.File(buf,'w') as f:
        f['labels'] = [[2,5,3]+[0]*38,[2,token,3]+[0]*38]
        f['label_length'] = [3,length]
        f['label_start_idx'] = [10]
        f['label_end_idx'] = [11]
        f['absolute_slot'] = [10,slot]
    return buf.getvalue()


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.vocab = {k:v for v,k in enumerate(i.SPECIAL)}
        self.vocab['artificial'] = 5
        self.bounds = [dict(id='x',global_index=77,start=10,end=11)]
        self.captions = {'x':['artificial','artificial']}
        self.refs = dict(images=[dict(id='x')],annotations=[
            dict(image_id='x',id=j,caption='artificial') for j in (1,2)])

    def test_duplicates_and_slot_identity(self):
        slots = i._sentences(self.bounds,self.captions,self.refs)
        self.assertEqual(slots,[10,11])
        self.assertEqual(i._labels('C',sample(),self.vocab,self.bounds,self.captions,slots),0)
        for raw in (sample(slot=10),sample(token=1),sample(length=4)):
            with self.assertRaises(ValueError):
                i._labels('C',raw,self.vocab,self.bounds,self.captions,slots)

    def test_reference_and_collision(self):
        self.captions['x'][1] = 'second'
        self.refs['annotations'][1]['caption'] = 'second'
        self.refs['annotations'].reverse()
        with self.assertRaises(ValueError):
            i._sentences(self.bounds,self.captions,self.refs)
        self.refs['annotations'].reverse()
        self.bounds.append(dict(self.bounds[0],id='y'))
        self.captions['y'] = ['one','two']
        self.refs['images'].append(dict(id='y'))
        self.refs['annotations'].extend([dict(image_id='y',id=j,caption=t)
                                         for j,t in enumerate(self.captions['y'],3)])
        with self.assertRaises(ValueError):
            i._sentences(self.bounds,self.captions,self.refs)

    def test_split_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                i.audit_files(FORMAL[0],'train',root,{},['x'])
            self.assertFalse(list(root.iterdir()))
            with self.assertRaises(ValueError):
                i._read(root,str(root.parent))
        with self.assertRaises(ValueError):
            json.loads('{"a":0,"a":1}',object_pairs_hook=i._unique)

    def test_vocab(self):
        vocab = dict(self.vocab,**{'tok%d'%k:k for k in range(6,860)})
        i._vocabulary(vocab,'M')
        with self.assertRaises(ValueError):
            i._vocabulary(vocab,'S')
        vocab['<SEP>'],vocab['<NULL>'] = 0,4
        with self.assertRaises(ValueError):
            i._vocabulary(vocab,'C')

    def test_phase_binding(self):
        row = dict(ds='M',split='val',index=0,global_index=77,id='x',assets={name:dict(sha256=digest(name)) for name in ('A','B','diff')})
        original = i.phase_digest([row])
        assets = row['assets']
        assets['A'],assets['B'] = assets['B'],assets['A']
        self.assertNotEqual(original,i.phase_digest([row]))

        assets['A'],assets['B'] = assets['B'],assets['A']
        for field,new in (('global_index',3),('index',1),('split','train'),('ds','C')):
            self.assertNotEqual(original,i.phase_digest([dict(row,**{field:new})]))
        with self.assertRaisesRegex(ValueError,'source index'):
            i.phase_digest([dict(row,index=False)])

    def test_original_index_against_reissued_rows(self):
        phases = ('A','B','diff')
        entries = [dict(path=k,sha256=digest(k)) for k in phases]
        samples,rows,bounds = [],[],[]
        for split,n in zip(i.SPLITS,i.SIZES['M']):
            for local in range(n):
                j = len(samples)
                name = str(j)
                item = dict(sample_id=name,index=j,split=split)
                if split=='val':
                    item.update(visual=entries[:2],semantic=entries[2:])
                    rows.append(dict(ds='M',split='val',id=name,index=local,global_index=j,
                                     assets=dict(zip(phases,entries))))
                    bounds.append(dict(id=name,global_index=j))
                samples.append(item)
        basic = {k:digest(k) for k in i.BASIC}
        artifacts = {name:dict(sha256=basic[k]) for k,name in i.BASIC.items()}
        raw = json.dumps(dict(samples=samples,artifacts=artifacts))
        proof = i._manifest(raw,'M','val',basic,bounds)
        self.assertEqual(proof,i.phase_digest(rows))
        rows[0]['global_index'] += 1
        self.assertNotEqual(proof,i.phase_digest(rows))
        bounds[0]['global_index'] += 1
        with self.assertRaisesRegex(ValueError,'source order'):
            i._manifest(raw,'M','val',basic,bounds)

    def test_signed_slot_conversion(self):
        def record(bounds):
            return i.origin('M','val',digest('source'),{},digest('phase'),bounds,
                            self.vocab,self.captions,self.refs,[])
        good = record(self.bounds)
        proof = digest(good)
        i.verify_origin(good,record(self.bounds),proof)
        changed = record([dict(self.bounds[0],start=11,end=12)])
        with self.assertRaisesRegex(ValueError,'conversion mismatch'):
            i.verify_origin(good,changed,proof)
        with self.assertRaisesRegex(ValueError,'unsigned original'):
            i.verify_origin(changed,changed,proof)

    def test_png_mode(self):
        def fake(mode):
            data = io.BytesIO()
            Image.new(mode,(256,256)).save(data,format='PNG')
            data.seek(0)
            return data
        for ds,mode in (('C','L'),('M','L'),('M','RGB'),('S','RGB')):
            self.assertEqual(pixels._map(ds,fake(mode)).shape[:2],(256,256))
        for ds,mode in (('C','P'),('M','P'),('C','RGB'),('S','L')):
            with self.assertRaisesRegex(ValueError,'map encoding'):
                pixels._map(ds,fake(mode))

    def test_same_inode(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/'a').write_bytes(b'a')
            (root/'b').write_bytes(b'a')
            pixels._paths(root,dict(A=dict(file='a'),B=dict(file='b')))
            os.link(root/'a',root/'c')
            for path in ('c','./a'):
                with self.assertRaisesRegex(ValueError,'aliased phases'):
                    pixels._paths(root,dict(A=dict(file='a'),B=dict(file=path)))

    def test_quadrant_support(self):
        slots = np.zeros((4,49),bool)
        for k in range(49):
            slots[:,k] = (k==0 or (k//7 and k%7 and (k//7!=k%7 or k==40)))
        pixels._support('S','train',slots,slots.tolist())
        slots[1,8],slots[1,40] = True,False
        with self.assertRaisesRegex(ValueError,'training slots'):
            pixels._support('S','train',slots,slots.tolist())
        slots[:,9:12] = False
        expected = slots.tolist()
        pixels._support('S','val',slots,expected)
        slots[2,9],slots[2,40] = True,False
        with self.assertRaisesRegex(ValueError,'quadrant slot identity'):
            pixels._support('S','val',slots,expected)
