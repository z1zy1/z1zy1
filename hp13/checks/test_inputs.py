"""Small in-memory projections, no historical manifests or real captions."""
import io
import json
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
        row = dict(id='x',assets={name:dict(sha256=digest(name)) for name in ('A','B','diff')})
        original = i.phase_digest([row])
        assets = row['assets']
        assets['A'],assets['B'] = assets['B'],assets['A']
        self.assertNotEqual(original,i.phase_digest([row]))
