"""CPU-only independent B1 and cache geometry counterexamples."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scripts.p0_inputs import (M,S,PALETTE,axes,compare,independent_counts,record,
                               paths_for,reference_image,verify_files)
from utils.a0_grid_counts import pair_counts
from utils.p0_data import decode, transform


class InputAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name)/phase/'id.png' for phase in ('A','B','label')]
        for path in self.paths:
            path.parent.mkdir()

    def test_second(self):
        a = np.zeros((256,256,3),np.uint8)
        b = a.copy()
        a[0,0] = 255
        a[0,1], b[0,1] = 208,128
        extra = [[255,80,80,2],[0,64,0,1]] # tied with black, green first
        for i,entry in enumerate(PALETTE+extra):
            a[1,i] = entry[:3]
        for path,img in zip(self.paths,[a,b]):
            Image.fromarray(img).save(path)
        paths = self.paths[:2]
        compare(S,paths,decode)
        before,after,_,_,pixels = decode(S,paths)
        self.assertEqual(before[1,:15].tolist(),[x[3] for x in PALETTE+extra])
        self.assertEqual(pixels[:,0,0,:2].tolist(),[[0,208],[0,128]])
        before[1:] = -1
        after[0,2:] = -1
        _,_,diff,counts,pixels = transform(S,[a,b],[before,after])
        self.assertEqual([counts.sum().item(),counts[0,29].item(),counts[0,21].item()],[2,1,1])
        self.assertEqual((diff>0).sum().item(),1)
        self.assertFalse(pixels[:,:,1:].any().item())
        self.assertEqual(a[0,0,0],255)
        with self.assertRaises(ValueError):
            decode(S,paths[::-1])
        with self.assertRaises(ValueError):
            decode(S,[paths[0],paths[0]])
        with self.assertRaises(ValueError):
            decode(S,paths[:1])
        def corrupt(ds,paths):
            out = decode(ds,paths)
            out[3][:,[21,28]] = out[3][:,[28,21]]
            return out
        with self.assertRaisesRegex(ValueError,'tensor mismatch'):
            compare(S,paths,corrupt)

    def test_mci(self):
        a = np.zeros((256,256),np.uint8)
        a[1,1] = 128
        paths = self.paths[2:]
        Image.fromarray(a).save(paths[0])
        sample = compare(M,paths,decode)
        self.assertEqual((sample['rho'],sample['stratum'],sample['gate_weights']),
                         (1/65536,'all_missed',[0.,1.,0.]))
        self.assertEqual(decode(M,paths)[3][0].tolist(),[323,1,0])
        a[7,1] = 255
        Image.fromarray(a).save(paths[0])
        self.assertEqual(decode(M,paths)[4][0,:,7,1].tolist(),[255]*3)
        for shape in ((255,256),(256,256,4),(256,256)):
            Image.fromarray(np.full(shape,17,np.uint8)).save(paths[0])
            for fn in (lambda:decode(M,paths),lambda:reference_image(M,paths[0])):
                with self.assertRaises(ValueError):
                    fn()

    def test_non_square(self):
        a = np.arange(13*27,dtype=np.int64).reshape(13,27)%3
        a[1,1] = -1
        expected = independent_counts(a,3,(3,5))
        actual = pair_counts(M,None,torch.from_numpy(a),grid=(3,5))
        np.testing.assert_array_equal(actual.numpy(),expected)
        self.assertEqual(expected[0].sum(),19)
        self.assertEqual(axes()['cnn_pool_half_open'][6:8],[[6,8],[8,10]])

    def test_alias_and_path(self):
        with self.assertRaises(ValueError):
            paths_for(M,'val','../id.png')
        row = dict(sample_id='id.png',index='1',split='train',semantic=[],visual=[])
        with self.assertRaises(ValueError):
            verify_files(S,row,['00']*3)
        path = self.paths[0]
        path.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            record(path,'0'*64)

