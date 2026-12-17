"""LSCE CPU acceptance C01, C02, C09 and archive portion of C10. Synthetic files only."""
import copy, json, os, random, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
from PIL import Image
import torch
from utils.lsce_protocol import matrix,config
from utils import lsce_data as data
from utils.lsce_data import S,M,K,FIELDS,decode,BoundDataset,unpack,probe_singleton,sha
from scripts.lsce_inputs import (compare,archive,arrays,reference,feature_records,record)
from utils.a0_grid_counts import pair_counts

def fixture(tmp_path,ds,split):
    root=Path(tmp_path).resolve()/ds/split
    root.mkdir(parents=True,exist_ok=True)
    cfg=config(matrix('trial',dataset=ds,arm='l3')[0],root/'trial')
    d=cfg.data
    for k,v in list(d.items()):
        if isinstance(v,str) and v.startswith('/root/'):
            d[k]=str(root/Path(v).relative_to(cfg.data.data_root)) if k!='data_root' else v
    d.data_root=str(root)
    d.num_workers=0
    rng=np.random.RandomState(7)
    names=['case%d.png'%i for i in range(3)]
    splits={split:list(range(3)),'idx_to_filename':dict(enumerate(names)),'idx_to_split':dict.fromkeys(range(3),split)}
    Path(d.splits_json).write_text(json.dumps(splits))
    vocab={'t%d'%i:i for i in range(cfg.model.transformer_decoder.vocab_size)}
    Path(d.vocab_json).write_text(json.dumps(vocab))
    labels=np.zeros((14,23 if ds==S else 41),np.int64)
    labels[:,0]=2;labels[:,1]=np.arange(5,19);labels[:,2]=3
    with h5py.File(d.h5_label_file,'w') as h:
        h['label_start_idx']=[0,2,7];h['label_end_idx']=[1,6,13];h['labels']=labels
    def metadata(f):return record(f,sha(f.read_bytes()))
    records=[]
    for j,name in enumerate(names):
        rgb=[];vis=[];sem=[]
        for phase in (d.default_phase,d.semantic_phase):
            img=Path(d.default_img_dir)/split/phase/name
            img.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rng.randint(0,256,(256,256,3),dtype=np.uint8)).save(img)
            rgb.append(metadata(img))
            cache=Path(d.default_feature_dir)/split/phase/(name+'.npy')
            cache.parent.mkdir(parents=True,exist_ok=True)
            np.save(cache,rng.randn(1024,14,14).astype(np.float32))
            vis.append(metadata(cache))
        for q,phase in enumerate(('sem/A','sem/B') if ds==S else ('label',)):
            img=Path(d.semantic_map_root if ds==S else d.semantic_diff_root)/split/phase/name
            img.parent.mkdir(parents=True,exist_ok=True)
            a=rng.randint(0,3,(256,256))
            if ds==S:
                x=np.array([[208]*3,[255]*3,[0]*3,[255,80,80]],np.uint8)[(a+q)%4]
            else:x=np.array([0,128,255],np.uint8)[a]
            Image.fromarray(x).save(img)
            sem.append(metadata(img))
        paths=[r['path'] for r in sem]
        vals=decode(ds,paths,sem)
        rec=dict(dataset=ds,split=split,version=data.VERSION,sample_id=name,index=str(j),
                 h5=sha(Path(d.h5_label_file).read_bytes()),span=[[0,1],[2,6],[7,13]][j],
                 rgb=rgb,visual=vis,semantic=sem,**compare(ds,paths,vals))
        rec['features']=feature_records(rec)
        rec['archive']=archive(root/'archive',rec,arrays(vals))
        records.append(rec)
    return cfg,BoundDataset(cfg,split,records,[split])

class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('-1','') and not torch.cuda.is_available()
        torch.set_num_threads(1)
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
    def test_C01(self):
        paths=[self.root/phase/'id.png' for phase in 'AB']
        colors=np.array([[208]*3,[255]*3,[0]*3,[255,80,80],[64,64,64]],np.uint8)
        for j,p in enumerate(paths):
            p.parent.mkdir()
            x=np.zeros((256,256,3),np.uint8)
            x[0,:5]=colors if not j else colors[[0,2,1,3,4]]
            Image.fromarray(x).save(p)
        vals=decode(S,paths)
        compare(S,paths,vals)
        self.assertEqual((6*vals[0]+vals[1])[0,:5].tolist(),[21,29,34,14,7])
        for bad in (paths[::-1],paths[:1],[paths[0],paths[0]]):
            with self.assertRaises(ValueError):decode(S,bad)
        p=self.root/'label'/'id.png';p.parent.mkdir()
        for value in ((1,1,1),(0,128,0)):
            Image.new('RGB',(256,256),value).save(p)
            with self.assertRaises(ValueError):decode(M,[p])
        with self.assertRaises(ValueError):decode(M,[p,p])
        a=np.resize(np.arange(36)//6,(256,256));b=np.resize(np.arange(36)%6,(256,256))
        a[0,:3]=[1,-1,-1];b[0,:3]=[-1,1,-1]
        pair,d,g,f=reference(S,a,b)
        self.assertTrue((pair[0,:3]==-1).all() and (g.sum(0)>0).all())
        for m,expected in ((14,g),(28,f)):
            out=pair_counts(S,torch.tensor(a),torch.tensor(b),grid=(m,m))
            self.assertTrue(np.array_equal(out.numpy(),expected))
        with self.assertRaises(ValueError):pair_counts(M,torch.tensor(a),torch.tensor(b))
    def test_C02(self):
        edges=set([0,255])
        for m in (14,28):
            for i in range(1,m):edges.update((256*i//m-1,256*i//m))
        b=np.zeros((256,256),np.int64)
        for i in edges:
            b[i,sorted(edges)]=1+i%2
            b[i,3]=2;b[4,i]=1
        _,_,g,f=reference(M,None,b)
        for m,expected in ((14,g),(28,f)):
            self.assertTrue(np.array_equal(pair_counts(M,None,torch.tensor(b),grid=(m,m)).numpy(),expected))
        c=data.nested(g,f)
        self.assertFalse(np.array_equal(c,f.reshape(c.shape)))
        self.assertFalse(np.array_equal(c,c[:,[1,0,2,3]]))
        sizes=c.sum(2)
        self.assertEqual(np.unique(sizes.sum(1),return_counts=True)[1].tolist(),[100,80,16])
        self.assertEqual(sizes[3].tolist(),[90,81,90,81])
        self.assertEqual(sizes[6].tolist(),[81,90,81,90])
        bad=f[::-1].copy();bad[0,0]=-1
        with self.assertRaises(ValueError):data.nested(g,bad)
    def test_C09_draws(self):
        for ds in (S,M):
            for split in ('train','val'):
                cfg,db=fixture(self.root,ds,split)
                for j in range(3):
                    random.seed(2222)
                    reference_rng=random.Random(2222)
                    a,b=db.records[str(j)]['span']
                    s=db.seq_per_img
                    if b-a+1<s:expected=[reference_rng.randint(a,b) for _ in range(s)]
                    else:
                        start=reference_rng.randint(a,b-s+1)
                        expected=list(range(start,start+s))
                    values=[]
                    for is_dict in (False,True):
                        random.seed(2222);db.return_dict=is_dict
                        sample=db[j]
                        self.assertEqual(random.getstate(),reference_rng.getstate())
                        self.assertEqual(sample[1][0]['slots'],expected)
                        batch,draws=db.combine([sample])
                        x=unpack(batch,ds,draws,'cpu')
                        self.assertEqual(len(x),20)
                        values.append(data.common_draws(draws))
                    self.assertEqual(*values)
                db.label_end_idx[0]=-1
                with self.assertRaises(ValueError):db[0]
                self.assertEqual(cfg.model.num_semantic_classes,8)
    def test_C09_rejections(self):
        cfg,db=fixture(self.root,S,'val')
        x,y=db[0],db[1]
        for i,v in [(11,None),(12,None),(17,x[0][17][:,:3]),(19,x[0][19].float()),
                    (19,-x[0][19]),(19,x[0][19]+100),(19,y[0][19]),
                    (0,y[0][0]),(0,None),(13,y[0][13]),(5,x[0][6]),(18,x[0][19])]:
            row=list(x[0]);row[i]=v
            with self.assertRaises(ValueError):db.combine([(tuple(row),x[1]),y])
        with self.assertRaises(ValueError):db.combine([(x[0][:-1],x[1]),y])
        with self.assertRaises(ValueError):db.combine([x,x])
        with self.assertRaises(ValueError):db.combine([(x[0],y[1]),y])
        batch,draws=db.combine([x,y])
        bad=copy.deepcopy(draws);bad[0][0]['slots'][0]+=1
        with self.assertRaises(ValueError):unpack(batch,S,bad,'cpu')
        with self.assertRaises(ValueError):unpack(batch,S,list(reversed(draws)),'cpu')
        batch[19][0]=batch[19][1]
        with self.assertRaises(ValueError):unpack(batch,S,draws,'cpu')
        with patch.object(data.torch.Tensor,'device',new=torch.device('cuda')):
            with self.assertRaises(ValueError):unpack(batch,S,draws,'cpu')
        r=db.records['0']
        r['transformed'][5]['sha256']='0'*64
        with self.assertRaises(ValueError):db[0]
    def test_C10_archive(self):
        cfg,db=fixture(self.root,M,'val')
        r=db.records['0']
        p=Path(r['archive']['path'])
        n=len(list(p.parent.iterdir()))
        blob=p.read_bytes()
        db.combine([db[0],db[1]])
        self.assertEqual(r['archive'],archive(p.parent,r,blob))
        self.assertEqual(n,len(list(p.parent.iterdir())))
        with self.assertRaises(ValueError):archive(p.parent,dict(r,sample_id='x.png'),blob)
        with self.assertRaises(ValueError):archive(p.parent,dict(r,version='v2'),blob)
        with self.assertRaises(ValueError):archive(p.parent,r,blob[::-1])
    def test_C09_model(self):
        from utils.lsce_engine import build,forward
        for ds in (S,M):
            cfg,db=fixture(self.root,ds,'val')
            models=build(cfg,'cpu')
            det,sp=models[:2]
            reports=[]
            for mode in (False,True):
                db.return_dict=mode
                random.seed(1 if mode else 7)
                report=probe_singleton(models,db,650,'cpu')
                print('C09',ds,mode,json.dumps(report))
                reports.append(report)
            self.assertEqual(*reports)
            _,db=fixture(self.root,ds,'train')
            det.train();sp.train()
            batch,draws=db.combine([db[0]])
            with self.assertRaises(ValueError):forward(det,unpack(batch,ds,draws,'cpu'),0)
            batch,draws=db.combine([db[0],db[1]])
            x=unpack(batch,ds,draws,'cpu')
            z,con,ind=forward(det,x,0)
            loss=sp._forward(z,x['caption_tokens'].squeeze(1),x['caption_mask'].squeeze(1).float(),
                             labels_with_ignore=x['labels_with_ignore'].squeeze(1))[0]
            self.assertTrue(torch.isfinite(loss+.001*con+.001*ind))

if __name__=='__main__':unittest.main()


