import os, unittest,tempfile,copy,subprocess,sys
from pathlib import Path
import torch,numpy as np
from utils.p0_ledger import *
from utils.p0_data import collate,unpack,FIELDS,transform
from utils.p0_engine import build,train_step,evaluate,checkpoint,reload_model,restored_probe

def row(ds,cnn,n):
    second=ds=='second_cc'
    name=str(n)+'.png'
    x=torch.zeros(256,256,dtype=torch.long)
    y=x.clone();y[1:100,1:100]=1
    a,b,d,count,pix=transform(ds,[np.zeros((256,256,3),np.uint8)]*(2 if second else 1),[x,y] if second else [y],cnn)
    labels=np.zeros((1,23 if second else 41),np.int64)
    labels[0,:4]=[2,8,7,3]
    return (torch.randn(1024,14,14),torch.randn(1024,14,14),labels,labels.copy(),(labels!=0).astype(np.int64),
            '/train/A/'+name,'/train/B/'+name,None,None,None,None,a,b,d,1,name,None,count,pix)

class Flow(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
        (self.root/'fixture-only').touch()
        self.r=matrix('formal',dataset='second_cc',arm='grid',seed=1111)[0]
    def test_batch(self):
        for ds in DATA:
            for cnn in (True,False):
                x,y=row(ds,cnn,1),row(ds,cnn,2)
                def form(rows):return collate(rows,ds,cnn,'train')
                def obj(x):return dict(zip(FIELDS,x),mask_class=None,has_mask=False,has_semantic=True,split='train')
                form([x,y]);form([obj(x),obj(y)])
                for i,v in [(11,None if ds=='second_cc' else x[13]),(12,None if ds=='second_cc' else x[13]),
                            (5,x[6]),(15,'other.png'),(17,None),(17,x[17][:,:2]),
                            (18,None if cnn else x[13]),(13,x[13].float()),(13,None)]:
                    z=x[:i]+(v,)+x[i+1:]
                    for group in ([z,y],[obj(z),obj(y)]):
                        with self.assertRaises(ValueError):form(group)
                bad=obj(x);bad.pop('semantic_pixels')
                for group in ([bad,obj(y)],[x[:-1],y],[obj(x),y],[x,x],[dict(obj(x),foo=1),obj(y)]):
                    with self.assertRaises(ValueError):form(group)
    def test_models(self):
        self.assertFalse(torch.cuda.is_available())
        cfg=config(self.r,self.root/'fake','train')
        models=build(cfg,'cpu')
        batch=collate([row('second_cc',False,i) for i in range(2)],'second_cc',False,'train')
        x=unpack(batch,'second_cc',False,'cpu')
        draws=[(0,1,2),(1,1,3)]
        train_step(models,x,draws,1,probe=True)
        info=checkpoint(models,cfg,1,self.root/'snap.pt','binding')
        for bad in [dict(info,step=2),dict(info,sha256='wrong')]:
            with self.assertRaises(ValueError):reload_model(models,bad,cfg,'binding')
        with self.assertRaises(ValueError):reload_model(models,info,cfg,'other')
        words={i:str(i) for i in range(956)}
        def val():
            det,sp=models[:2]
            out,diag,rec=evaluate(models,[(batch,draws)],words,1,'cpu',diagnostics=True)
            self.assertEqual(len(diag),2)
            reload_model(models,info,cfg,'binding')
            det.train();sp.train()
        restored_probe(models,x,draws,1,val,self.root)
    def test_matrix(self):
        for s in CSV:
            for r in matrix(s):
                ident=resolve(self.root,r,'preflight','abc',fixture=True)
                self.assertEqual(ident['schedule_total_updates'],10000)
                with self.assertRaises(ValueError):resolve(self.root,dict(r,protocol_id='x'),'preflight','abc',fixture=True)
        for a,b,n in [(True,True,18),(True,False,21),(False,True,21),(False,False,24)]:
            self.assertEqual(len(schedule(dict(zip(DATA,[a,b])))),n)
        with self.assertRaises(ValueError):resolve(self.root,self.r,'trial','abc',fixture=True)
        with self.assertRaises(ValueError):resolve(self.root,self.r,'train','../abc',fixture=True)
        with self.assertRaises(ValueError):resolve(self.root,self.r,'train','abc')
        if os.name=='posix':
            (self.root/'formal').symlink_to(self.root)
            with self.assertRaises(ValueError):resolve(self.root,self.r,'train','abc',fixture=True)
    def test_ledger(self):
        ref=self.root/'ref.json';commit(ref,['x','y'])
        ids=['a','b'];metric=dict(REFERENCE)
        def generate():return [dict(image_id=k,caption=k) for k in ids]
        def fail(*a):raise ValueError('score fail')
        def grade(r,p,i,s):return dict(metrics=metric,prediction_sha256=sha(p),reference_sha256=sha(r),scorer=s)
        out=self.root/'val'
        args=(out,'key',ids,ref,sha(ref),'scorer')
        with self.assertRaises(ValueError):bundle(*args,generate,fail)
        v=bundle(*args,fail,grade)
        self.assertEqual(v,bundle(*args,fail,fail))
        verify_bundle(v,*args)
        for bad in [dict(v,metrics={}),dict(v,score_sha256='bad')]:
            with self.assertRaises(ValueError):verify_bundle(bad,*args)
        with self.assertRaises(ValueError):bundle(out,'wrong',*args[2:],fail,fail)
        with self.assertRaises(ValueError):valid_prediction(v['prediction'],['a','a'])
        points=[dict(iter=u,metrics=metric) for u in range(1000,10001,1000)]
        self.assertEqual(select(points)['iter'],1000)
        for invalid in [points[:-1],points+[points[0]],points[:-1]+[points[0]]]:
            with self.assertRaises(ValueError):select(invalid)
        for bad in [-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):select([dict(points[0],metrics=dict(metric,CIDEr=bad))]+points[1:])
        root=self.root
        allrows=matrix('formal')
        for i,(a,b) in enumerate([(True,True),(True,False),(False,True),(False,False)]):
            reuse=dict(zip(DATA,[a,b]));attempt='abc'+str(i)
            base=root/'formal'/attempt
            entries={}
            for r in allrows:
                ident=resolve(root,r,'train',attempt,fixture=True)
                entries[r['logical_key']]=dict(ident,strict_load=True,accepted_attempt=attempt,
                    reuse=r['arm']=='grid' and reuse[r['dataset']],evidence_sha256=digest(v),points=points,best=select(points))
            with self.assertRaises(FileNotFoundError):admit_test({'freeze':''},root,self.r,attempt,True)
            data=freeze_rows(entries,reuse)
            lock=dict(freeze=commit(base/'frozen.json',data),fixture=True)
            commit(base/'test.lock.json',lock)
            with self.assertRaises(FileExistsError):commit(base/'frozen.json',data)
            for r in allrows:
                if entries[r['logical_key']]['reuse']:
                    with self.assertRaises(ValueError):admit_test(lock,root,r,attempt,True)
                else:admit_test(lock,root,r,attempt,True)
            entries.pop(self.r['logical_key'])
            with self.assertRaises(ValueError):freeze_rows(entries,reuse)
    def test_direct(self):
        run=self.root/'p0_fake'
        cfg=config(self.r,run,'train')
        file=self.root/'cfg.json';commit(file,cfg)
        for script,args in [('scripts/select_best_snapshot_p1.py',['--exp-dir',str(run)]),
                            ('train_card_spot.py',['--cfg',str(file),'--model','sgc_card','--output_dir',str(run)]),
                            ('test_card_spot.py',['--cfg',str(file),'--model','sgc_card','--result_json',str(run/'pred.json')])]:
            done=subprocess.run([sys.executable,'-B',script,*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            self.assertTrue(done.returncode and ('reserved P0 path' in done.stdout or 'P0 controller required' in done.stdout),done.stdout[-1000:])
            self.assertFalse(run.exists())

