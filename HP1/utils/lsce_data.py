"""Online LSCE decoding and immutable input identity. No archive reads for model inputs."""
import json, sys, time, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets.rcc_dataset_transformer_levir import RCCDataset, _collate_optional
from utils import p0_data as old
from utils.p0_data import require, sha
from utils.a0_grid_counts import pair_counts
from utils.a0_p0_protocol import digest

S,M='second_cc','levir_mci'
VERSION='a0_lsce_20261216_v2_1'
FIELDS=old.FIELDS+['subgrid_counts']
SLOTS=(11,12,13,17,18,19)
K={S:36,M:3}
CAP=np.diff(np.arange(29)*256//28)
CAP=np.outer(CAP,CAP).reshape(-1)
SIGN=np.array([[-1,1,-1,1],[-1,-1,1,1],[1,-1,-1,1]],np.int64)

def arr(v):
    if torch.is_tensor(v):
        require(v.device.type=='cpu' and not v.requires_grad,'batch','CPU required')
        return v.numpy()
    require(isinstance(v,np.ndarray),'batch','array')
    return v

def signature(v,field):
    result=dict(version=VERSION,field=field,null=v is None)
    if v is not None:
        a=np.ascontiguousarray(arr(v))
        result.update(dtype=a.dtype.str,shape=list(a.shape),order='C',byteorder=sys.byteorder,
                      nbytes=a.nbytes,sha256=sha(a))
    return result

def transformed(values):
    require(len(values)==6 and values[4] is None,'semantic','six slots')
    return [signature(v,FIELDS[i]) for v,i in zip(values,SLOTS)]

def nested(coarse,fine):
    g=arr(coarse); f=arr(fine)
    require(g.dtype==f.dtype==np.int32 and f.shape==(784,g.shape[-1]) and
            g.shape==(196,f.shape[-1]) and f.min()>=0 and g.min()>=0 and
            (f.sum(1)<=CAP).all(),'counts','capacity')
    c=f.reshape(14,2,14,2,-1).transpose(0,2,1,3,4).copy().reshape(196,4,-1)
    require(np.array_equal(c.sum(1),g),'counts','parent reconstruction')
    return c

def numerators(c):
    c=c.astype(np.int64)
    n=c.sum(2,keepdims=True)
    return SIGN @ (n.sum(1,keepdims=True)*c-n*c.sum(1,keepdims=True))

def decode(ds,paths,expected=None):
    if ds==S:
        require(len(paths)==2 and [Path(p).parent.name for p in paths]==['A','B'],paths,'phase')
    elif ds==M:
        require(len(paths)==1 and Path(paths[0]).parent.name=='label',paths,'phase')
    else: raise ValueError(ds)
    a,b,d,g,null=old.decode(ds,paths,expected,need_pixels=False)
    f=pair_counts(ds,a,b if ds==S else d,grid=(28,28))
    nested(g,f)
    return a,b,d,g,null,f

def normalize(item,ds,split):
    if isinstance(item,dict):
        require(set(item)==set(FIELDS)|old.META and item['split']==split and
                item['mask_class'] is None and item['has_mask'] is False and
                item['has_semantic'] is True,item.get('image_id'),'dict fields')
        item=tuple(item[k] for k in FIELDS)
    require(isinstance(item,tuple) and len(item)==20,'sample','lsce-20-v2')
    old.normalize(item[:19],ds,False,split)
    require(torch.is_tensor(item[19]) and item[19].shape==(784,K[ds]) and
            item[19].dtype==torch.int32,item[15],'fine')
    return item

def fingerprints(row):
    return digest([signature(row[i],FIELDS[i]) for i in (0,1,2,3,4)+SLOTS]+[row[5],row[6],row[14],row[15]])

def check_draw(row,draw,ds,split):
    rec,seed,index=draw
    name=row[15]
    require((ds,split,name,index,seed)==(rec['ds'],rec['split'],rec['id'],rec['index'],rec['seed']) and
            fingerprints(row)==rec['sample_sha'] and rec['proof']==digest(
                {k:v for k,v in rec.items() if k not in ('proof','timing')}),name,'sample/draw binding')

def common_draws(draws):
    """Worker id/seed and real indices. Static fields are recoverable from input manifest."""
    rec,seed,_=draws[0]
    require(all(r['seed']==s==seed and r['worker']==rec['worker'] and r['index']==i for r,s,i in draws),
            'worker','inconsistent batch')
    return dict(worker=rec['worker'],seed=seed,
                refs=[[i,r['slots'] if r['replace'] else r['slots'][0]] for r,_,i in draws],
                captions=digest([r['captions'] for r,_,_ in draws]),
                counts=digest([r['counts'] for r,_,_ in draws]),
                inputs=digest([r['proof'] for r,_,_ in draws]))

class BoundDataset(RCCDataset):
    def __init__(self,cfg,split,manifest,allowed,test_root=None):
        self.hp=cfg.train.lsce_arm=='hp'
        if self.hp:
            from utils.hp_protocol import data_guard
            data_guard(cfg,split,manifest,test_root)
        require(split in allowed and split in ('train','val','test') and
                cfg.train.lsce_arm in ('h','l1','l2','l3','hp') and cfg.train.lsce_stage in ('trial','formal')
                and cfg.model.num_semantic_classes==8,split,'admission')
        if split=='test' and not self.hp:
            from utils.lsce_ledger import require_test
            require_test(cfg)
            require(cfg.train.lsce_stage=='formal' and test_root is not None and Path(test_root).is_dir()
                    and Path(test_root).resolve()==Path(test_root),split,'test archive')
        self.test_root=test_root
        super().__init__(cfg,split)
        require(self.lsce and self.dataset_name in K and self.semantic_diff_only==(self.dataset_name==M)
                and self.seq_per_img==(1 if split=='train' else 5) and self.num_samples==len(self.split_idxs)
                and self.max_seq_length==(23 if self.dataset_name==S else 41),split,'schema')
        self.h5_sha=sha(Path(cfg.data.h5_label_file).read_bytes())
        entries=[r for r in manifest if r['split']==split]
        self.records={str(r['index']):r for r in entries}
        require(len(entries)==len(self.records)==self.num_samples==len({r['sample_id'] for r in entries})
                and list(self.records)==list(map(str,self.split_idxs)),split,'manifest order')
        for idx,r in self.records.items():
            require(self.idx_to_filename[idx]==r['sample_id'] and self.idx_to_split[idx]==split and
                    r['h5']==self.h5_sha and r['version']==VERSION and r['dataset']==self.dataset_name,idx,'manifest fields')

    def __getitem__(self,index):
        if self.hp:
            from utils.hp_protocol import guard
            guard(self.cfg,self.split,worker=True)
        return super().__getitem__(index)

    def check_span(self,idx,name,start,end):
        require(0<=start<=end<len(self.labels) and self.records[str(idx)]['span']==[start,end],name,'H5 span')

    def features(self,idx,split,name,paths):
        self.begin=time.monotonic()
        out=old.BoundDataset.features(self,idx,split,name,paths)
        if self.split=='test':
            require(all(v.shape==(1024,14,14) and np.isfinite(v.numpy()).all() for v in out),name,'cache')
            self.records[str(idx)]['features']=[signature(v,FIELDS[i]) for i,v in enumerate(out)]
        self.t_feat=time.monotonic()
        return out

    def semantics(self,idx,split,name):
        rec=self.records[str(idx)]
        paths=([self._resolve_semantic_diff_path(split,name)] if self.semantic_diff_only else
               [self._resolve_semantic_path(split,x,name) for x in (self.semantic_before_phase,self.semantic_after_phase)])
        require(all(Path(p).name==name for p in paths) and name==rec['sample_id'] and
                split==self.split==rec['split'],name,'semantic ID')
        values=decode(self.dataset_name,paths,rec['semantic'])
        self.t_maps=time.monotonic()
        if split=='test':
            from scripts.lsce_inputs import test_archive
            if self.hp:
                from utils.hp_audit import counts
                counts(self.cfg,self.test_root,rec,paths,values)
            else:test_archive(self.test_root,rec,paths,values)
        else:
            require(transformed(values)==rec['transformed'],name,'transform')
        return values

    def bound_item(self,item,index,idx,slots):
        ds=self.dataset_name
        row=normalize(item,ds,self.split)
        rec=self.records[str(idx)]
        name=row[15]
        for i in (0,1):
            require(str(Path(row[5+i]).resolve())==rec['rgb'][i]['path'] and
                    signature(row[i],FIELDS[i])==rec['features'][i],name,'phase / cache')
        start,end=rec['span']
        replace=end-start+1<self.seq_per_img
        require(len(slots)==self.seq_per_img and min(slots)>=start and max(slots)<=end and
                (replace or slots==list(range(slots[0],slots[0]+len(slots)))),name,'slots')
        tokens=self.labels[slots].astype(np.int64)
        mask=(np.arange(self.max_seq_length)<np.count_nonzero(tokens,axis=1)[:,None]).astype(np.int64)
        target=np.zeros_like(tokens)
        if self.split=='train':
            target[:,:-1]=np.where(mask,tokens,-1)[:,1:]
            target[:,-1]=-1
        require(all(np.array_equal(row[i],val) for i,val in enumerate((tokens,target,mask),2)),name,'caption reconstruction')
        worker=torch.utils.data.get_worker_info()
        seed=torch.initial_seed()
        draw=dict(ds=ds,id=name,split=self.split,worker=worker.id if worker else -1,seed=seed,
                  index=int(index),image_index=int(idx),h5=self.h5_sha,span=[start,end],replace=replace,
                  slots=slots,version=VERSION,captions=[sha(v) for v in (tokens,target,mask)],
                  counts=[sha(row[i].numpy()) for i in (17,19)],sample_sha=fingerprints(row))
        draw['proof']=digest(draw)
        draw['timing']=[self.t_feat-self.begin,self.t_maps-self.t_feat,time.monotonic()-self.t_maps]
        return item,(draw,seed,int(index))

    def combine(self,records):
        require(records and len({type(x[0]) for x in records})==1,'batch','mixed formats')
        rows=[]; draws=[]
        for item,draw in records:
            row=normalize(item,self.dataset_name,self.split)
            check_draw(row,draw,self.dataset_name,self.split)
            rec=self.records[str(int(self.split_idxs[draw[2]]))]
            require(rec['sample_id']==row[15],row[15],'index')
            rows.append(row); draws.append(draw)
        batch=tuple(_collate_optional([row[i] for row in rows]) for i in range(20))
        validate_batch(batch,self.dataset_name,draws,False)
        return batch,draws

def validate_batch(batch,ds,draws,rehash=True):
    require(type(batch) in (tuple,list) and len(batch)==20 and draws,'batch','lsce-20-v2')
    ids=batch[15]; n=len(draws)
    require(len(ids)==len(set(ids))==n,ids,'duplicate ID or metadata')
    old.validate_tensors(batch,ds,False,(n,),ids)
    split=draws[0][0]['split']
    require(split in ('train','val','test') and ds in K,ids,'split/dataset')
    for i in (7,8,9,10,16,18):
        require(batch[i] is None,ids,FIELDS[i])
    for i,size in [(19,(n,784,K[ds])),(14,(n,))]+[(i,(n,1 if split=='train' else 5,23 if ds==S else 41)) for i in (2,3,4)]:
        v=batch[i]
        require(torch.is_tensor(v) and tuple(v.shape)==size and
                v.dtype==(torch.int32 if i==19 else torch.long),ids,FIELDS[i])
    require(all(not torch.is_tensor(v) or v.device.type=='cpu' for v in batch),ids,'pre-transfer device')
    if rehash:
        for j,draw in enumerate(draws):
            row=tuple(None if v is None else int(v[j]) if i==14 else v[j] for i,v in enumerate(batch))
            check_draw(row,draw,ds,split)

def loader(cfg,split,manifest,allowed,test_root=None):
    from utils.seed import seed_worker
    if split=='test' and cfg.train.lsce_arm!='hp':
        from utils.lsce_ledger import require_test
        require_test(cfg)
    dataset=BoundDataset(cfg,split,manifest,allowed,test_root)
    gen=torch.Generator().manual_seed(cfg.train.seed+dict(train=101,val=202,test=303)[split])
    return dataset,DataLoader(dataset,batch_size=dataset.batch_size,shuffle=split=='train',
        num_workers=cfg.data.num_workers,pin_memory=True,worker_init_fn=seed_worker,
        generator=gen,collate_fn=dataset.combine)

def unpack(batch,ds,draws,device):
    validate_batch(batch,ds,draws)
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in zip(FIELDS,batch)}


@torch.no_grad()
def probe_singleton(models,dataset,step,device):
    """Only VAL. Compare choices through first EOS, before finished-row masking."""
    from utils.lsce_engine import forward
    from utils.utils import decode_sequence_transformer
    from utils.seed import capture_rng_state,restore_rng_state
    require(dataset.split=='val','probe','VAL only')
    det,sp=models[:2]
    prev=det.training,sp.training,getattr(sp,'lsce_trace',False),torch.backends.cudnn.enabled
    state=capture_rng_state()
    try:
        torch.backends.cudnn.enabled=True
        det.eval();sp.eval();sp.lsce_trace=True
        rows=[dataset[0],dataset[1]]
        def infer(group):
            batch,draws=dataset.combine(group)
            x=unpack(batch,dataset.dataset_name,draws,device)
            z,_,_=forward(det,x,step)
            tokens,_=sp.sample(z,sample_max=1)
            raw=sp.lsce_choices[0].cpu().tolist()
            eos=raw.index(3)+1 if 3 in raw else None
            limit=sp.seq_length
            require(eos is not None or len(raw)==limit,x['image_id'],'stop state')
            valid=raw[:eos-1] if eos else raw
            slots=tokens[0,1:].cpu().tolist()
            expected=valid[:limit-1]
            require(slots[:len(expected)]==expected and not any(slots[len(expected):]),x['image_id'],'buffer')
            info=dict(id=x['image_id'][0],raw=raw,eos=eos,truncated=eos is None,choices=valid,
                      prefix=expected,limit=limit,cycles=len(raw),valid_length=len(valid),
                      text=decode_sequence_transformer(dataset.get_idx_to_word(),tokens[:,1:].cpu())[0],
                      temp=[t.item() for t in det.lsce_temp],loss_ind_applicable=det.loss_ind_applicable)
            logits=sp.lsce_logits[0,:eos].cpu()
            require(bool(torch.isfinite(logits).all()),info['id'],'nonfinite logits')
            return info,logits
        one,a=infer(rows[:1]); mixed,b=infer(rows)
        n=min(len(a),len(b))
        diff=(a[:n]-b[:n]).abs().numpy()
        top=np.unravel_index(diff.argmax(),diff.shape)
        result=dict(single=one,mixed=mixed,step=step,device=str(device),cudnn=torch.backends.cudnn.enabled,
                    maxima=diff.max(1).tolist(),indices=diff.argmax(1).tolist(),
                    max_error=float(diff[top]),worst=list(map(int,top)))
        require(not one['loss_ind_applicable'] and mixed['loss_ind_applicable'] and
                all(one[k]==mixed[k] for k in ('id','choices','prefix','text','eos','truncated','limit')),
                one['id'],result)
        return result
    finally:
        det.train(prev[0]);sp.train(prev[1]);sp.lsce_trace=prev[2]
        torch.backends.cudnn.enabled=prev[3]
        restore_rng_state(state)

