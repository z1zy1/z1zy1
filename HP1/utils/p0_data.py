"""P0 data path. Keep sampling provenance outside the fixed model tuple."""
from pathlib import Path
import hashlib
import io
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from utils.a0_grid_counts import pair_counts
from datasets.rcc_dataset_transformer_levir import (SECOND_SEMANTIC_RGB_TO_CLASS,
    RCCDataset, _collate_optional)

FIELDS = ('feature_before feature_after caption_tokens labels_with_ignore caption_mask '
          'image_before image_after mask semantic_labels semantic_targets semantic_dense '
          'semantic_before semantic_after semantic_diff changeflag image_id semantic_confidence '
          'grid_counts semantic_pixels').split()
META = {'split','mask_class','has_mask','has_semantic'}
PALETTE = np.array(list(SECOND_SEMANTIC_RGB_TO_CLASS), dtype=np.int32)
CLASSES = np.array(list(SECOND_SEMANTIC_RGB_TO_CLASS.values()), dtype=np.int64)
LUT = np.full(1 << 24, -1, np.int8)

def packed(x):
    return (x[...,0].astype(np.int32)*256+x[...,1])*256+x[...,2]

LUT[packed(PALETTE)] = CLASSES
LUT[packed(np.array([255,80,80]))] = 2

def require(ok, name, reason):
    if not ok:
        raise ValueError('%s: %s' % (name,reason))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def classes(x):
    ids = LUT[packed(x)].astype(np.int64)
    missing = ids < 0
    if missing.any():
        colors = x[missing].astype(np.int32)
        ids[missing] = CLASSES[((colors[:,None]-PALETTE)**2).sum(-1).argmin(-1)]
    return torch.from_numpy(ids)

def transform(ds, images, labels, need_pixels=True):
    if ds=='second_cc':
        a,b = labels
        valid = (a!=-1)&(b!=-1)
        diff = torch.where(a==b,torch.zeros_like(b),b+1)
        diff[~valid] = -1
    else:
        a=b=None
        diff, = labels
        valid = diff!=-1
    counts = pair_counts(ds,a,b if b is not None else diff)
    pixels = None
    if need_pixels:
        x = np.stack(images)
        if a is not None:
            x[(x==255).all(-1)] = 0
        x[:,~valid.numpy()] = 0
        pixels = torch.from_numpy(x.transpose(0,3,1,2).copy())
    return a,b,diff,counts,pixels

def decode(dataset, paths, expected=None, need_pixels=True):
    second = dataset=='second_cc'
    require(dataset in ('second_cc','levir_mci') and len(paths)==1+int(second),paths,'views')
    images,labels=[],[]
    for i,path in enumerate(paths):
        path=Path(path)
        if second:
            require(path.name==Path(paths[0]).name and not Path(paths[0]).samefile(paths[1]),path,'alias or ID')
            if path.parent.name in ('A','B'):
                require(path.parent.name=='AB'[i],path,'phase')
        data=path.read_bytes()
        if expected is not None:
            require(str(path.resolve())==expected[i]['path'] and sha(data)==expected[i]['sha256'],path,'source')
        with Image.open(io.BytesIO(data)) as im:
            require(im.format=='PNG' and im.size==(256,256) and
                    (im.mode=='RGB' or (not second and im.mode=='L')),path,'PNG format')
            x=np.asarray(im.convert('RGB'))
        images.append(x)
        if second:
            labels.append(classes(x))
        else:
            v=x[:,:,0]
            require((x==v[:,:,None]).all() and ((v==0)|(v==128)|(v==255)).all(),path,'MCI value')
            labels.append(torch.from_numpy(((v>0).astype(np.int64)+(v==255))))
    return transform(dataset,images,labels,need_pixels)

def normalize(item,ds,cnn,split):
    if isinstance(item,dict):
        name=item.get('image_id','missing ID')
        require(set(item)==set(FIELDS)|META and item['split']==split and
                item['mask_class'] is None and item['has_mask'] is False and
                item['has_semantic'] is True,name,'dict fields')
        item=tuple(item[k] for k in FIELDS)
    name=item[15] if isinstance(item,tuple) and len(item)>15 else '?'
    require(isinstance(item,tuple) and len(item)==19,name,'p0-19-v2')
    require(isinstance(name,str) and name and Path(name).name==name,name,'ID')
    for i in (5,6):
        require(isinstance(item[i],str) and Path(item[i]).name==name and
                Path(item[i]).parent.name=='AB'[i-5] and split in Path(item[i]).parts,name,'image order')
    require(type(item[14]) is int and item[14] in (-1,0,1),name,'flag')
    for i in (7,8,9,10,16):
        require(item[i] is None,name,FIELDS[i])
    second=ds=='second_cc'
    require(second or ds=='levir_mci',name,'dataset')
    for i in (2,3,4):
        v=item[i]
        require(isinstance(v,np.ndarray) and v.dtype==np.int64 and
                v.shape==(1 if split=='train' else 5,23 if second else 41),name,FIELDS[i])
    validate_tensors(item,ds,cnn,(),name)
    return item

def validate_tensors(row,ds,cnn,prefix,name):
    second=ds=='second_cc'
    specs={0:(torch.float32,(1024,14,14)),1:(torch.float32,(1024,14,14)),
           13:(torch.long,(256,256)),17:(torch.int32,(196,36 if second else 3))}
    if second:
        specs[11]=specs[12]=specs[13]
    if cnn:
        specs[18]=(torch.uint8,(2 if second else 1,3,256,256))
    for i in (0,1,11,12,13,17,18):
        v=row[i]
        if i not in specs:
            require(v is None,name,FIELDS[i])
        else:
            dtype,size=specs[i]
            require(torch.is_tensor(v) and v.dtype==dtype and tuple(v.shape)==prefix+size,name,FIELDS[i])

def collate(rows,ds,cnn,split):
    require(rows and all(type(v)==type(rows[0]) for v in rows),'batch','mixed format')
    items=[normalize(v,ds,cnn,split) for v in rows]
    out=tuple(_collate_optional([v[i] for v in items]) for i in range(19))
    validate_tensors(out,ds,cnn,(len(items),),out[15])
    require(len(set(out[15]))==len(items),out[15],'duplicate ID')
    return out

class BoundDataset(RCCDataset):
    def __init__(self,cfg,split,manifest,allowed):
        require(split in allowed,split,'not admitted')
        super().__init__(cfg,split)
        self.cnn=cfg.train.p0_arm in ('rn101','rn101_pos')
        self.records={str(r['index']):r for r in manifest if r['split']==split}
        require(set(self.records)==set(map(str,self.split_idxs)),split,'manifest index')

    def features(self,idx,split,name,paths):
        rec=self.records[str(idx)]
        require(split==self.split==rec['split'] and name==rec['sample_id'],name,'manifest ID')
        result=[]
        for i,path in enumerate(paths):
            v=rec['visual'][i]
            data=Path(path).read_bytes()
            require(str(Path(path).resolve())==v['path'] and sha(data)==v['sha256'],name,'feature phase')
            result.append(torch.FloatTensor(np.load(io.BytesIO(data),allow_pickle=False)))
        return result

    def semantics(self,idx,split,name):
        rec=self.records[str(idx)]
        paths=([self._resolve_semantic_diff_path(split,name)] if self.semantic_diff_only else
               [self._resolve_semantic_path(split,x,name) for x in (self.semantic_before_phase,self.semantic_after_phase)])
        values=decode(self.dataset_name,paths,rec['semantic'],self.cnn)
        if split!='test':
            for i,v in enumerate(values):
                if v is not None:
                    require(sha(v.numpy().tobytes())==rec['transformed'][i],name,'transform '+str(i))
        return values

    def __getitem__(self,index):
        row=super().__getitem__(index)
        return row,(self.draw,torch.initial_seed(),index)

    def combine(self,records):
        return (collate([v[0] for v in records],self.dataset_name,self.cnn,self.split),
                [v[1] for v in records])

def loader(cfg,split,manifest,allowed):
    from utils.seed import seed_worker
    dataset=BoundDataset(cfg,split,manifest,allowed)
    gen=torch.Generator().manual_seed(cfg.train.seed+dict(train=101,val=202,test=303)[split])
    return dataset,DataLoader(dataset,batch_size=dataset.batch_size,shuffle=split=='train',
        num_workers=cfg.data.num_workers,pin_memory=True,worker_init_fn=seed_worker,
        generator=gen,collate_fn=dataset.combine)

def unpack(batch,ds,cnn,device):
    require(len(batch)==19,'batch','schema')
    validate_tensors(batch,ds,cnn,(len(batch[15]),),batch[15])
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in zip(FIELDS,batch)}

