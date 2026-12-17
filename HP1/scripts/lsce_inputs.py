"""Independent pixel reference, input lineage and count archives, LSCE v2.1."""
import os, json, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch, h5py
from scripts import p0_inputs as p
from scripts.p0_inputs import require, read, sha, digest, S, M, record
from utils.lsce_data import (VERSION, FIELDS, K, decode, transformed, signature, nested,
                            numerators, loader, unpack, common_draws)
from utils.a0_p0_protocol import digest as identity, commit

def reference(ds,a,b):
    maps=[a,b] if ds==S else [b]
    require(ds in K and (ds==S or a is None),'dataset/views')
    require(all(isinstance(x,np.ndarray) and x.dtype.kind=='i' and x.shape==(256,256)
                and x.min()>=-1 and x.max()<(6 if ds==S else 3) for x in maps),'pixel domain')
    valid=(a!=-1)&(b!=-1) if ds==S else b!=-1
    pair=np.full(b.shape,-1,dtype=np.int64)
    diff=pair.copy()
    if ds==S:
        pair[valid]=6*a[valid].astype(np.int64)+b[valid]
        diff[valid]=np.where(a[valid]==b[valid],0,b[valid]+1)
    else:
        pair[valid]=diff[valid]=b[valid]
    def grid(m):
        e=[i*256//m for i in range(m+1)]
        g=np.empty((m*m,K[ds]),np.int32)
        for y in range(m):
            for x in range(m):
                v=pair[e[y]:e[y+1],e[x]:e[x+1]].ravel()
                g[y*m+x]=np.bincount(v[v>=0],minlength=K[ds])
        return g
    return pair,diff,grid(14),grid(28)

def compare(ds,paths,values):
    refs=[p.reference_image(ds,x) for x in paths]
    a=refs[0][0] if ds==S else None
    b=refs[-1][0]
    pair,diff,g,f=reference(ds,a,b)
    require(len(values)==6,'transform slots')
    for i,(v,r) in enumerate(zip(values,(a,b if ds==S else None,diff,g,None,f))):
        if r is None:require(v is None,('null slot',i))
        elif v is None or v.numpy().shape!=r.shape or v.numpy().dtype!=r.dtype or not np.array_equal(v.numpy(),r):
            where=None if v is None or v.numpy().shape!=r.shape else np.argwhere(v.numpy()!=r)[0]
            raise ValueError(('slot mismatch',i,where))
    c=nested(values[3],values[5])
    nums=numerators(c)
    # Independent signed differences from raw row/column slices.
    fine=f.astype(np.int64).reshape(28,28,-1)
    tl,tr,bl,br=(fine[y::2,x::2].reshape(196,-1) for y,x in ((0,0),(0,1),(1,0),(1,1)))
    n=g.sum(1,keepdims=True)
    for i,t in enumerate((tr+br-tl-bl,bl+br-tl-tr,tl+br-tr-bl)):
        require(np.array_equal(n*t-t.sum(1,keepdims=True)*g,nums[:,i]),('numerator',i))
    totals=np.bincount(pair[pair>=0],minlength=K[ds])
    require(np.array_equal(totals,g.sum(0)),'mass by class')
    ix=np.arange(14)*256//14
    nearest=pair[np.ix_(ix,ix)]
    changed=np.arange(K[ds])%7!=0 if ds==S else np.arange(3)!=0
    mass=totals*changed
    D,V=int(mass.sum()),int(totals.sum())
    require(V==65536 and D==np.count_nonzero(diff>0),'D/V')
    raw=set(np.flatnonzero(mass).tolist())
    seen=set(np.unique(nearest).tolist()).intersection(raw)
    group=('raw_empty' if not raw else 'all_missed' if not seen else
           'some_missed' if raw!=seen else 'all_types_sampled')
    summary=mass.astype(np.float64)/max(D,1)
    actual=(values[3].numpy().sum(0)*changed).astype(np.float32)/np.float32(max(1,D))
    require(np.allclose(actual,summary,rtol=1e-5,atol=1e-6),'gate coefficients')
    layout=nums/np.maximum(n[:,None,:],1)**2
    return dict(transformed=transformed(values),colors=[dict(r[2]) for r in refs],
        D=D,V=V,has=bool(D),rho=D/V,mixed_invalid_cells=0,invalid=65536-V,
        counts_by_pair=totals.tolist(),gate_weights=summary.tolist(),max_gate_error=float(abs(actual-summary).max()),
        raw=sorted(raw),nearest=sorted(seen),stratum=group,layout_cells=int(np.any(nums,axis=(1,2)).sum()),
        direction_energy=(layout**2).sum((0,2)).tolist(),numerator_sha256=digest(nums.tobytes()),
        support_h=np.any(c!=0,0).astype(int).tolist(),
        support_l=np.concatenate([(g!=0).any(0)[None],(nums!=0).any(0)]).astype(int).tolist())

def feature_records(rec):
    features=[]
    for i,cache in enumerate(rec['visual']):
        f=np.load(cache['path'],allow_pickle=False)
        require(f.shape==(1024,14,14) and f.dtype==np.float32 and np.isfinite(f).all(),cache)
        features.append(signature(f,FIELDS[i]))
    return features

def one(job):
    ds,row,hashes=job
    try:
        r=p.verify_files(ds,row,hashes)
        if row['split']=='test':return r,None
        paths=[Path(x['path']) for x in r['semantic']]
        vals=decode(ds,paths,r['semantic'])
        r.update(compare(ds,paths,vals),features=feature_records(r))
        return r,arrays(vals)
    except Exception as exc: raise ValueError((ds,row['split'],row['sample_id'],str(exc))) from exc

def arrays(values):
    return b''.join(values[i].numpy().tobytes() for i in (3,5))

def archive(folder,r,blob):
    """Atomic content commit; identical re-entry verifies prior bytes, never feeds them to the model."""
    require(r['version']==VERSION,'archive version')
    folder=Path(folder)
    require(folder.resolve()==folder,folder)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/('%s-%s-%08d.i32'%(r['dataset'],r['split'],int(r['index'])))
    require(path.resolve()==path and not path.is_symlink(),path)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
            f.write(blob);f.flush();os.fsync(f.fileno())
        try:os.link(f.name,path)
        finally:os.unlink(f.name)
        path.chmod(0o444)
    require(sha(path)==digest(blob),('conflicting count shard',path))
    entry=dict(version=VERSION,dataset=r['dataset'],split=r['split'],sample_id=r['sample_id'],index=r['index'],
               source=identity([r[x] for x in ('semantic','visual','rgb','h5','span','transformed','features')]),
               path=str(path),nbytes=len(blob),sha256=digest(blob),arrays=[])
    offset=0
    for i in (3,5):
        sig=r['transformed'][i]
        size=sig['nbytes']
        require(sig['sha256']==digest(blob[offset:offset+size]),('archive slot',path,i))
        entry['arrays'].append(dict(sig,offset=offset))
        offset+=size
    require(offset==len(blob),path)
    receipt=path.with_suffix('.json')
    require(receipt.resolve()==receipt and not receipt.is_symlink(),receipt)
    if not receipt.exists():commit(receipt,entry)
    require(json.loads(receipt.read_bytes())==entry,('archive identity',receipt))
    return dict(entry,receipt_sha256=sha(receipt))

def test_archive(root,rec,paths,values):
    require(rec['split']=='test','split')
    folder=Path(root)/'counts'
    target=folder/('%s-test-%08d.json'%(rec['dataset'],int(rec['index'])))
    if not target.exists():
        results=compare(rec['dataset'],paths,values)
    else:
        results=dict(transformed=transformed(values))
    return archive(folder,dict(rec,**results),arrays(values))

def audit(dataset,output_dir,material_dir,workers=6,cfg=None):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') in ('','-1') and not torch.cuda.is_available(),'CPU only')
    torch.set_num_threads(1)
    ds=dataset
    require(cfg is not None and cfg.data.dataset==ds,'supply registered cfg')
    output=Path(output_dir).resolve()
    material=Path(material_dir)
    groups=read(p.ROOT/'configs/a0_grid_validation_groups.json',p.GROUP_SHA)['datasets'][
        {S:'SECOND-CC-AUG',M:'LEVIR-MCI'}[ds]]
    expected=read(material/'budget.json',p.BUDGET_SHA)['datasets'][ds]['pixel_counts']
    old=read(p.OLD/(ds+'_fusion.json'),p.OLD_SHA[ds])
    require(not old['missing'],'historical inputs')
    art={k:record(v['path'],v['sha256']) for k,v in old['artifacts'].items()}
    for k,v in art.items():require(str(Path(getattr(cfg.data,k)).resolve())==v['path'],k)
    splits,refs=(read(art[k]['path'],art[k]['sha256']) for k in ('splits_json','eval_anno_path'))
    ann=Counter(a['image_id'] for a in refs['annotations'])
    keys=set(splits['idx_to_filename'].values())
    require(len(keys)==len(splits['idx_to_filename'])==len(old['samples'])==len(refs['images'])
            and keys==set(ann)=={r['id'] for r in refs['images']},'references')
    rows={r['index']:r for r in old['samples']}
    require(rows.keys()==splits['idx_to_filename'].keys(),'historical indices')
    with h5py.File(art['h5_label_file']['path'],'r') as h5:
        starts=h5['label_start_idx'][:].reshape(-1)
        ends=h5['label_end_idx'][:].reshape(-1)
        require(h5['labels'].shape==(sum(ann.values()),23 if ds==S else 41) and
                len(starts)==len(ends)==len(keys),'H5 shape')
    require(all(0<=int(lo)<=int(hi)<sum(ann.values()) for lo,hi in zip(starts,ends))
            and np.array_equal(np.sort(starts.astype(np.int64)),np.r_[0,np.sort(ends.astype(np.int64))[:-1]+1])
            and max(ends)==sum(ann.values())-1,'H5 partition')
    data=dict(version=VERSION,dataset=ds,artifacts=art,samples=[],stats={},geometry_audit=p.axes(),
              historical_manifest=p.OLD_SHA[ds],groups_sha256=p.GROUP_SHA,budget_sha256=p.BUDGET_SHA,
              palette_sha256=identity(p.PALETTE),fallback_rule='squared RGB distance then earliest row',
              ignore_rule='joint -1 invalid',transform_sha256=sha(p.ROOT/'utils/lsce_data.py'),
              audit_sha256=sha(__file__),test_scope='fingerprints, H5 span metadata and reference identity only')
    counts={S:[8438,1190,1227],M:[6815,1333,1929]}[ds]
    for split,n in zip(('train','val','test'),counts):
        name=split+'_png_sha256.json'
        png_sha=groups['inputs_sha256'][name]
        png=read(material/ds/name,png_sha)
        indices=[str(i) for i in splits[split]]
        ids=[splits['idx_to_filename'][i] for i in indices]
        require(len(indices)==len(png)==n and set(ids)==set(png),split)
        jobs=[]
        for i,key in zip(indices,ids):
            require(rows[i]['sample_id']==key and rows[i]['split']==splits['idx_to_split'][i]==split,key)
            require(int(ends[int(i)])-int(starts[int(i)])+1==ann[key],('caption span',key))
            jobs.append((ds,rows[i],png[key]))
        block=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for j,(r,blob) in enumerate(pool.map(one,jobs,chunksize=8),1):
                i=int(r['index'])
                r.update(dataset=ds,version=VERSION,h5=art['h5_label_file']['sha256'],span=[int(starts[i]),int(ends[i])])
                if split!='test':r['archive']=archive(output/'counts',r,blob)
                block.append(r)
                if j%500==0:print(ds,split,j,n,flush=True)
        stats=dict(samples=n,manifest_sha256=png_sha,references=sum(ann[k] for k in ids))
        if split!='test':
            require(png_sha==expected[split]['manifest_sha256'],split)
            stats.update(p.check_colors(ds,block,expected[split],png))
            stats['max_gate_error']=max(r['max_gate_error'] for r in block)
            stats['strata']=dict(Counter(r['stratum'] for r in block))
            stats['support']=np.flatnonzero(np.sum([r['counts_by_pair'] for r in block],axis=0)).tolist()
            require(stats['support']==([1,2,3,6,7,8,9,12,13,14,15,18,19,20,28] if ds==S else [0,1,2]),stats['support'])
            for field in ('support_h','support_l'):
                stats[field]=np.any([r[field] for r in block],axis=0).astype(int).tolist()
            if split=='val':
                strata=defaultdict(set)
                for r in block:strata[r['stratum']].add(r['sample_id'])
                require(strata=={k:set(v) for k,v in groups['validation_strata'].items()},'VAL strata')
            else:
                require(sum(r['has'] for r in block)==(6132 if ds==S else 3479),'changed images')
                if ds==S:require(sum(r['D'] for r in block)==81601652,'changed pixels')
            if cfg.train.lsce_arm=='hp':
                from utils.hp_protocol import guard
                lease=guard(cfg,split)
                require(lease['op']=='cpu','HP audit only')
                lease['manifest']=block
            dataset_obj,batches=loader(cfg,split,block,['train','val'])
            seen=set();proofs=[]
            for batch,draws in batches:
                x=unpack(batch,ds,draws,'cpu')
                require(not seen.intersection(x['image_id']),'duplicate batch ID')
                seen.update(x['image_id'])
                proofs.append(common_draws(draws))
            require(seen==set(ids),'dataset coverage')
            stats['draws_sha256']=commit(output/(ds+'-'+split+'-draws.json'),proofs)
        else:require(stats['references']==(6121 if ds==S else 9645),split)
        data['samples'].extend(block)
        data['stats'][split]=stats
        print(ds,split,stats,flush=True)
    require(len(data['samples'])==len(keys)==len({r['sample_id'] for r in data['samples']}),'IDs')
    path=output/(ds+'.json')
    receipt=dict(path=str(path),sha256=commit(path,data),stats=data['stats'])
    commit(path.with_suffix('.receipt.json'),receipt)
    return receipt


