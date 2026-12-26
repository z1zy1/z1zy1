"""Map parsing, independent count audit and phase-bound projected inputs."""
import io
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .design import WIDTH, SWITCH, SIZES, SPLITS, sha, digest, require

BASE = ((255,255,255), (0,0,255), (128,128,128), (0,128,0), (0,255,0), (128,0,0), (255,0,0))
COLORS = {tuple(min(v+t,255) for v in color): i for i,color in enumerate(BASE) for t in (0,80)}


def rgb(x):
    require(x.shape == (256,256,3) and x.dtype == np.uint8, 'RGB format')
    ids = np.full((256,256), -1, np.int64)
    for color, i in COLORS.items():
        ids[(x == color).all(2)] = i
    require(ids.min() >= 0, 'unknown color')
    return ids


def parse(ds, first, second=None):
    require(isinstance(first,np.ndarray) and first.dtype == np.uint8, 'missing or invalid map')
    if ds == 'S':
        require(isinstance(second,np.ndarray), 'missing phase')
        a,b = rgb(first),rgb(second)
        require(np.array_equal(a == 0,b == 0), 'single white')
        return 7*a+b
    require(second is None and ds in ('M','C'), 'unexpected phase')
    if ds == 'M' and first.shape == (256,256,3):
        require((first == first[:,:,:1]).all(), 'unequal channels')
        first = first[:,:,0]
    require(first.shape == (256,256), 'map layout')
    if ds == 'C':
        require(np.isin(first,[0,255]).all(), 'binary lock')
        return (first > 0).astype(np.int64)
    require(np.isin(first,[0,128,255]).all(), 'M palette')
    return np.searchsorted([0,128,255],first).astype(np.int64)


def counts(ds, ids, valid):
    """Invalid payload is opaque. Only synthetic operator probes use partial masks."""
    k = WIDTH[ds]
    require(ids.shape == valid.shape == (256,256) and ids.dtype == np.int64
            and valid.dtype == np.bool_, 'map shape/type')
    v = ids[valid]
    require(((v >= 0) & (v < k)).all(), 'slot')
    if ds == 'S':
        require(((v//7 == 0) == (v%7 == 0)).all(), 'illegal S slot')
    axis = np.searchsorted(np.arange(1,29)*256//28, np.arange(256), side='right')
    fine = np.bincount((axis[:,None]*28+axis)[valid]*k+v,
                       minlength=784*k).reshape(784,k).astype(np.int32)
    cells = fine.reshape(14,2,14,2,k).transpose(0,2,1,3,4).reshape(196,4,k)
    return cells.sum(1,dtype=np.int32),fine


def audit_counts(ds, ids, valid, coarse, fine):
    for g,actual in ((14,coarse),(28,fine)):
        require(actual.dtype == np.int32 and actual.shape == (g*g,WIDTH[ds]), 'count shape')
        for i in range(g*g):
            y,x = divmod(i,g)
            sl = np.s_[256*y//g:256*(y+1)//g,256*x//g:256*(x+1)//g]
            expected = np.bincount(ids[sl][valid[sl]],minlength=WIDTH[ds])
            require(np.array_equal(expected,actual[i]), 'cell %d/%d' % (i,g))
        require(actual.sum() == valid.sum(), 'area')


def project(key, ids, valid):
    coarse,fine = counts(key.ds,ids,valid)
    out = {'ids':torch.from_numpy(np.where(valid,ids,-1))}
    if key.arm != 'NN':
        out['coarse'] = torch.from_numpy(coarse)
    if SWITCH[key.arm][3]:
        out['fine'] = torch.from_numpy(fine)
    return out


def checked_bytes(root, entry, phase, sample):
    require(entry['phase'] == phase and entry['id'] == sample, 'phase or ID')
    p = root / entry['file']
    require(not Path(entry['file']).is_absolute() and p.resolve(strict=True) == p and
            root in p.parents and p.is_file() and p.stat().st_nlink==1, 'root or shared inode')
    raw = p.read_bytes()
    require(len(raw) == entry['bytes'] and sha(raw) == entry['sha256'], 'input identity')
    return raw


def _map(ds,raw):
    allowed = {'S':('RGB',),'C':('L',),'M':('L','RGB')}
    with Image.open(raw) as im:
        require(im.format=='PNG' and im.size==(256,256) and im.mode in allowed[ds] and
                getattr(im,'n_frames',1)==1 and 'transparency' not in im.info, 'map encoding')
        return np.asarray(im)


def _paths(root,entries):
    paths = [(root / entry['file']).resolve(strict=True) for entry in entries.values()]
    require(all(root in p.parents for p in paths),'outside root')
    require(len({(p.stat().st_dev,p.stat().st_ino) for p in paths})==len(entries),
            'aliased phases')


def read_pair(key, root, row):
    name = row['id']
    entries = row['assets']
    phases = ['A','B'] + (['semA','semB'] if key.ds == 'S' else ['diff'])
    require(set(entries) == set(phases) and len({v['file'] for v in entries.values()}) == len(phases),
            'duplicate or missing path')
    _paths(root,entries)
    parts = [io.BytesIO(checked_bytes(root,entries[p],p,name)) for p in phases]
    features = [np.load(x,allow_pickle=False) for x in parts[:2]]
    for t in features:
        require(t.dtype == np.float32 and t.shape == (1024,14,14) and np.isfinite(t).all(), 'cache')
    maps = [_map(key.ds,x) for x in parts[2:]]
    ids = parse(key.ds,*maps)
    return features,ids


def _support(ds,split,support,expected):
    if ds=='S' and split!='test':
        if split=='train':
            legal = {0}|{7*a+b for a in range(1,7) for b in range(1,7)}
            trained = legal-{8,16,24,32,48}
            require(all(set(np.flatnonzero(row))==trained for row in support),'S training slots')
        else:
            require((support.sum(1)==29).all(),'S validation slots')
    require(digest(support.tolist())==digest(expected), 'quadrant slot identity')


def map_summary(ids):
    axis = np.arange(14)*256//14
    def present(array):
        return sorted(set(np.unique(array).tolist())-{0})
    return [present(ids),present(ids[np.ix_(axis,axis)]),float(np.count_nonzero(ids))/ids.size]


def audit_split(key, root, split, rows, ordered, identity, *, expected):
    require(len(ordered) == len(set(ordered)) == SIZES[key.ds][SPLITS.index(split)]
            and [r['id'] for r in rows] == ordered and digest(rows) == identity, 'ordered lock')
    empty = 0
    positive = []
    diagnostics = {}
    support = np.zeros((4,WIDTH[key.ds]),bool)
    for i,row in enumerate(rows):
        require((row['ds'],row['split'],row['index']) == (key.ds,split,i), 'split')
        _,ids = read_pair(key,root,row)
        empty += int(not ids.any())
        if split=='val':
            diagnostics[row['id']] = map_summary(ids)
        if split=='train':
            axis = np.arange(14)*256//14
            # Historical Full uses native coverage, old NN samples the grid.
            positive.append(bool(ids[np.ix_(axis,axis)].any() if key.ds=='C' else ids.any()))
        v = np.ones_like(ids,bool)
        coarse,fine = counts(key.ds,ids,v)
        audit_counts(key.ds,ids,v,coarse,fine)
        support |= (fine.reshape(14,2,14,2,-1).transpose(0,2,1,3,4).reshape(196,4,-1)>0).any(0)
    if key.ds == 'C':
        require(empty == (3883,754,1082)[SPLITS.index(split)], 'C zero count')
    _support(key.ds,split,support,expected)
    result = dict(empty=empty,support=support.tolist(),identity=identity)
    if split=='val':
        result['diagnostics'] = digest(diagnostics)
    if split=='train':
        inventory = [digest(r) for r in rows]
        result.update(positive=positive,inventory=inventory,
                      assets=digest(inventory),coverage=digest([key.ds,inventory,positive]))
    return result
