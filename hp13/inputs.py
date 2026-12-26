"""Audit-only projected captions. Never construct the historical mixed-split Dataset.

The trusted input broker binds source.json (metadata only) to the signed five
original asset hashes and to each authorized split projection. Never use this
module in the train, generation or scoring process. Split and H5 rows are in
the signed order. H5 keeps absolute zero-based start/end and slot numbers.
"""
from collections import Counter
import io
import json
from pathlib import Path
import re
from .design import SIZES, SPLITS, SWITCH, digest, require, sha
from .sampling import C_INPUT

LOCKS = dict(C=C_INPUT,M='60cd46a10e4d9786ca96c26270d94b67852cabc6ef3e38c0bd9e29443733d789')
BASIC = dict(vocab='vocab_json',split='splits_json',h5='h5_label_file',
             captions='caption_json',reference='eval_anno_path')
SPECIAL = ('<NULL>','<UNK>','<START>','<END>','<SEP>')


def _unique(pairs):
    require(len(dict(pairs))==len(pairs),'duplicate key')
    return dict(pairs)


def _read(root,name):
    p = root/name
    require(not Path(name).is_absolute() and root in p.parents and p.resolve(strict=True)==p
            and p.is_file() and p.stat().st_nlink==1, 'projected file')
    return p.read_bytes()


def _manifest(raw, ds, split, basic, bounds):
    obj = json.loads(raw,object_pairs_hook=_unique)
    require(not obj.get('missing') and set(obj['artifacts'])==set(BASIC.values()), 'basic manifest')
    require({k:obj['artifacts'][name]['sha256'] for k,name in BASIC.items()}==basic, 'basic digest')
    samples = obj['samples']
    n = sum(SIZES[ds])
    require(all(type(r['index']) is int or type(r['index']) is str and
                re.fullmatch('0|[1-9][0-9]*',r['index']) for r in samples),'original index type')
    require(len(samples)==len({r['sample_id'] for r in samples})==n and
            sorted(int(r['index']) for r in samples)==list(range(n)) and
            Counter(r['split'] for r in samples)==dict(zip(SPLITS,SIZES[ds])), 'source IDs')
    subset = [r for r in samples if r['split']==split]
    require([(s['sample_id'],int(s['index'])) for s in subset]==
            [(r['id'],r['global_index']) for r in bounds], 'source order')
    phases = ['A','B']+(['semA','semB'] if ds=='S' else ['diff'])
    records = []
    for i,s in enumerate(subset):
        files = s['visual']+s['semantic']
        require(len(s['visual'])==2 and len(files)==len(phases) and
                len(set(x['path'] for x in files))==len(files) and
                all(re.fullmatch('[a-f0-9]{64}',x['sha256']) for x in files),'source phases')
        records.append(dict(zip(phases,[x['sha256'] for x in files]),id=s['sample_id'],
                            ds=ds,split=split,index=i,global_index=int(s['index'])))
    return digest(records)


def phase_digest(rows):
    records = []
    for r in rows:
        require(type(r['index']) is type(r['global_index']) is int and r['global_index']>=0,
                'source index')
        records.append(dict({p:v['sha256'] for p,v in r['assets'].items()},id=r['id'],
                            ds=r['ds'],split=r['split'],index=r['index'],global_index=r['global_index']))
    return digest(records)


def _vocabulary(vocab,ds):
    size = 956 if ds=='S' else 860
    require(len(vocab)==size and all(type(k) is str and k and type(v) is int for k,v in vocab.items())
            and sorted(vocab.values())==list(range(size)) and
            [vocab.get(k) for k in SPECIAL]==list(range(5)), 'vocabulary')


def _sentences(bounds,captions,ref):
    ids = [r['id'] for r in bounds]
    require([x['id'] for x in ref['images']]==ids and set(captions)==set(ids), 'reference IDs')
    rows = ref['annotations']
    require(len(set(x['id'] for x in rows))==len(rows),'annotation IDs')
    received = {i:[] for i in ids}
    for row in rows:
        require(row['image_id'] in received and type(row['caption']) is str and row['caption'].strip(),
                'reference text')
        received[row['image_id']].append(row['caption'])
    require(captions==received, 'reference order')
    slots = []
    for r in bounds:
        lo,hi = r['start'],r['end']
        require(set(r)=={'id','global_index','start','end'} and
                type(r['global_index']) is type(lo) is type(hi) is int and r['global_index']>=0
                and 0<=lo<=hi and hi-lo+1==len(captions[r['id']]), 'absolute bounds')
        slots.extend(range(lo,hi+1))
    require(len(slots)==len(set(slots)), 'slot collision')
    return slots


def _labels(ds, raw, vocab, bounds, captions, slots):
    import h5py
    n,m = len(bounds),len(slots)
    width = 23 if ds=='S' else 41
    shapes = dict(label_start_idx=(n,),label_end_idx=(n,),absolute_slot=(m,),
                  label_length=(m,),labels=(m,width))
    with h5py.File(io.BytesIO(raw),'r') as f:
        require(set(f.keys())==set(shapes),'H5 schema')
        for name,shape in shapes.items():
            require(isinstance(f.get(name,getlink=True),h5py.HardLink),'H5 link')
            item = f[name]
            require(isinstance(item,h5py.Dataset) and not item.is_virtual and not item.external and
                    item.shape==shape and item.dtype.kind in ('i','u'),'H5 dataset')
        require(f['label_start_idx'][:].tolist()==[r['start'] for r in bounds] and
                f['label_end_idx'][:].tolist()==[r['end'] for r in bounds] and
                f['absolute_slot'][:].tolist()==slots, 'absolute slots')
        lengths,labels = f['label_length'][:],f['labels'][:]
    count = unknown = 0
    for row in bounds:
        for sentence in captions[row['id']]:
            seq = [2]+[vocab.get(w,1) for w in sentence.split()]+[3]
            require(len(seq)<=width and len(seq)==lengths[count] and
                    labels[count].tolist()==seq+[0]*(width-len(seq)), 'H5 token or length')
            count += 1
            unknown += seq.count(1)
    require(count==m,'caption count')
    return unknown


def origin(ds,split,source_lock,basics,phases,bounds,vocab,captions,reference,support):
    """Build from independently extracted source rows BEFORE creating a view.

    The original reader supplies the sliced absolute H5 bounds, texts and
    references in original order. A separate grant binds this projection,
    including ordered tokens. The receiver also checks the H5 slot, padding,
    length and token bytes against that representation.
    """
    return dict(version='HP13-origin.2',ds=ds,split=split,source_lock=source_lock,
                basics=basics,phases=phases,bounds=digest(bounds),vocab=digest(vocab),
                captions=digest(captions),reference=digest(reference),
                labels=digest([bounds,token_projection(bounds,captions,vocab)]),support=support)


def verify_origin(expected,actual,proof):
    require(digest(expected)==proof, 'unsigned original projection')
    require(digest(actual)==proof, 'projection conversion mismatch')


def audit_files(key,split,root,metadata,ordered,*,proof=None):
    key.check(SWITCH[key.arm])
    root = Path(root)
    ds = key.ds
    require(root.is_absolute() and root.resolve(strict=True)==root and split in SPLITS,
            'audit root or split')
    require(set(metadata)=={'ds','split','source_lock','basics','assets','ordered','origin'}
            and (metadata['ds'],metadata['split'])==(ds,split) and
            metadata['ordered']==digest(ordered) and len(ordered)==len(set(ordered))==
            SIZES[ds][SPLITS.index(split)], 'split identity')
    basic,assets = metadata['basics'],metadata['assets']
    require(set(basic)==set(assets)==set(BASIC) and all(re.fullmatch('[0-9a-f]{64}',v)
            for v in basic.values()) and len({v['file'] for v in assets.values()})==5, 'basic files')
    source = _read(root,'source.json')
    require(sha(source)==metadata['source_lock']==LOCKS.get(ds,metadata['source_lock']), 'source lock')
    files = {}
    for name,entry in assets.items():
        require(set(entry)=={'file','sha256','bytes'}, 'asset schema')
        raw = _read(root,entry['file'])
        require(len(raw)==entry['bytes'] and sha(raw)==entry['sha256'], 'asset digest')
        files[name] = raw if name=='h5' else json.loads(raw,object_pairs_hook=_unique)
    bounds = files['split']
    require([r['id'] for r in bounds]==ordered,'ordered IDs')
    phases = _manifest(source,ds,split,basic,bounds)
    _vocabulary(files['vocab'],ds)
    caps = files['captions']
    slots = _sentences(bounds,caps,files['reference'])
    n = (42126,5950,6121)[SPLITS.index(split)] if ds=='S' else 5*len(ordered)
    require(len(slots)==n and max(slots)<(54197 if ds=='S' else 50385), 'split slots')
    if ds!='S' or split!='train':
        expected = {2:1,3:3,4:5,5:1218} if (ds,split)==('S','test') else {5:len(ordered)}
        require(Counter(map(len,caps.values()))==expected, 'sentence counts')
    source_record = metadata['origin']
    support = source_record['support']
    actual = origin(ds,split,sha(source),basic,phases,bounds,files['vocab'],caps,
                    files['reference'],support)
    verify_origin(source_record,actual,proof)
    if split!='train':
        from .scoring import reference_view
        reference_view(ds,split,ordered,files['reference'])
    unknown = _labels(ds,files['h5'],files['vocab'],bounds,caps,slots)
    if ds=='S' and split!='test':
        require(unknown==(0 if split=='train' else 88),'S unknown words')
    result = dict(ordered=digest(ordered),bounds=digest(bounds),source_lock=sha(source),phases=phases,
                origin=proof,support=support,
                projection=digest(metadata),vocab=digest(files['vocab']),slots=digest(slots),
                reference=digest(files['reference']),count=n,unknown=unknown)
    result['generation_vocab'] = digest({str(i):word for word,i in files['vocab'].items()})
    if split=='train':
        result['labels'] = digest([bounds,token_projection(bounds,caps,files['vocab'])])
    return result


def token_projection(bounds,captions,vocab):
    return {str(row['start']+j):[2]+[vocab.get(w,1) for w in sentence.split()]+[3]
            for row in bounds for j,sentence in enumerate(captions[row['id']])}
