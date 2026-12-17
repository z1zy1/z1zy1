"""P0 static evidence, independent TRAIN/VAL reference and separate device geometry probe."""
import hashlib
import inspect
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OLD = Path('/root/autodl-tmp/CARD-a0-semantic-grid-dev-20261214/future/a0-semantic-grid/inputs')
S, M = 'second_cc', 'levir_mci'
OLD_SHA = {S:'784794649cefb8b67ef1464ad4506685439c46f5150ff2b70922b9e3de918487',
           M:'60cd46a10e4d9786ca96c26270d94b67852cabc6ef3e38c0bd9e29443733d789'}
GROUP_SHA = '6500f38e32fefa7343fba1eccd1babab921c7ce6ffaa64d41299e30509eb0212'
BUDGET_SHA = 'b1a84202fe9b11da91a8556b6950692cf700097961df72e893f0485092d73c47'
WEIGHTS = '5d3b4d8f582ecf877bcefcc6c2ede3d231295a113152264c88a21911f1a53b05'
PALETTE = [[0,0,255,0],[80,80,255,0],[0,128,0,1],[0,255,0,1],[80,208,80,1],
           [80,255,80,1],[128,0,0,2],[255,0,0,2],[208,80,80,2],[128,128,128,3],
           [208,208,208,3],[255,255,255,4],[0,0,0,5]]


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def read(path, expected):
    raw = Path(path).read_bytes()
    require(digest(raw) == expected, 'SHA mismatch '+str(path))
    return json.loads(raw)


def write_new(path, obj):
    with Path(path).open('x', encoding='utf8') as out:
        json.dump(obj, out, allow_nan=False, separators=(',', ':'))


def reference_image(dataset, path):
    with Image.open(path) as im:
        require(im.size == (256,256) and im.format == 'PNG' and
                im.mode in (('RGB',) if dataset == S else ('RGB','L')), path)
        pixels = np.asarray(im.convert('RGB')).copy()
    codes = pixels.astype(np.int32) @ np.array([65536,256,1], np.int32)
    values, inverse, n = np.unique(codes.ravel(), return_inverse=True, return_counts=True)
    classes, colors = [], Counter()
    for value, count in zip(values.tolist(), n.tolist()):
        rgb = (value >> 16, value >> 8 & 255, value & 255)
        colors[','.join(map(str,rgb))] = count
        if dataset == S:
            # Python min breaks ties at the earliest registered colour.
            classes.append(min(PALETTE, key=lambda row: sum((row[i]-rgb[i])**2 for i in range(3)))[3])
        else:
            require(dataset == M and len(set(rgb)) == 1 and rgb[0] in (0,128,255), path)
            classes.append({0:0,128:1,255:2}[rgb[0]])
    if dataset == S:
        pixels[codes == 0xffffff] = 0
    return np.array(classes, np.int64)[inverse].reshape(codes.shape), pixels.transpose(2,0,1), colors


def independent_counts(pair, bins, grid=(14,14)):
    h,w = pair.shape
    ny,nx = grid
    # Invert floor boundaries arithmetically, no searchsorted or loader helpers.
    y = ((np.arange(h)+1)*ny-1)//h
    x = ((np.arange(w)+1)*nx-1)//w
    cells = y[:,None]*nx+x[None,:]
    valid = pair >= 0
    require(np.all((pair >= -1) & (pair < bins)), 'pair domain')
    keys = cells[valid]*bins + pair[valid]
    return np.bincount(keys, minlength=ny*nx*bins).reshape(ny*nx,bins).astype(np.int32)


def compare(dataset, paths, decode):
    refs = [reference_image(dataset, path) for path in paths]
    pixels = np.stack([r[1] for r in refs])
    if dataset == S:
        a,b = (x[0] for x in refs)
        diff, pair, bins = np.where(a == b, 0, b+1), 6*a+b, 36
    else:
        a = b = None
        diff = pair = refs[0][0]
        bins = 3
    counts = independent_counts(pair, bins)
    actual = decode(dataset, paths)
    require(len(actual) == 5, 'decoded schema')
    transformed = []
    for k,(obj, expected) in enumerate(zip(actual,(a,b,diff,counts,pixels))):
        if expected is None:
            require(obj is None, k)
            transformed.append(None)
            continue
        value = obj.numpy()
        require(value.dtype == expected.dtype and np.array_equal(value,expected),
                'decoded tensor mismatch '+str(k))
        transformed.append(digest(value.tobytes()))
    totals = np.bincount(pair.ravel(), minlength=bins)
    require(np.array_equal(totals,actual[3].numpy().sum(0)), 'mass by class')
    idx = np.arange(14)*256//14
    nearest = pair[np.ix_(idx,idx)]
    changed = np.arange(bins)%7 != 0 if dataset == S else np.arange(bins)!=0
    mass = totals*changed
    D,V = int(mass.sum()), int(totals.sum())
    require(V == 65536 and D == np.count_nonzero(diff), 'D/V')
    raw = set(np.flatnonzero(mass).tolist())
    seen = set(np.unique(nearest).tolist()).intersection(raw)
    group = ('raw_empty' if not raw else 'all_missed' if not seen else
             'some_missed' if raw != seen else 'all_types_sampled')
    # A one-hot table recovers the complete coefficient vector of the gate summary
    # for arbitrary projected T. Independent rational reference vs FP32 grid path.
    summary = mass.astype(np.float64)/max(D,1)
    actual_mass = actual[3].numpy().sum(0)*changed
    result = actual_mass.astype(np.float32)/np.float32(max(1,int(actual_mass.sum())))
    require(np.allclose(result,summary,rtol=1e-5,atol=1e-6), 'gate coefficients')
    return dict(transformed=transformed, colors=[dict(r[2]) for r in refs],
                D=D, V=V, has=bool(D), rho=D/V, mixed_invalid_cells=0,
                counts_by_pair=totals.tolist(), gate_weights=summary.tolist(),
                max_gate_error=float(np.abs(result-summary).max()),
                raw=sorted(raw), nearest=sorted(seen), stratum=group)


def record(path, expected):
    path = Path(path)
    require(path.resolve(strict=True) == path and path.is_file(), path)
    st = path.stat()
    require(sha(path) == expected, path)
    return dict(path=str(path), sha256=expected, size=st.st_size, inode=[st.st_dev,st.st_ino])


def paths_for(dataset, split, key):
    require(dataset in (S,M) and split in ('train','val','test') and Path(key).name == key
            and key.endswith('.png'), key)
    base = Path('/root/autodl-tmp/z1zy1')/('SECOND-CC-AUG' if dataset == S else 'LEVIR-MCI-dataset')
    root = base/split if dataset == S else base/'images'/split
    rgb = ('rgb/A','rgb/B') if dataset == S else ('A','B')
    sem = ('sem/A','sem/B') if dataset == S else ('label',)
    return dict(rgb=[root/x/key for x in rgb], semantic=[root/x/key for x in sem],
                visual=[base/'features'/split/x/(key+'.npy') for x in rgb])


def verify_files(dataset, row, hashes):
    split, key = row['split'], row['sample_id']
    paths = paths_for(dataset, split, key)
    require(len(hashes)==2+len(paths['semantic']), key)
    result = dict(index=row['index'], split=split, sample_id=key)
    for field, entries in paths.items():
        if field != 'rgb':
            require([str(p) for p in entries] == [r['path'] for r in row[field]], 'phase '+key)
        expected = hashes[:2] if field=='rgb' else [r['sha256'] for r in row[field]]
        if field == 'semantic':
            require(expected == hashes[2:], 'semantic phase '+key)
        result[field] = [record(path,h) for path,h in zip(entries,expected)]
        require(len({tuple(r['inode']) for r in result[field]}) == len(entries), 'alias '+key)
    return result


def axes():
    return dict(order='row major, top left origin, raw pixel centers at integer coordinates',
                nearest=[256*i//14 for i in range(14)],
                area_edges=[256*i//14 for i in range(15)],
                area_centers=[(256*i//14+256*(i+1)//14-1)/2 for i in range(14)],
                cnn_centers=[i*16 for i in range(16)],
                cnn_pool_half_open=[[16*i//14,(16*(i+1)+13)//14] for i in range(14)],
                rgb_centers=[(16*i+0.5)*256/224-0.5 for i in range(14)],
                rgb_transform='OpenCV cubic 224, ImageNet mean/std, ResNet101 layer3 eval',
                registration='index correspondence only, no extra augmentation')

def one(args):
    dataset,row,hashes,decode = args
    result = verify_files(dataset,row,hashes)
    if row['split'] in ('train','val'):
        try:
            result.update(compare(dataset,[Path(p['path']) for p in result['semantic']],decode))
            for cache in result['visual']:
                f = np.load(cache['path'],allow_pickle=False)
                require(f.shape==(1024,14,14) and f.dtype==np.float32 and np.isfinite(f).all(), cache)
        except Exception as error:
            raise ValueError(row['sample_id']+' '+str(error)) from error
    return result


def check_colors(dataset, rows, expected, png):
    colors = Counter()
    gray_images = gray_pairs = 0
    for row in rows:
        for phase in row['colors']:
            colors.update(phase)
        gray = sum('208,208,208' in phase for phase in row['colors'])
        gray_images += gray
        gray_pairs += int(gray>0)
    ordered = digest(b''.join(bytes.fromhex(h) for phases in png.values() for h in phases[2:]))
    stats = dict(verified_png=sum(len(r['colors']) for r in rows),
                 pixel_rgb=dict(colors), ordered_png_sha256=ordered)
    if dataset == S:
        classes = [0]*6
        fallback = 0
        for color,n in colors.items():
            rgb = tuple(map(int,color.split(',')))
            distances = [sum((v-w)**2 for v,w in zip(rgb,item[:3])) for item in PALETTE]
            idx = distances.index(min(distances))
            target = PALETTE[idx][3]
            assignment = expected['assignment'][color]
            require(assignment['class_id'] == target and assignment['pixels']==n and
                    assignment['squared_distance']==distances[idx] and
                    assignment['match']==PALETTE[idx][:3], color)
            classes[target] += n
            if min(distances):
                fallback += n
        stats.update(gray208_images=gray_images,gray208_pairs=gray_pairs,
                     raw_black_pixels=colors['0,0,0'], nearest_pixels=fallback,
                     exact_pixels=sum(colors.values())-fallback, pixels_by_class_0_to_5=classes)
    for key,value in stats.items():
        require(value == expected[key], (key,value,expected[key]))
    return stats


def audit(dataset, output_dir, material_dir, decode=None, workers=6):
    """CPU only. Write the manifest and its receipt once."""
    import os
    require(os.environ.get('CUDA_VISIBLE_DEVICES') in ('','-1'), 'mask GPU before process start')
    import h5py
    import torch
    from concurrent.futures import ProcessPoolExecutor
    if decode is None:
        from utils.p0_data import decode
    torch.set_num_threads(1)
    material_dir,output_dir = Path(material_dir),Path(output_dir)
    fixed = read(ROOT/'configs/a0_grid_validation_groups.json', GROUP_SHA)
    groups = fixed['datasets'][{S:'SECOND-CC-AUG',M:'LEVIR-MCI'}[dataset]]
    expected = read(material_dir/'budget.json',BUDGET_SHA)['datasets'][dataset]['pixel_counts']
    old = read(OLD/(dataset+'_fusion.json'),OLD_SHA[dataset])
    require(not old['missing'], 'missing historical inputs')
    artifacts = {k:record(v['path'],v['sha256']) for k,v in old['artifacts'].items()}
    splits, references = (read(artifacts[k]['path'],artifacts[k]['sha256'])
                          for k in ('splits_json','eval_anno_path'))
    ann = Counter(a['image_id'] for a in references['annotations'])
    keyset = set(splits['idx_to_filename'].values())
    require(len(keyset) == len(splits['idx_to_filename']) == len(old['samples']) ==
            len(references['images']) and keyset==set(ann)=={r['id'] for r in references['images']},
            'split/reference coverage')
    nrefs = sum(ann.values())
    rows = {r['index']:r for r in old['samples']}
    require(rows.keys()==splits['idx_to_filename'].keys(), 'historical indices')
    with h5py.File(artifacts['h5_label_file']['path'],'r') as h5:
        starts = h5['label_start_idx'][:].reshape(-1)
        ends = h5['label_end_idx'][:].reshape(-1)
        require(h5['labels'].shape == (nrefs,23 if dataset==S else 41) and
                len(starts)==len(ends)==len(keyset),'H5 dimensions')
    palette = digest(json.dumps(PALETTE,separators=(',',':')).encode())
    require(palette=='a4dd6accf3177aa1a5904c5e7e6fd523729eede621d75f5f154cfd8807492145','palette')
    data = dict(dataset=dataset, artifacts=artifacts, samples=[], stats={}, geometry_audit=axes(),
                historical_manifest=OLD_SHA[dataset], groups_sha256=GROUP_SHA,budget_sha256=BUDGET_SHA,
                palette_sha256=palette, fallback_rule='squared RGB distance then earliest row',
                ignore_rule='joint -1 invalid, zero CNN copy after class decoding',
                cnn_transform_sha256=sha(inspect.getfile(decode)), audit_sha256=sha(__file__),
                test_scope='fingerprints and reference identity only')
    counts = {S:[8438,1190,1227],M:[6815,1333,1929]}[dataset]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, n in zip(('train','val','test'),counts):
            name = split+'_png_sha256.json'
            png_sha = groups['inputs_sha256'][name]
            png = read(material_dir/dataset/name,png_sha)
            indices = [str(i) for i in splits[split]]
            ids = [splits['idx_to_filename'][i] for i in indices]
            require(len(indices)==len(png)==n and set(ids)==set(png), split)
            jobs = []
            for i,key in zip(indices,ids):
                require(rows[i]['sample_id']==key and rows[i]['split']==splits['idx_to_split'][i]==split,key)
                if split!='test':
                    require(0<=starts[int(i)]<=ends[int(i)]<nrefs
                            and int(ends[int(i)])-int(starts[int(i)])+1==ann[key], 'caption span '+key)
                jobs.append((dataset,rows[i],png[key],decode))
            block = []
            for j,row in enumerate(pool.map(one,jobs,chunksize=16),1):
                block.append(row)
                if j%500 == 0:
                    print(dataset,split,j,n,flush=True)
            stats = dict(samples=n, manifest_sha256=png_sha, references=sum(ann[k] for k in ids))
            if split!='test':
                require(png_sha==expected[split]['manifest_sha256'], split)
                stats.update(check_colors(dataset,block,expected[split],png))
                stats['max_gate_error'] = max(r['max_gate_error'] for r in block)
                stats['strata'] = dict(Counter(r['stratum'] for r in block))
                if split=='val':
                    strata = defaultdict(set)
                    for r in block:
                        strata[r['stratum']].add(r['sample_id'])
                    require(strata=={k:set(v) for k,v in groups['validation_strata'].items()},'VAL strata')
            else:
                require(stats['references']==(6121 if dataset==S else 9645),split)
            data['samples'].extend(block)
            data['stats'][split] = stats
            print(dataset,split,stats,flush=True)
    require(len(data['samples'])==len(keyset)==len({r['sample_id'] for r in data['samples']}), 'IDs')
    output_dir.mkdir(parents=True,exist_ok=True)
    path = output_dir/(dataset+'.json')
    write_new(path,data)
    receipt = dict(path=str(path),sha256=sha(path),stats=data['stats'])
    write_new(output_dir/(dataset+'.receipt.json'),receipt)
    return receipt



def sample_controls(data):
    result = []
    for split in ('train','val'):
        rows = [r for r in data['samples'] if r['split']==split]
        buckets = defaultdict(list)
        for row in rows:
            buckets[('augment' in row['sample_id'],row['has'])].append(row)
        for (aug,change),items in sorted(buckets.items()):
            # SECOND: one per augmentation/change cell. MCI: two per change cell.
            for row in items[:1 if data['dataset']==S else 2]:
                wrong = next(x for x in reversed(rows) if
                             x['sample_id'].split('.')[0].split('_random_augment')[0] !=
                             row['sample_id'].split('.')[0].split('_random_augment')[0]
                             and all(x['rgb'][i]['sha256'] != row['rgb'][i]['sha256'] for i in (0,1)))
                result.append((row,wrong,aug,change))
    require(len(result)==8,'stratified coverage')
    return result


def geometry(input_manifest_path, weights_path, output_json):
    """Called only by the admitted device stage. Diagnostic TRAIN/VAL RGB features only."""
    import cv2
    import torch
    from models.semantic_resnet import SemanticResNet, SOURCE
    require(torch.cuda.is_available() and torch.are_deterministic_algorithms_enabled(),
            'deterministic device required')
    path = Path(input_manifest_path)
    receipt = json.loads(path.with_suffix('.receipt.json').read_bytes())
    data = read(path,receipt['sha256'])
    require(data['audit_sha256']==sha(__file__) and data['historical_manifest']==OLD_SHA[data['dataset']],
            'audit identity')
    require(Path(weights_path)==SOURCE and sha(weights_path)==WEIGHTS, 'ImageNet identity')
    require(torch.backends.cudnn.enabled, 'historical RGB extraction requires cuDNN')
    source = SemanticResNet(1111)
    model = torch.nn.Sequential(source.conv1,source.bn1,source.relu,source.maxpool,
                                source.layer1,source.layer2,source.layer3).eval().cuda()
    records = []
    failures = []
    def checked(row, field, i):
        split = row['split']
        require(split in ('train','val'),split)
        real = paths_for(data['dataset'],split,row['sample_id'])[field][i]
        item = row[field][i]
        require(item == record(real,item['sha256']),real)
        return real

    def image(row,i):
        with Image.open(checked(row,'rgb',i)) as im:
            return np.array(im.convert('RGB'))

    def features(images):
        resized = [cv2.resize(x,(224,224),interpolation=cv2.INTER_CUBIC) for x in images]
        x = np.stack(resized).astype(np.float32)/255.
        x = (x-np.array([0.485,0.456,0.406]))/np.array([0.229,0.224,0.224])
        with torch.no_grad():
            return model(torch.from_numpy(x.transpose(0,3,1,2).copy()).float().cuda()).cpu().numpy()

    for row,wrong,aug,change in sample_controls(data):
        for i in range(2):
            cache = np.load(checked(row,'visual',i),allow_pickle=False)
            x = image(row,i)
            controls = dict(same=x,swapped=image(row,1-i),wrong=image(wrong,i),horizontal=x[:,::-1],
                            vertical=x[::-1],transpose=x.transpose(1,0,2),
                            rot90=np.rot90(x),rot180=np.rot90(x,2),rot270=np.rot90(x,3))
            results = features(list(controls.values()))
            require(results.shape==(len(controls),1024,14,14) and np.isfinite(results).all(),row['sample_id'])
            errors = {}
            for key,feat in zip(controls,results):
                delta = np.abs(feat-cache)
                errors[key] = dict(mean=float(delta.mean()),maximum=float(delta.max()),
                                   identical_input=bool(np.array_equal(x,controls[key])))
            uncertain = [k for k,v in errors.items() if k!='same' and
                         (v['identical_input'] or v['mean']<=errors['same']['mean'])]
            # Reject a large same-phase deviation, or an alternative that fits better.
            if (errors['same']['mean'] > 1e-3 or
                    any(not errors[k]['identical_input'] and
                        errors[k]['mean']<errors['same']['mean'] for k in uncertain)):
                failures.append([row['sample_id'],i])
            records.append(dict(id=row['sample_id'],phase='AB'[i],wrong_id=wrong['sample_id'],
                                split=row['split'],change=change,augmented=aug,errors=errors,
                                ambiguous=uncertain,cache_sha256=row['visual'][i]['sha256']))
    report = dict(manifest_sha256=receipt['sha256'], weights_sha256=WEIGHTS,
                  missing_bn_counters=source.filled, torch=torch.__version__, cv2=cv2.__version__,
                  cuda=torch.version.cuda,cudnn_enabled=torch.backends.cudnn.enabled,
                  tf32_cudnn=torch.backends.cudnn.allow_tf32,tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                  geometry=axes(),records=records,failures=failures,
                  rgb_std=[0.229,0.224,0.224],extractor_sha256=sha(ROOT/'scripts/extract_features.py'),
                  scope='8 sampled IDs, both phases. No claim of full extraction equivalence.')
    write_new(output_json,report)
    require(not failures,failures)
    return report

