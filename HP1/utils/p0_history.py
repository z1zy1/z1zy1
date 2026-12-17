"""Independent A0-11 inventory. Pure reads, no framework, decoder or scoring calls."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

BASE = Path('/root/autodl-tmp/CARD-a0-semantic-grid-dev-20261214')
ORIGINAL = BASE/'future/a0-semantic-grid'
EVAL = BASE/'future/evaluation-r3/a0-semantic-grid'
PROTOCOL = 'a0_semantic_grid_20261214'
TRAIN = 'c62524bd6b447dcce5e9b4eba1aa8ab7fa276f6d0abe287b720c5fb2f1caa105'
FREEZE = '0ca98b2ec6c8572f22520315afe40cc238cfbaab544e6f7919c44ed759601f54'
R3 = '97eba1981a85307e735c51d5f1b4e17be90872fad508777ca12a6dac1a90b4b2'
SUMMARY = 'd53153434f3a842b05e1f3877a7211bc71ef0d959735c4d98705c45f27565097'
# Independent local delivery SHA256.json (evaluation-r3/runs/11/.../test_score.json).
SEEDS = (1111,2222,3333)
TEST = {
    'levir_mci': ('e7d8ea6ed7d969f048fabd289aaf0144e5e282ca24d04b17e3e479e431da2f0f',
                  '0315b9e4eba77a98fda0d5dbb3330058e9faabd3a74df718737b709031aec691',
                  '1e75521d1d1e7b3f031a05fac7cbc59b6916eedbfa96a4303e14d6a86894eb82'),
    'second_cc': ('e58c7c4ff4c3825257ee0aca43f67596aeb2dfa5362b7bc3dfb54595039be281',
                  '8da5359792f6dfeb326c1b8197aab9bde7c77406c125e7fd413f0b8c4aeef733',
                  '6c7a84ac577ef84240bc48dce773e50f6803c691216287bbedc7eac010dbd634')
}
REFERENCE = dict(Bleu_4=0.4375,METEOR=0.3377,ROUGE_L=0.6942,CIDEr=1.2299,SPICE=0.2607)
STEPS = tuple(range(1000,10001,1000))


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def sha(path):
    path = Path(path)
    require(path.resolve(strict=True)==path and path.is_file(),path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def stable(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
                                     separators=(',',':')).encode()).hexdigest()


def read(path, expected=None):
    if expected is not None:
        require(sha(path)==expected,path)
    return json.loads(Path(path).read_bytes())


def criterion(metrics):
    require(set(metrics)==set(REFERENCE),'five metrics')
    values = []
    for name,ref in REFERENCE.items():
        v = metrics[name]
        require(type(v) in (float,int) and math.isfinite(v) and v>=0, name)
        values.append(math.log(max(v,1e-12)/ref))
    return sum(values)/5


def winner(points):
    require(len(points)==10 and {p['step'] for p in points}==set(STEPS)
            and all(type(p['step']) is int for p in points),'ten distinct VAL steps')
    return max(points,key=lambda p:(criterion(p['metrics']),-p['step']))


def check_scores(report,scores):
    require(report['needs_rescore'] is True and type(scores) is dict and
            all(type(k) is int for k in scores) and set(scores)==set(STEPS),'complete rescore required')
    points = report['points']
    require(winner(points)['step']==report['step'],'original selection mismatch')
    replay = []
    for p in points:
        step = p['step']
        values = scores[step]
        require(criterion(values)==p['score'] and values==p['metrics'],'rescore mismatch '+str(step))
        replay.append(dict(step=step,metrics=values))
    require(winner(replay)['step']==report['step'],'supplemented selection mismatch')
    return dict(exact=True,step=report['step'],count=len(replay),scores_sha256=stable(scores))


def inventory(dataset, training, item):
    manifest = ORIGINAL/'inputs'/(dataset+'_fusion.json')
    require(str(manifest)==item['manifest'] and
            training['input_digests'][str(manifest)]==item['manifest_sha256'],manifest)
    data = read(manifest,item['manifest_sha256'])
    require(not data['missing'],'archived inputs missing')
    for k,v in data['artifacts'].items():
        require(v['path']==item['training_config']['data'][k] and sha(v['path'])==v['sha256'],k)
    splits = read(data['artifacts']['splits_json']['path'])
    ids = {s:[splits['idx_to_filename'][str(i)] for i in splits[s]] for s in ('train','val','test')}
    require(list(map(len,ids.values()))==([8438,1190,1227] if dataset=='second_cc' else [6815,1333,1929]),
            'input counts')
    observed = {s:[] for s in ids}
    for r in data['samples']:
        i,key,s = r['index'],r['sample_id'],r['split']
        require(splits['idx_to_split'][i]==s and splits['idx_to_filename'][i]==key,key)
        observed[s].append(key)
        require(len(r['visual'])==2 and len(r['semantic'])==(2 if dataset=='second_cc' else 1),key)
        for v in r['visual']+r['semantic']:
            require(sha(v['path'])==v['sha256'],v['path'])
    require(observed==ids,'sample order')
    return data['artifacts'],ids


def predictions(path,expected,ids):
    rows = read(path,expected)
    actual = [r['image_id'] for r in rows]
    require(len(actual)==len(ids)==len(set(ids)) and set(actual)==set(ids)
            and all(isinstance(r['caption'],str) for r in rows),path)
    return stable(actual)


def points_for(run, item, ref, val_ids):
    side = read(run/'validation_prediction_identity.json')
    require(set(side)==set(map(str,STEPS)), 'VAL metadata grid')
    choice = read(run/'best_snapshot_p1.json',item['selection_sha256'])
    require(choice['protocol_id']==PROTOCOL and choice['selection_metric_split']=='validation'
            and choice['selection_strategy']=='five_metric_equal_weight_log'
            and choice['selection']==dict(reference=REFERENCE,reference_sha256=stable(REFERENCE),
                                         rule='five_metric_equal_weight_log',split='validation',
                                         tie_break='earlier_step'), 'selection protocol')
    points = []
    with (run/'val_metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
        for rowno,row in enumerate(csv.DictReader(stream),2):
            if not any(row.values()):
                continue
            step = int(row['iter'])
            snap = run/'snapshots'/(run.name+'_checkpoint_%d.pt'%step)
            require(row['snapshot_path']==str(snap),snap)
            digest = item['files'][str(snap)]
            size = snap.stat().st_size
            require(read(str(snap)+'.metadata.json')==dict(filename=snap.name,sha256=digest,
                    size_bytes=size,step=step) and Path(str(snap)+'.sha256').read_text().split()==
                    [digest,snap.name],snap)
            pred = run/'eval_sents'/(run.name+'_sents_%d'%step)/'sc_results.json'
            psha = item['files'][str(pred)]
            identity = side[str(step)]
            require(identity==dict(prediction=str(pred),prediction_sha256=psha,reference=ref['path'],
                    reference_sha256=ref['sha256'],count=len(val_ids),sample_ids_sha256=stable(sorted(val_ids))),
                    'historical VAL identity '+str(step))
            order = predictions(pred,psha,val_ids)
            mpath = pred.parent/'metrics.json'
            raw = read(mpath)
            values = {k:float(row[k]) for k in REFERENCE}
            score = criterion(values)
            require(values=={k:raw[k] for k in REFERENCE},mpath)
            candidate = dict(iter=step,metrics=values,row=rowno,score=score,snapshot_path=str(snap),
                             snapshot_sha256=digest,snapshot_size_bytes=size)
            require(candidate in choice['candidates'],candidate)
            points.append(dict(step=step,metrics=values,score=score,checkpoint=str(snap),
                               checkpoint_sha256=digest,checkpoint_size=size,prediction_order_sha256=order,
                               score_file=str(mpath),score_file_sha256=sha(mpath),**identity))
    best = winner(points)
    require(len(choice['candidates'])==10 and choice['best'] in choice['candidates']
            and choice['best']['iter']==best['step'] and item['step']==best['step']
            and item['checkpoint']==item['original_checkpoint']==choice['best_snapshot']==best['checkpoint']
            and item['checkpoint_sha256']==choice['best_snapshot_sha256']==best['checkpoint_sha256']
            and item['checkpoint_size']==best['checkpoint_size']
            and item['validation_prediction']==best['prediction']
            and item['validation_metrics']==best['metrics'],'selected VAL checkpoint')
    return points

def test_reference(dataset, seed, item, summary, ref, test_ids, scorer):
    out = EVAL/'evaluations/11'/Path(item['selection']).parent.name
    score_sha = TEST[dataset][SEEDS.index(seed)]
    score = read(out/'test_score.json',score_sha)
    require(read(out/'test_score_identity.json')==dict(score_sha256=score_sha)
            and score['scorer']==scorer and score['split']=='test','TEST score identity')
    pred = out/'captions/test.json'
    psha = score['identity']['prediction_sha256']
    order = predictions(pred,psha,test_ids)
    test_set = set(test_ids)
    annotations = [a for a in read(ref['path'])['annotations'] if a['image_id'] in test_set]
    counter = Counter(a['image_id'] for a in annotations)
    require(counter.keys()==test_set and len({a['id'] for a in annotations})==len(annotations)
            and len(annotations)==(6121 if dataset=='second_cc' else 9645),'TEST references')
    identity = dict(checkpoint_sha256=item['checkpoint_sha256'], count=len(test_ids),frozen_sha256=R3,
                    prediction_sha256=psha,reference_count=len(annotations),reference_counts_sha256=stable(counter),
                    reference_sha256=ref['sha256'],sample_ids_sha256=stable(sorted(test_ids)),
                    selection_sha256=item['selection_sha256'],split='test',step=item['step'])
    require(identity==score['identity']==read(out/'prediction_identity.json')['identity'],'r3 prediction')
    require(read(out/'test_config.json')==read(out/'resolved_config.json')==item['config'],'r3 config')
    selected = [r['metrics'] for r in summary['rows'] if
                (r['dataset'],r['group'],r['seed'])==(dataset,'11',seed)]
    require(selected==[score['metrics']],'r3 summary')
    return dict(prediction=str(pred),prediction_sha256=psha,prediction_order_sha256=order,
                score=str(out/'test_score.json'),score_sha256=score_sha,metrics=score['metrics'],
                identity=identity,reference=ref['path'],reference_sha256=ref['sha256'])


def audit(dataset, seed):
    require(dataset in TEST and type(seed) is int and seed in SEEDS,'dataset/seed')
    key = 'runs/11/a0_11_%s_seed%d'%(dataset,seed)
    run = ORIGINAL/key
    training = read(ORIGINAL/'training.json',TRAIN)
    original = read(ORIGINAL/'frozen.json',FREEZE)
    revised = read(EVAL/'frozen.json',R3)
    summary = read(EVAL/'summary.json',SUMMARY)
    require(summary['frozen_sha256']==R3 and revised['evaluation_amendment']['original_frozen_sha256']==FREEZE
            and sha(EVAL/'training.json')==TRAIN and original['training_sha256']==revised['training_sha256']==TRAIN
            and original['protocol_id']==training['protocol_id']==revised['protocol_id']==PROTOCOL
            and training['scorer']==original['scorer']==revised['scorer'],'frozen identities')
    trees = {}
    for root,version,freeze,expected in ((ORIGINAL,'code',original,FREEZE),(EVAL,'code-eval-r3',revised,R3)):
        require(read(root/'frozen_identity.json')==dict(sha256=expected),'freeze sidecar')
        src = freeze['execution']['source']
        files = src['execution_files']
        require(len(files)==224 and stable(files)==src['execution_sha256'],version)
        for path,h in files.items():
            require(sha(BASE/version/path)==h,path)
        trees[version] = src['execution_sha256']
    item = original['runs'][key]
    require(dict(item,config=revised['runs'][key]['config'])==revised['runs'][key] and item['strict_load'],
            'r3 scientific delta')
    for path,h in item['files'].items():
        require(sha(path)==h,path)
    request = training['configurations'][key]
    initial = run/'initial_parameter_summary.json'
    info = read(initial)
    require(info['seed']==seed and info['protocol_id']==PROTOCOL and
            all(info[k] and all(len(v['sha256'])==64 and v['dtype'] and isinstance(v['shape'],list)
                for v in info[k].values()) for k in ('change_detector','speaker')),'initial tensors')
    require(read(run/'request_config.json')==request==read(run/'resolved_config.json')
            and read(run/'actual_model_config.json')==item['training_config']
            and request['train']['a0_grid_group']=='11' and request['train']['seed']==seed
            and request['data']['dataset']==dataset and item['training_config']['model']['num_semantic_classes']==8
            and item['training_config']['model']['semantic_fusion_dense_local_access'],'config')
    record = read(run/'run_summary.json')
    require((record['experiment_name'],record['dataset'],record['seed'],record['status'],record['final_global_step'])
            ==(run.name,dataset,seed,'completed',10000),'completion')
    require(read(run/'supplement_training_provenance.json')==dict(key=key,training_sha256=TRAIN,
            manifest_sha256=item['manifest_sha256']),'provenance')
    require(item['selection']==str(run/'best_snapshot_p1.json'),'selection path')
    artifacts,ids = inventory(dataset,training,item)
    ref = artifacts['eval_anno_path']
    points = points_for(run,item,ref,ids['val'])
    test = test_reference(dataset,seed,revised['runs'][key],summary,ref,ids['test'],original['scorer'])
    return dict(dataset=dataset,seed=seed,history_key=key,run=str(run),config=item['training_config'],
                manifest=item['manifest'],manifest_sha256=item['manifest_sha256'],artifacts=artifacts,
                reference=ref['path'],reference_sha256=ref['sha256'],initial=str(initial),
                initial_sha256=item['files'][str(initial)],selection=item['selection'],
                selection_sha256=item['selection_sha256'],points=points,step=item['step'],
                checkpoint=item['checkpoint'],checkpoint_sha256=item['checkpoint_sha256'],
                validation_metrics=item['validation_metrics'],validation_prediction=item['validation_prediction'],
                test=test,needs_rescore=True,reason='No per-point scorer identity in original VAL receipts',
                scorer=original['scorer'],training_sha256=TRAIN,train_freeze_sha=FREEZE,eval_freeze_sha=R3,
                summary_sha256=SUMMARY,trees=trees,files=item['files'],status='static_only')

