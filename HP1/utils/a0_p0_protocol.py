"""Single P0 identity resolver. No output paths supplied by callers."""
import csv, hashlib, json, math, os, re, tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from utils.semantic_controls import P0_PROTOCOL, P0_ARMS, SEEDS, METRICS, REFERENCE
from utils.attr_dict import AttrDict

CODE=Path(__file__).resolve().parents[1]
ROOT=Path('/root/autodl-tmp/CARD-a0-p0-rn101-pos-20261215')
DATA=('second_cc','levir_mci')
CSV={'formal':'f412519274ffe64c3890447956c7cabcf6ca4bd3d8d195cbd36846048007b1f9',
     'trial':'27282c14b0bec8bb2ac5dcfa9b15c99e37bc61b81fc74695e15e46a77314ed43'}
REG='741c01c725767c17b6d56515742a79b2ea19713e7b4121deecd03f8b81d700f2'
def check(ok,why):
    if not ok: raise ValueError(str(why))
def read(p):
    return json.loads(Path(p).read_bytes())
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,
                                     ensure_ascii=False).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as src:
        for part in iter(lambda:src.read(4<<20),b''):h.update(part)
    return h.hexdigest()
def plain(x):
    if isinstance(x,dict):return AttrDict({k:plain(v) for k,v in x.items()})
    return x
def path_ok(p):
    p=Path(p)
    check(p.is_absolute() and p.resolve()==p and not p.is_symlink(),p)
    return p
def commit(path,value):
    path=path_ok(path)
    raw=json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    os.link(f.name,str(path))
    os.unlink(f.name)
    path.chmod(0o444)
    return sha(path)
def matrix(stage,**filters):
    check(stage in CSV,stage)
    p=CODE/'configs'/('p0_'+stage+'.csv')
    check(sha(p)==CSV[stage],p)
    with p.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    n=24 if stage=='formal' else 8
    check(len(rows)==len({r['logical_key'] for r in rows})==n,'matrix')
    for i,row in enumerate(rows,1):
        check(row['plan_row_sha256']==digest({k:v for k,v in row.items() if k!='plan_row_sha256'})
              and row['protocol_id']==P0_PROTOCOL and row['stage']==stage and int(row['plan_order'])==i,row)
    result=[r for r in rows if all(r[k]==str(v) for k,v in filters.items() if v is not None)]
    check(result,'no registered keys')
    return result
def schedule(reuse):
    check(set(reuse)==set(DATA) and all(type(v)==bool for v in reuse.values()),'reuse')
    return [r for r in matrix('formal') if r['arm']!='grid' or not reuse[r['dataset']]]
def legacy_key(r):
    return 'runs/11/a0_11_%s_seed%s'%(r['dataset'],r['seed'])
def config(r,run,op):
    p=CODE/'configs/a0_p0_registration.json'
    check(sha(p)==REG,p)
    cfg=plain(read(p)[legacy_key(r)])
    check(cfg.train.pop('a0_grid_group')=='11' and cfg.data.dataset==r['dataset'] and
          str(cfg.train.seed)==r['seed'],'template')
    cfg.train.update(protocol_id=P0_PROTOCOL,p0_arm=r['arm'],p0_stage='replay' if op=='replay' else r['stage'])
    cfg.exp_dir=str(run.parent);cfg.exp_name=run.name
    cfg.model.num_semantic_classes=8
    m=cfg.model.transformer_decoder
    m.vocab_size,m.seq_length=(956,23) if r['dataset']=='second_cc' else (860,41)
    cfg.train.max_iter=cfg.train.total_steps=10000
    if r['stage']=='trial':
        cfg.train.snapshot_interval=cfg.train.eval_interval=cfg.train.save_interval=650
    from utils.config_validation import validate_resolved_config
    validate_resolved_config(cfg,phase='test' if op=='test' else 'train')
    return cfg
def resolve(root,r,op,attempt,*,fixture=False):
    root=path_ok(root)
    check(root==ROOT if not fixture else (root/'fixture-only').is_file() and ROOT not in root.parents and root!=ROOT,'root')
    check(re.fullmatch('[a-z][a-z0-9-]{0,39}',attempt),'attempt')
    stage=r['stage'];arm=r['arm']
    check(r==matrix(stage,logical_key=r['logical_key'])[0],'row')
    check(op in (('trial','trial-admit','preflight') if stage=='trial' else
                 ('preflight','train','select','freeze','test','summary','replay')),op)
    if op=='replay':check(arm=='grid','replay only G')
    name='p0_%s_%s_seed%s'%(arm,r['dataset'],r['seed'])
    base=path_ok(root/('replay' if op=='replay' else stage)/attempt)
    run=path_ok(base/r['train_path_if_new']) if stage=='formal' else path_ok(base/r['trial_id'])
    ev=path_ok(base/'evaluations'/arm/name) if stage=='formal' else None
    if ev: check(run==base/'runs'/arm/name and ev==base/r['evaluation_path_if_new'],'layout')
    cfg=config(r,run,op)
    return dict(protocol_id=P0_PROTOCOL,protocol_root=str(base),stage=stage,operation=op,
                attempt_id=attempt,logical_key=r['logical_key'],trial_id=r['trial_id'],
                plan_row_sha256=r['plan_row_sha256'],train_path=str(run),evaluation_path=str(ev) if ev else None,
                config=cfg,config_digest=digest(cfg),allowed_splits=['test'] if op=='test' else ['train','val'],
                schedule_total_updates=10000,updates=20 if op=='replay' else int(r['updates']),fixture=fixture)
def reject_legacy(cfg,*paths):
    if cfg is not None:
        protocol=str(getattr(cfg.train,'protocol_id',''))
        check(protocol!=P0_PROTOCOL and not hasattr(cfg.train,'p0_arm'),'P0 controller required')
        check(not protocol.startswith('a0_lsce') and not hasattr(cfg.train,'lsce_arm'),'LSCE controller required')
        paths=(*paths,cfg.exp_dir,cfg.exp_name)
    for value in paths:
        if not value or str(value).startswith('--'):continue
        for p in (Path(value),Path(value).resolve()):
            check(ROOT not in (p,*p.parents) and not any(x.startswith(('p0_','trial_second_cc_','trial_levir_mci_')) for x in p.parts),'reserved P0 path')
            if p.is_absolute() and CODE in p.parents and not Path(value).is_absolute() and len(Path(value).parts)==1:
                check(not str(value).startswith('lsce_'),'LSCE reserved')
            else:
                check(not any(x.startswith(('CARD-a0-lsce-','lsce_')) for x in p.parts),'LSCE reserved')
def numbers(m):
    check(all(type(m[k]) in (int,float) and math.isfinite(m[k]) and m[k]>=0 for k in METRICS),'metrics')
    return {k:m[k] for k in METRICS}
def select(points):
    check(sorted(x['iter'] for x in points)==list(range(1000,10001,1000)),'ten VAL points')
    def key(x):
        m=numbers(x['metrics'])
        return sum(math.log(max(m[k],1e-12)/REFERENCE[k]) for k in METRICS)/5,-x['iter']
    best=max(points,key=key)
    return dict(best,score=key(best)[0])
def rank(rows):
    scores={(r['dataset'],r['arm'],int(r['seed'])):numbers(r['metrics']) for r in rows}
    check(len(rows)==24 and scores.keys()=={(d,a,s) for d in DATA for a in P0_ARMS for s in SEEDS},'ranking keys')
    result={}
    for ds in (*DATA,'combined'):
        table=[]
        for arm in P0_ARMS:
            def mean(k):
                return sum(sum(Decimal(str(scores[d,arm,s][k])) for s in SEEDS)/3 for d in (DATA if ds=='combined' else [ds]))/(2 if ds=='combined' else 1)
            c=mean('CIDEr')
            table.append(dict(arm=arm,raw=str(c),rounded=str(c.quantize(Decimal('.001'),rounding=ROUND_HALF_UP)),spice=str(mean('SPICE'))))
        table.sort(key=lambda v:(-Decimal(v['rounded']),-Decimal(v['spice']),P0_ARMS.index(v['arm'])))
        for i,v in enumerate(table):
            others=[x for x in table if x!=v and x['rounded']==v['rounded']]
            v['tie_break']='registration' if any(x['spice']==v['spice'] for x in others) else 'SPICE' if others else 'CIDEr'
            v['reversal']=any(Decimal(x['raw'])>Decimal(v['raw']) for x in table[i+1:])
        result[ds]=table
    return result

