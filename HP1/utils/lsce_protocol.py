"""Canonical H123 scientific rows. Output paths are derived by the ledger."""
from utils.a0_p0_protocol import (CODE, DATA, SEEDS, METRICS, REFERENCE, check, read,
    digest, sha, plain, path_ok, commit, numbers, legacy_key, REG)
from pathlib import Path
import csv,json,math
from decimal import Decimal,ROUND_HALF_UP
ROOT=Path('/root/autodl-tmp/CARD-a0-lsce-20261216-v21-2226')
P0=Path('/root/autodl-tmp/CARD-a0-p0-rn101-pos-20261215')
PROTOCOL='a0_lsce_20261216_v2_1'
ARMS=('h','l1','l2','l3')
REGFILE=CODE/'configs/lsce_registration.json'
def templates():
    p=CODE/'configs/a0_p0_registration.json'
    check(sha(p)==REG,p)
    out={}
    for k,v in read(p).items():
        t=v['train']
        check(t.pop('a0_grid_group')=='11' and t['protocol_id']=='a0_semantic_grid_20261214',k)
        ds=v['data']['dataset']
        t.update(protocol_id=PROTOCOL,max_iter=10000,total_steps=10000)
        v['model']['num_semantic_classes']=8
        n,l=(956,23) if ds=='second_cc' else (860,41)
        v['model']['transformer_decoder'].update(vocab_size=n,seq_length=l)
        for field in ('exp_dir','exp_name'):v.pop(field)
        v.update(experiment_group='H123',description=PROTOCOL,tags=['H123'])
        out[ds+'_'+str(t['seed'])]=v
    check(len(out)==6,'six templates')
    return out
def rows(stage):
    check(stage in ('formal','trial'),stage)
    trial=stage=='trial'
    result=[]
    for d,ds in enumerate(DATA):
        for i,s in enumerate(SEEDS[:1] if trial else SEEDS):
            j=(i+3*d)%4
            for a in (ARMS[::-1] if trial else ARMS[j:]+ARMS[:j]):
                k='lsce_%s_%s_%s_%d'%(stage,ds,a,s)
                r=dict(protocol_id=PROTOCOL,matrix='H123',plan_order=str(len(result)+1),stage=stage,
                    dataset=ds,seed=str(s),arm=a,logical_key=k,trial_id=k if trial else '',
                    updates='650' if trial else '10000',interval='650' if trial else '1000',
                    allowed='train,val' if trial else 'train,val;test-after-freeze',data_version='a03+lsce-20-v2',
                    K='36' if not d else '3',grid='floor256-14-28-TL-TR-BL-BR',classes='SECOND6x6' if not d else 'MCI3',
                    representation={'h':'2cq/N+','l1':'p000','l2':'pxyxy','l3':'pxyxy'}[a],
                    mapping='F/2-ordered-f64-to-f32' if a=='h' else 'identity',stem='cpu-f32-xavier-seed+7001',
                    initialization='a03+7000:7003',kernel='3x3x2',width='64',position='local-kv-0.1' if a=='l3' else 'off',
                    gate='area-original',draw='all-slots-v2.1',path=k+'/{a}' if trial else 'runs/'+k+'/{a}')
                result.append(dict(r,plan_row_sha256=digest(r)))
    return result
def matrix(stage,**filters):
    expected=rows(stage)
    with (CODE/'configs'/('lsce_'+stage+'.csv')).open(encoding='utf8',newline='') as f:
        check(list(csv.DictReader(f))==expected,'registration CSV drift')
    check(digest(read(REGFILE))==digest(templates()),'template drift')
    result=[r for r in expected if all(v is None or r[k]==str(v) for k,v in filters.items())]
    check(result,'no registered row')
    return result
def resolved(r,run):
    c=plain(read(REGFILE)[r['dataset']+'_'+r['seed']])
    c.exp_dir=str(run.parent);c.exp_name=run.name
    c.train.update(lsce_stage=r['stage'],lsce_arm=r['arm'])
    c.train.snapshot_interval=c.train.eval_interval=c.train.save_interval=int(r['interval'])
    return c
def validate(cfg,phase):
    t=cfg.train
    if getattr(t,'protocol_id','')!=PROTOCOL:
        check(not any(k.startswith('lsce_') for k in t),'LSCE identity missing')
        return
    check(phase!='test' or t.lsce_stage=='formal','trial test')
    r,=matrix(t.lsce_stage,dataset=cfg.data.dataset,seed=t.seed,arm=t.lsce_arm)
    check(digest(cfg)==digest(resolved(r,Path(cfg.exp_dir)/cfg.exp_name)),'LSCE configuration drift')
def config(r,run,op='train'):
    check(r==matrix(r['stage'],logical_key=r['logical_key'])[0],'row mismatch')
    c=resolved(r,Path(run))
    from utils.config_validation import validate_resolved_config
    validate_resolved_config(c,phase='test' if op=='test' else 'train')
    return c
def select(points):
    check([p['iter'] for p in points]==list(range(1000,10001,1000)),'ten points')
    def utility(p):
        m=numbers(p['metrics'])
        return sum(math.log(max(m[k],1e-12)/REFERENCE[k]) for k in METRICS)/5
    p=max(points,key=utility)
    return dict(selected_point_id=p['point_id'],point_sha256=digest(p),selection_utility=utility(p))


def rank(rows):
    scores={(r['dataset'],r['arm'],int(r['seed'])):numbers(r['metrics']) for r in rows}
    check(len(rows)==24 and scores.keys()=={(d,a,s) for d in DATA for a in ARMS for s in SEEDS},'ranking keys')
    result={}
    for ds in (*DATA,'combined'):
        table=[]
        for arm in ARMS:
            def mean(k):
                return sum(sum(Decimal(str(scores[d,arm,s][k])) for s in SEEDS)/3 for d in (DATA if ds=='combined' else [ds]))/(2 if ds=='combined' else 1)
            c=mean('CIDEr')
            table.append(dict(arm=arm,raw=str(c),rounded=str(c.quantize(Decimal('.001'),rounding=ROUND_HALF_UP)),spice=str(mean('SPICE'))))
        table.sort(key=lambda v:(-Decimal(v['rounded']),-Decimal(v['spice']),ARMS.index(v['arm'])))
        for i,v in enumerate(table):
            others=[x for x in table if x!=v and x['rounded']==v['rounded']]
            v['tie_break']='registration' if any(x['spice']==v['spice'] for x in others) else 'SPICE' if others else 'CIDEr'
            v['reversal']=any(Decimal(x['raw'])>Decimal(v['raw']) for x in table[i+1:])
        result[ds]=table
    return result

