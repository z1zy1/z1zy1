"""HP1 registration and revocable per-operation scope. No test flag in config."""
import contextlib,contextvars,csv,json,os
from pathlib import Path
from utils.lsce_protocol import CODE,rows,resolved,check,digest,plain
P='a0_lsce_hp_r2_v1'
active=contextvars.ContextVar('hp_scope',default=None)
def matrix(stage):
    out=[]
    for a in rows(stage):
        if a['arm']!='h':continue
        k='hp_'+stage+'_'+a['dataset']+'_'+a['seed']
        r=dict(a,protocol_id=P,matrix='HP1',arm='hp',position='local-kv-0.1',
               plan_order=str(len(out)+1),logical_key=k,trial_id=k if stage=='trial' else '',path='runs/'+k+'/{a}')
        del r['plan_row_sha256']
        out.append(dict(r,plan_row_sha256=digest(r)))
    with (CODE/'configs'/('hp_'+stage+'.csv')).open(newline='') as f:
        reader=csv.DictReader(f)
        check(reader.fieldnames==list(out[0]) and list(reader)==out,'HP matrix')
    return out

def config(row,run):
    check(row in matrix(row['stage']),'unregistered')
    from utils.hp_store import parse
    c=plain(parse((CODE/'configs/hp_registration.json').read_bytes())[row['dataset']+'_'+row['seed']])
    c.exp_dir=str(run.parent);c.exp_name=run.name
    c.train.lsce_stage=row['stage']
    c.train.eval_interval=c.train.save_interval=c.train.snapshot_interval=int(row['interval'])
    h,=[r for r in rows(row['stage']) if r['arm']=='h' and all(row[k]==r[k] for k in ('dataset','seed'))]
    expect=resolved(h,run)
    expect.update(experiment_group='HP1',description=P,tags=['HP1'])
    expect.train.update(protocol_id=P,lsce_arm='hp')
    check(digest(expect)==digest(c),'H whitelist')
    return c

def validate(c,phase):
    t=c.train
    r,=[r for r in matrix(t.lsce_stage) if r['dataset']==c.data.dataset and r['seed']==str(t.seed)]
    check((phase!='test' or t.lsce_stage=='formal') and digest(c)==digest(config(r,Path(c.exp_dir)/c.exp_name)),'HP config drift')
    return r

SPLITS={'cpu':('train','val'),'trial':('train','val'),'formal':('train','val'),
        'freeze':(),'admit':(),'predict':('test',),'timing':('val',)}

@contextlib.contextmanager
def scope(cfg,op,authorize,target=None,manifest=None):
    r=validate(cfg,'test' if op=='predict' else 'train')
    check(active.get() is None and op in SPLITS and (op=='cpu' or r['stage']==(op if op=='trial' else 'formal')),'operation')
    from utils.hp_site import Permit
    site=isinstance(authorize,Permit)
    if site:
        check(authorize.op==op and (op in ('cpu','freeze','timing') or authorize.key==('T' if op=='trial' else 'F')+r['plan_order']),'permit key')
    else:
        import torch
        check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available() and op in ('cpu','trial','formal') and
              manifest is None and target is None,'CPU synthetic only')
    authorize()
    import multiprocessing
    lease=dict(shared=multiprocessing.RawValue('b',1),site=site,cfg=digest(cfg),op=op,authorize=authorize,target=target,manifest=manifest,live=True,pid=os.getpid())
    token=active.set(lease)
    try:yield lease
    finally:
        lease['shared'].value=0
        lease['live']=False
        active.reset(token)

def guard(cfg,split=None,worker=False):
    a=active.get()
    check(a and a['live'] and a['shared'].value and a['cfg']==digest(cfg) and (split is None or split in SPLITS[a['op']]),'HP capability')
    if os.getpid()!=a['pid']:
        check(worker and os.getppid()==a['pid'],'HP child')
    a['authorize']()
    return a

def data_guard(cfg,split,manifest,target):
    a=guard(cfg,split)
    check(a['site'] and a['manifest'] is manifest and manifest is not None and a['target']==target,'HP input/target')
    return a

def initial(models,h,groups):
    det,sp,opt,_,actual=models
    reg=det.lsce_initial
    ds=reg['dataset']
    check(h['arm']=='h' and dict(h,arm='hp')==reg and groups==actual,'H initial/optimizer')
    n=sum(p.numel() for m in (det,sp) for p in m.parameters())
    extra=sum(p.numel() for p in det.semantic_cross_fusion.lsce_encoder.parameters())
    check((extra,n)==((115968,17450255) if ds=='second_cc' else (107520,17363759)),'model size')
    check(n==sum(p.numel() for g in opt.param_groups for p in g['params'] if p.requires_grad),'trainable')
    return extra,n
