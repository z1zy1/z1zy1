"""Fixed-budget trials and formal runs with consumed-batch receipts."""
import itertools,json
from utils.p0_engine import *
from utils.p0_ledger import bundle,verify_bundle
from utils.a0_p0_protocol import DATA,resolve,select
from utils.p0_init import verify_initial

def source():
    files={p.relative_to(CODE).as_posix():sha(path_ok(p)) for p in sorted(CODE.rglob('*'))
           if p.is_file() and '__pycache__' not in p.parts}
    return dict(files=files,version=digest(files))

def validate_source():
    check(CODE.parent==ROOT/'code' and source()['version'][:16]==CODE.name,'deployment')
    import sys
    for name,m in list(sys.modules.items()):
        if name.split('.')[0] in ('utils','models','datasets','scripts','configs') and getattr(m,'__file__',None):
            check(CODE in Path(m.__file__).resolve().parents,name)

def manifest(cpu,ds):
    p=path_ok(cpu/(ds+'.json'))
    rec=read(p.with_suffix('.receipt.json'))
    check(sha(p)==rec['sha256'] and rec['path']==str(p),'input receipt')
    m=read(p)
    check(m['audit_sha256']==sha(CODE/'scripts/p0_inputs.py') and
          m['cnn_transform_sha256']==sha(CODE/'utils/p0_data.py'),'input version')
    for v in m['artifacts'].values():check(sha(v['path'])==v['sha256'],v['path'])
    return m

def identifiers(m,split):
    return [x['sample_id'] for x in m['samples'] if x['split']==split]

def refargs(m,split,scorer):
    r=m['artifacts']['eval_anno_path']
    return identifiers(m,split),r['path'],r['sha256'],scorer

def seal(ident,m,initial,env):
    return dict(ident,input_sha=digest(m),initial_sha=digest(initial),environment_sha=digest(env),
                execution=source()['version'],scorer=digest(env['scorer']))

def snapshot_binding(lock,step):
    return digest([digest(lock),step])
def emit(run,stage,step,**values):
    item=dict(stage=stage,step=step,path=str(run),**resource(),**values)
    with (run/'resources.jsonl').open('a') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
    print(json.dumps(item),flush=True)

def validate(models,run,lock,m,valloader,words,step):
    tic=time.monotonic()
    folder=run/('step-%05d'%step)
    folder.mkdir()
    binding=snapshot_binding(lock,step)
    cfg=lock['config']
    det,sp=models[:2]
    info=checkpoint(models,cfg,step,folder/'model.pt',binding)
    emit(run,'saved',step)
    checkpoint_seconds=time.monotonic()-tic
    state=capture_rng_state()
    before=rng()
    rows,diagnostics,trace=evaluate(models,valloader,words,step,'cuda',diagnostics=True)
    check(trace['sizes'][-1]==(38 if m['dataset']=='second_cc' else 53) and
          set(diagnostics)==set(identifiers(m,'val')),'validation tail')
    meta=commit(folder/'diagnostics.json',diagnostics)
    commit(folder/'eval.json',trace)
    emit(run,'validated',step)
    val_seconds=time.monotonic()-tic-checkpoint_seconds
    scored=bundle(folder,digest(info),*refargs(m,'val',lock['scorer']),lambda:rows,score)
    score_seconds=time.monotonic()-tic-checkpoint_seconds-val_seconds
    if lock['stage']=='trial':
        reload_model(models,info,cfg,binding)
        emit(run,'reloaded',step)
    det.train();sp.train()
    restore_rng_state(state)
    check(rng()==before,'VAL changed RNG')
    point=dict(scored,iter=step,checkpoint=info,diagnostics=meta,
               timing=dict(save=checkpoint_seconds,val=val_seconds,score=score_seconds))
    commit(folder/'point.json',point)
    emit(run,'scored',step,timing=point['timing'])
    return point

def singleton(models,dataset,step):
    mode=backend(True)
    try:
        raw=[dataset.combine([dataset[0]])]
        result=evaluate(models,raw,dataset.get_idx_to_word(),step,'cuda',trace=True)[2]
        check(result['loss_ind_applicable'] is False and result['rng_before']==result['rng_after'],'singleton state')
        return dict(result,backend=mode,split='val')
    finally:backend(False)

def train(lock,m,expected):
    validate_source()
    check(lock['operation'] in ('trial','train') and not lock['fixture'],'operation')
    cfg=plain(lock['config']);run=path_ok(lock['train_path']);trial=lock['stage']=='trial'
    base=Path(lock['protocol_root'])
    check(not (base/'frozen.json').exists() and read(base/'runs.lock.json')['runs'][lock['logical_key']]==lock and
          digest(expected)==lock['initial_sha'] and digest(m)==lock['input_sha'] and
          digest(cfg)==lock['config_digest'],'run admission')
    check(not run.exists(),run)
    check(lock['execution']==source()['version'] and base.parent==ROOT/lock['stage'] and
          lock['allowed_splits']==['train','val'] and lock['schedule_total_updates']==10000,'admission')
    from utils.a0_p0_protocol import matrix
    row=matrix(lock['stage'],logical_key=lock['logical_key'])[0]
    canonical=resolve(ROOT,row,lock['operation'],lock['attempt_id'])
    check(all(lock[k]==v for k,v in canonical.items()),'noncanonical lock')
    run.mkdir(parents=True)
    start=time.monotonic()
    commit(run/'lock.json',lock)
    torch.cuda.reset_peak_memory_stats()
    emit(run,'start',0)
    check(lock['config']['train']['p0_arm']==expected['arm'],'arm')
    mode=backend(False)
    models=build(cfg,'cuda')
    det,sp,opt,sch,groups=models
    check(det.p0_initial==expected,'initial registration')
    commit(run/'initial.json',det.p0_initial)
    commit(run/'optimizer.json',groups)
    data,trainloader=loader(cfg,'train',m['samples'],['train','val'])
    val,valloader=loader(cfg,'val',m['samples'],['train','val'])
    check(data.get_vocab_size()==cfg.model.transformer_decoder.vocab_size and
          data.get_max_seq_length()==cfg.model.transformer_decoder.seq_length,'vocabulary')
    det.train();sp.train()
    batches=batches_forever(trainloader)
    verify_live(det,sp,expected)
    rolling=hashlib.sha256();boundaries={};points=[];tails=[]
    second=cfg.data.dataset=='second_cc'
    epoch=264 if second else 213
    check(len(trainloader)==epoch,'epoch')
    startup=time.monotonic()-start
    seen=set()
    with (run/'trajectory.jsonl').open('x') as log:
        for u in range(1,lock['updates']+1):
            batch,draws=next(batches)
            x=unpack(batch,det.p0_dataset,det.p0_arm.startswith('rn101'),'cuda')
            ids=x['image_id']
            check(len(ids)==((22 if second else 31) if u%epoch==0 else 32) and
                  not seen.intersection(ids),'consumption')
            seen.update(ids)
            if u%epoch==0:
                check(seen==set(identifiers(m,'train')),'epoch coverage')
                seen.clear();tails.append(u)
            sample=u in (1,501,lock['updates'])
            result=train_step(models,x,draws,u,probe=sample)
            if sample:
                commit(run/('updates-%d.json'%u),result.pop('probe'))
                commit(run/('bn-%d.json'%u),bn_state(det))
            common=result.pop('common')
            rolling.update(digest(common).encode())
            if u%epoch in (0,1) or u%1000 in (0,1,999) or u in (1,500,501,650,10000):
                boundaries[u]=common
            log.write(json.dumps(dict(result,step=u,rolling=rolling.hexdigest(),lr=common['lr']),allow_nan=False)+'\n')
            if u%100==0 or u==1:
                log.flush();emit(run,'update',u,elapsed=time.monotonic()-start)
            if u%cfg.train.snapshot_interval==0:
                def validation():
                    points.append(validate(models,run,lock,m,valloader,val.get_idx_to_word(),u))
                if trial:
                    raw,draws=next(batches)
                    next_x=unpack(raw,det.p0_dataset,det.p0_arm.startswith('rn101'),'cuda')
                    proof=restored_probe(models,next_x,draws,u,validation,run)
                    commit(run/'post_val_probe.json',proof)
                    reload_model(models,points[0]['checkpoint'],cfg,snapshot_binding(lock,u))
                    commit(run/'singleton_probe.json',singleton(models,val,u))
                else:validation()
    check(len(points)==(1 if trial else 10),'points')
    commit(run/'boundaries.json',boundaries)
    result=dict(steps=u,lock=digest(lock),rolling=rolling.hexdigest(),tails=tails,points=points,
                backend=mode,startup=startup,elapsed=time.monotonic()-start,
                trajectory=sha(run/'trajectory.jsonl'),boundaries=sha(run/'boundaries.json'))
    commit(run/'complete.json',result)
    emit(run,'complete',u,elapsed=result['elapsed'])
    return result

def verify_run(lock,m,initial,strict=True):
    run=path_ok(lock['train_path'])
    trial=lock['stage']=='trial'
    check(read(run/'lock.json')==lock and digest(m)==lock['input_sha'] and digest(initial)==lock['initial_sha']
          and read(run/'initial.json')==initial,'run binding')
    result=read(run/'complete.json')
    check(result['steps']==lock['updates'] and result['lock']==digest(lock) and
          result['trajectory']==sha(run/'trajectory.jsonl') and result['boundaries']==sha(run/'boundaries.json'),'trajectory')
    with (run/'trajectory.jsonl').open() as f:
        records=[json.loads(line) for line in f]
    check([r['step'] for r in records]==list(range(1,lock['updates']+1)) and records[-1]['rolling']==result['rolling']
          and all(math.isfinite(x) for r in records for x in r['loss']),'training history')
    if trial:
        check(result['tails']==([264,528] if m['dataset']=='second_cc' else [213,426,639]),'tails')
        probe=read(run/'post_val_probe.json')
        check(probe['control']==probe['post_val'] and sha(run/'pre_val.pt')==probe['before']
              and read(run/'singleton_probe.json')['loss_ind_applicable'] is False,'trial probes')
    for u in (1,501,lock['updates']):
        check(read(run/('updates-%d.json'%u)),'update probe')
    points=result['points']
    check([p['iter'] for p in points]==([650] if trial else list(range(1000,10001,1000))),'grid')
    best=points[0] if trial else select(points)
    if strict:models=build(plain(lock['config']),'cpu')
    for p in points:
        u=p['iter'];folder=path_ok(run/('step-%05d'%u));info=p['checkpoint']
        check(p==read(folder/'point.json') and p['diagnostics']==sha(folder/'diagnostics.json') and
              info==read(folder/'model.metadata.json') and info['path']==str(folder/'model.pt') and
              info['step']==u and info['binding']==snapshot_binding(lock,u) and
              info['sha256']==sha(folder/'model.pt'),'point artifacts')
        verify_bundle(p,folder,digest(info),*refargs(m,'val',lock['scorer']))
        if strict:
            reload_model(models,info,lock['config'],snapshot_binding(lock,u))
    return result,best

