"""A complete attempt; no training cursor recovery."""
import gzip,json,gc
from utils.lsce_engine import *
from utils.lsce_ledger import *
from utils.lsce_init import verify_initial
from utils.lsce_data import probe_singleton
from utils.p0_runs import identifiers,refargs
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
    path=path_ok(cpu/(ds+'.json'))
    m=hashed(path,read(path.with_suffix('.receipt.json'))['sha256'])
    check(m['audit_sha256']==sha(CODE/'scripts/lsce_inputs.py') and m['transform_sha256']==sha(CODE/'utils/lsce_data.py'),'input version')
    for v in m['artifacts'].values():check(sha(v['path'])==v['sha256'],v['path'])
    return m
def emit(run,stage,step,**values):
    item=dict(stage=stage,step=step,path=str(run),**resource(),**values)
    with (run/'resources.jsonl').open('a') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
    print(stage,step,item['time'],item['free'],item['allocated'],values,flush=True)
def generator(data):return tensor_sha(data.generator.get_state())
def validate(models,run,req,m,valloader,words,step):
    tic=time.monotonic()
    folder=run/('step-%05d'%step)
    folder.mkdir()
    cfg=req['config']
    det,sp=models[:2]
    info=checkpoint(models,cfg,step,folder/'model.pt',binding(req,step))
    emit(run,'saved',step)
    checkpoint_seconds=time.monotonic()-tic
    state=capture_rng_state()
    before=rng()
    gen=generator(valloader)
    rows,diagnostics,trace=evaluate(models,valloader,words,step,'cuda',diagnostics=True)
    trace.update(generator_before=gen,generator_after=generator(valloader))
    check(trace['sizes'][-1]==(38 if m['dataset']=='second_cc' else 53) and
          set(diagnostics)==set(identifiers(m,'val')),'validation tail')
    meta=commit(folder/'diagnostics.json',diagnostics)
    et=commit(folder/'eval.json',trace)
    emit(run,'validated',step)
    val_seconds=time.monotonic()-tic-checkpoint_seconds
    scored=bundle(folder,digest(info),*refargs(m,'val',req['scorer']),lambda:rows,score)
    score_seconds=time.monotonic()-tic-checkpoint_seconds-val_seconds
    det.train();sp.train()
    restore_rng_state(state)
    check(rng()==before,'VAL changed RNG')
    point=dict(scored,iter=step,checkpoint=info,diagnostics=meta,evaluation=et,
               point_id=digest(binding(req,step)),validation_stream=digest([gen,generator(valloader),trace['consumption'],before,rng()]),
               timing=dict(save=checkpoint_seconds,val=val_seconds,score=score_seconds))
    commit(folder/'point.json',point)
    emit(run,'scored',step,timing=point['timing'])
    return point
def restored_probe(models,batches,trainloader,req,validate_fn,run,device='cuda'):
    det,sp,opt,sch,groups=models
    before=[rng(),generator(trainloader)]
    raw,draws=next(batches)
    after=[rng(),generator(trainloader)]
    state=run/'pre_val.pt'
    batch_id=digest([batch_digest(raw),common_draws(draws),list(raw[15])])
    with state.open('xb') as f:
        torch.save(dict(det=det.state_dict(),sp=sp.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),
                    rng=capture_rng_state(),ids=list(raw[15]),draws=draws,batch=raw,groups=groups,
                    binding=binding(req,650),loader=trainloader.generator.get_state(),temp=det.temp.item()),f)
        f.flush();os.fsync(f.fileno())
    state.chmod(0o444)
    h=sha(state);original=training_hash(models)
    del raw,draws
    branches=[]
    for use_val in (False,True):
        check(sha(state)==h,'recovery bytes')
        obj=torch.load(state,map_location='cpu')
        check(obj['binding']==binding(req,650) and obj['groups']==groups and
            tensor_sha(obj['loader'])==after[1] and list(obj['batch'][15])==obj['ids'],'probe binding')
        strict_load(det,sp,obj['det'],obj['sp'])
        opt.load_state_dict(obj['opt']);sch.load_state_dict(obj['sch'])
        check(training_hash(models)==original and det.temp.item()==obj['temp'],'restored training state')
        x=unpack(obj['batch'],det.lsce_dataset,obj['draws'],device)
        check(batch_digest(obj['batch'])==batch_digest(x) and
            digest([batch_digest(x),common_draws(obj['draws']),list(x['image_id'])])==batch_id,'restored batch')
        restore_rng_state(obj['rng']);det.train();sp.train()
        pre=training_hash(models,True)
        temp=det.temp.detach().clone()
        if use_val:validate_fn()
        check(training_hash(models,True)==pre and after==[rng(),generator(trainloader)],'VAL state drift')
        check(torch.equal(det.temp,temp.clamp(.001,.5) if use_val else temp),'VAL temp')
        report=train_step(models,x,obj['draws'],651,Tracker(det),trace=True)
        t=report.pop('temp')
        check(t[1]==temp.clamp(.001,.5).item(),'temperature projection')
        branches.append(dict(temp=t,report=report))
        del obj,x
    check(branches[0]['report']==branches[1]['report'],'651 divergence')
    return dict(before=h,states=original,branches=branches,batch=batch_id,fetch=[before,after])
def reload_selected(models,req,p):
    cfg=plain(req['config'])
    raw=load_bytes(p['checkpoint'],Path(req['train_path']),p['iter'],binding(req,p['iter']),cfg)
    deserialize(raw,p['checkpoint'],cfg,models)
def train(ledger,req,m,expected):
    validate_source()
    k=req['logical_key'];i=int(req['attempt'][1:])
    check(not ledger.fixture and ledger.plan['execution']==source()['version'] and
        ledger.plan['cpu']==sha(ROOT/'cpu'/CODE.name/'PASS.json') and ledger.plan['references']==sha(ROOT/'audit'/CODE.name/'references.lock.json') and
        (ledger.stage=='trial' or ledger.plan['trial']==sha(ROOT/'audit'/CODE.name/'trial-admit.json')),'training authorization')
    check(not ledger.fixture and req==ledger.request(k,i) and sha(ledger.attempt(k,i)/'request.json')==digest(req)
          and sha(ledger.base/'plan.lock.json')==req['plan_sha256'] and not ledger.accepted(k).exists()
          and not (ledger.attempt(k,i)/'terminal.json').exists() and not (ledger.base/'success.index.json').exists()
          and ledger.plan['inputs'][m['dataset']]==digest(m) and digest(expected)==req['initial_sha'],'admission')
    run=path_ok(req['train_path']);run.mkdir(parents=True)
    cfg=req['config'];trial=req['stage']=='trial'
    start=time.monotonic()
    commit(run/'lock.json',req)
    torch.cuda.reset_peak_memory_stats()
    emit(run,'start',0,baseline=torch.cuda.memory_allocated(),reserved_base=torch.cuda.memory_reserved())
    mode=backend(False)
    models=build(cfg,'cuda')
    det,sp,opt,sch,groups=models
    check(det.lsce_initial==expected,'initial registration')
    commit(run/'initial.json',expected)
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
    seen=set();tracker=Tracker(det);first=None
    with gzip.open(run/'trajectory.jsonl.gz','xt',compresslevel=1) as log:
        for u in range(1,req['updates']+1):
            tic=time.monotonic()
            gen=generator(trainloader)
            batch,draws=next(batches)
            got=time.monotonic()
            x=unpack(batch,det.lsce_dataset,draws,'cuda')
            torch.cuda.synchronize();sent=time.monotonic()
            ids=x['image_id']
            check(len(ids)==((22 if second else 31) if u%epoch==0 else 32) and
                  not seen.intersection(ids),'consumption')
            seen.update(ids)
            if u%epoch==0:
                check(seen==set(identifiers(m,'train')),'epoch coverage')
                seen.clear();tails.append(u)
            sample=u in (1,501,req['updates']) or first is None or u==first+1
            result=train_step(models,x,draws,u,tracker,probe=sample)
            if result['updates']['stats']['out.weight'][2] and first is None:first=u
            if sample:commit(run/('updates-%d.json'%u),result.pop('probe'))
            common=result.pop('common')
            common.update(loader_before=gen,loader_after=generator(trainloader))
            rolling.update(digest(common).encode())
            if u%epoch in (0,1) or u%1000 in (0,1,999) or u in (1,500,501,650,10000) or sample:
                boundaries[u]=common
            result.update(wait=got-tic,transfer_and_checks=sent-got,elapsed=time.monotonic()-tic,
                worker=[r.get('timing') for r,s,j in draws])
            log.write(json.dumps(dict(result,step=u,rolling=rolling.hexdigest(),common=common,request=digest(req)),
                       separators=(',',':'),allow_nan=False)+'\n')
            if u%100==0 or u==1:
                log.flush();emit(run,'update',u,elapsed=time.monotonic()-start)
            if u%cfg.train.snapshot_interval==0:
                def validation():
                    points.append(validate(models,run,req,m,valloader,val.get_idx_to_word(),u))
                if trial:
                    proof=restored_probe(models,batches,trainloader,req,validation,run)
                    commit(run/'post_val_probe.json',proof)
                    isolated=build(cfg,'cuda')
                    reload_selected(isolated,req,points[0])
                    tic_single=time.monotonic()
                    single=probe_singleton(isolated,val,u,'cuda')
                    commit(run/'singleton_probe.json',dict(single,wall_seconds=time.monotonic()-tic_single))
                else:validation()
    check(len(points)==(1 if trial else 10),'points')
    check(u==req['updates'],'training length')
    commit(run/'boundaries.json',boundaries)
    coverage=commit(run/'coverage.json',tracker.finish())
    detail=read(run/'coverage.json')
    support=np.array(m['stats']['train']['support_h' if req['row']['arm']=='h' else 'support_l']).reshape(4,-1)
    if req['row']['arm']=='l1':support[1:]=0
    seen=np.array(detail['support']['columns']).reshape(4,-1)>0
    check(not (seen & (support==0)).any() and np.array_equal(seen.any(1),support.any(1)),'support audit')
    commit(run/'support.json',dict(all_train=support.tolist(),consumed=seen.tolist()))
    result=dict(steps=u,lock=digest(req),rolling=rolling.hexdigest(),tails=tails,points=points,
                backend=mode,startup=startup,coverage=coverage,elapsed=time.monotonic()-start,
                trajectory=sha(run/'trajectory.jsonl.gz'),boundaries=sha(run/'boundaries.json'))
    emit(run,'complete',u,elapsed=result['elapsed'])
    commit(run/'complete.json',result)
    return result
def inspect(req,m):
    run=path_ok(req['train_path'])
    trial=req['stage']=='trial'
    check(sha(run/'lock.json')==digest(req) and sha(run/'initial.json')==req['initial_sha'],'run binding')
    result=read(run/'complete.json')
    check(result['steps']==req['updates'] and result['lock']==digest(req) and
          result['trajectory']==sha(run/'trajectory.jsonl.gz') and result['boundaries']==sha(run/'boundaries.json')
          and result['coverage']==sha(run/'coverage.json'),'trajectory')
    rolling=hashlib.sha256()
    with gzip.open(run/'trajectory.jsonl.gz','rt') as f:
        for u,line in enumerate(f,1):
            x=json.loads(line)
            rolling.update(digest(x['common']).encode())
            check(x['step']==u==x['common']['step'] and rolling.hexdigest()==x['rolling']
                and all(math.isfinite(v) for v in x['loss']) and x['request']==result['lock'],u)
    check(u==req['updates'] and result['rolling']==rolling.hexdigest(),'total')
    if trial:
        check(result['tails']==([264,528] if m['dataset']=='second_cc' else [213,426,639]),'tails')
        probe=read(run/'post_val_probe.json')
        check(probe['branches'][0]['report']==probe['branches'][1]['report'] and sha(run/'pre_val.pt')==probe['before']
              and read(run/'singleton_probe.json'),'trial probes')
    for u in (1,501,req['updates']):
        check(read(run/('updates-%d.json'%u)),'update probe')
    points=result['points']
    check([p['iter'] for p in points]==([650] if trial else list(range(1000,10001,1000))),'grid')
    for p in points:
        u=p['iter'];folder=path_ok(run/('step-%05d'%u));info=p['checkpoint']
        check(p==read(folder/'point.json') and p['diagnostics']==sha(folder/'diagnostics.json') and
              p['evaluation']==sha(folder/'eval.json') and p['point_id']==digest(binding(req,u)),'point artifacts')
        load_bytes(info,run,u,binding(req,u),req['config'])
        check_bundle(folder,p,digest(info),*refargs(m,'val',req['scorer']))
    return result


