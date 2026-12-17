from utils.lsce_engine import (time,torch,os,hashlib,np,math,backend,build,unpack,batches_forever,finite,
    check_optimizer,training_hash,strict_load,batch_digest,common_draws,rng,forward,update_probe,
    tensor_sha,Tracker,named,verify_live,loader,score,capture_rng_state,restore_rng_state,checkpoint,evaluate)
from utils.lsce_ledger import (binding,commit,sha,check,digest,path_ok,plain,load_bytes,deserialize)
from utils.lsce_data import probe_singleton
from utils.p0_runs import identifiers,refargs
from utils.hp_audit import old_run,compare,stream,finite_step,technical,alignment,read
from utils.hp_protocol import initial,guard
from pathlib import Path
import gzip,json,shutil,subprocess
def resource(root):
    fs=os.statvfs(str(root))
    mem=lambda p:Path('/sys/fs/cgroup/'+p).read_text().strip() if Path('/sys/fs/cgroup/'+p).exists() else None
    return dict(time=time.time(),free=fs.f_bavail*fs.f_frsize,inodes=fs.f_favail,shm=shutil.disk_usage('/dev/shm').free,
        allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
        memory=mem('memory.current'),peak=mem('memory.peak'),
        tmp_free=shutil.disk_usage('/tmp').free,load=os.getloadavg(),
        cpu=mem('cpu.stat'),worker_memory=mem('memory.stat'),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,temperature.gpu,utilization.gpu,clocks.sm',
                                     '--format=csv,noheader,nounits'],text=True).strip())

def train_step(models,batch,draws,u,tracker,probe=False,trace=False):
    det,sp,opt,sch=models[:4]
    start=time.monotonic()
    ids=list(batch['image_id'])
    lr=opt.param_groups[0]['lr']
    expected=2e-4*(u/500 if u<=500 else .05+.95*(.5*(1+math.cos(math.pi*((u-501)/9499)))))
    check(lr==expected and len(ids)>=2 and len(draws)==len(ids),('LR or batch',u,lr,expected))
    common=dict(step=u,ids=ids,draws=common_draws(draws),tensors=digest([r['sample_sha'] for r,_,_ in draws]),rng=rng(),lr=lr)
    opt.zero_grad()
    z,con,ind=forward(det,batch,u-1)
    logits=[]
    if trace:hook=sp.logit.register_forward_hook(lambda m,x,y:logits.append(tensor_sha(y)))
    loss,_,_=sp._forward(z,batch['caption_tokens'].squeeze(1),batch['caption_mask'].squeeze(1).float(),
                         labels_with_ignore=batch['labels_with_ignore'].squeeze(1))
    total=loss+.001*con+.001*ind
    finite(total,loss,con,ind)
    total.backward()
    params=named(det,sp)
    finite(*(p.grad for p in params.values()))
    report=dict(common=common,loss=[x.item() for x in (total,loss,con,ind)],temp=[x.item() for x in det.lsce_temp])
    if trace:
        hook.remove()
        f=det.semantic_cross_fusion
        report['gradients']={k:tensor_sha(p.grad) if p.grad is not None else None for k,p in params.items()}
        report['features']=[tensor_sha(t) for t in (f.lsce_q,f.lsce_area,f.lsce_delta,f.last_reliability_gate,f.lsce_z)]
        report['logits']=logits
        check(logits,'speaker trace')
    track=tracker.before(opt,u)
    probe_start=time.monotonic()
    if probe:post=update_probe(det,sp,opt)
    probe_seconds=time.monotonic()-probe_start
    opt.step()
    report['updates']=track()
    finite_step(models,u)
    sch.step()
    check(sch.last_epoch==u and all(math.isfinite(x) for x in sch.get_last_lr()),'scheduler')
    if trace:report['state']=training_hash(models)
    probe_start=time.monotonic()
    if probe:report['probe']=post()
    if probe:report['probe_seconds']=probe_seconds+time.monotonic()-probe_start
    finite(*params.values(),*det.buffers())
    common['rng_after']=rng()

    return report

def emit(run,stage,step,**values):
    item=dict(stage=stage,step=step,path=str(run),**resource(run),**values)
    with (run/'resources.jsonl').open('a') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
    print(stage,step,item['time'],item['free'],item['allocated'],values,flush=True)
def generator(data):return tensor_sha(data.generator.get_state())
def val_score(folder,checkpoint_id,ids,ref,reference,scorer,rows,grade):
    # HP inventories disallow aliases, including LSCE's .ready -> .json hard link.
    from utils.hp_freeze import validate_result
    from utils.hp_store import put,encode,safe
    check(sha(ref)==reference and [x['image_id'] for x in rows]==ids and len(ids)==len(set(ids)),'VAL inputs')
    pred=safe(folder,'prediction.json')
    target=safe(folder,'score.json')
    head=dict(binding=checkpoint_id,ids=digest(ids),reference_sha256=reference,scorer=scorer)
    check(not pred.exists() and not target.exists(),'VAL duplicate')
    put(pred,encode(rows))
    head.update(prediction_sha256=sha(pred))
    put(safe(folder,'score.request.json'),encode(head))
    result=grade(ref,pred,ids,scorer)
    check(sha(pred)==digest(rows) and sha(ref)==reference,'VAL input changed')
    validate_result(result,dict(reference=reference,scorer=scorer,ids=ids),head['prediction_sha256'])
    result.update(binding=checkpoint_id,ids=head['ids'])
    put(target,encode(result))
    return dict(head,prediction=str(pred),score_path=str(target),score_sha256=sha(target),metrics=result['metrics'])

def validate(models,run,req,m,valloader,words,step):
    tic=time.monotonic()
    folder=run/('step-%05d'%step)
    cfg=req['config']
    guard(cfg,'val')
    folder.mkdir()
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
    guard(cfg,'val')
    scored=val_score(folder,digest(info),*refargs(m,'val',req['scorer']),rows,score)
    guard(cfg,'val')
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
    events=['fetch'];branches=[]
    for use_val in (False,True):
        check(sha(state)==h,'recovery bytes')
        obj=torch.load(state,map_location='cpu')
        check(obj['binding']==binding(req,650) and obj['groups']==groups and
            tensor_sha(obj['loader'])==after[1] and list(obj['batch'][15])==obj['ids'],'probe binding')
        events.append('restore-B' if use_val else 'restore-A')
        strict_load(det,sp,obj['det'],obj['sp'])
        opt.load_state_dict(obj['opt']);sch.load_state_dict(obj['sch'])
        check(training_hash(models)==original and det.temp.item()==obj['temp'],'restored training state')
        x=unpack(obj['batch'],det.lsce_dataset,obj['draws'],device)
        check(batch_digest(obj['batch'])==batch_digest(x) and
            digest([batch_digest(x),common_draws(obj['draws']),list(x['image_id'])])==batch_id,'restored batch')
        restore_rng_state(obj['rng']);det.train();sp.train()
        pre=training_hash(models,True)
        temp=det.temp.detach().clone()
        for mod in (det,sp):mod.zero_grad()
        def signature():
            return [(m.training,len(m._forward_hooks),len(m._forward_pre_hooks)) for model in (det,sp) for m in model.modules()]
        flags=signature()
        if use_val:
            from unittest.mock import patch
            def forbidden(*args,**kwargs):raise ValueError('B reload')
            with patch.object(det,'load_state_dict',forbidden),patch.object(sp,'load_state_dict',forbidden),patch.object(opt,'load_state_dict',forbidden),patch.object(sch,'load_state_dict',forbidden):
                point=validate_fn()
                check(point['iter']==650 and point['score_sha256'],'B validation')
                events.extend(['VAL','score'])
        check(signature()==flags and all(p.grad is None or not p.grad.any() for model in (det,sp) for p in model.parameters()),'mode/grad/hooks')
        check(training_hash(models,True)==pre and after==[rng(),generator(trainloader)],'VAL state drift')
        check(torch.equal(det.temp,temp.clamp(.001,.5) if use_val else temp),'VAL temp')
        report=train_step(models,x,obj['draws'],651,Tracker(det),trace=True)
        events.append('update-B' if use_val else 'update-A')
        t=report.pop('temp')
        check(t[1]==temp.clamp(.001,.5).item(),'temperature projection')
        branches.append(dict(temp=t,report=report))
        del obj,x
    check(branches[0]['report']==branches[1]['report'],'651 divergence')
    return dict(events=events,before=h,states=original,branches=branches,batch=batch_id,fetch=[before,after])
def reload_selected(models,req,p):
    cfg=plain(req['config'])
    raw=load_bytes(p['checkpoint'],Path(req['train_path']),p['iter'],binding(req,p['iter']),cfg)
    deserialize(raw,p['checkpoint'],cfg,models)
def train(req,m,expected,old):
    check(guard(req['config'],'train')['site'],'site required')
    hist=old_run(old,req['row'])
    original=stream(hist,read(hist/'lock.json'))
    check(digest(expected)==req['initial_sha'],'initial source')
    run=path_ok(req['train_path']);run.mkdir(parents=True)
    cfg=req['config'];trial=req['stage']=='trial'
    start=time.monotonic()
    commit(run/'lock.json',req)
    torch.cuda.reset_peak_memory_stats()
    emit(run,'start',0,baseline=torch.cuda.memory_allocated(),reserved_base=torch.cuda.memory_reserved())
    mode=backend(False)
    models=build(cfg,'cuda')
    det,sp,opt,sch,groups=models
    initial(models,read(hist/'initial.json'),read(hist/'optimizer.json'))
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
    stable=longest=0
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
            if 501<=u<=650:
                stable+=1
                longest=max(longest,stable)
            if result['updates']['stats']['out.weight'][2] and first is None:first=u
            if sample:commit(run/('updates-%d.json'%u),result.pop('probe'))
            common=result.pop('common')
            common.update(loader_before=gen,loader_after=generator(trainloader))
            compare(next(original),common,(req['logical_key'],u))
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
                    ref=read(hist/('step-%05d'%u)/'point.json')
                    check(points[-1]['validation_stream']==ref['validation_stream'],'H VAL')
                    return points[-1]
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
    support=np.array(m['stats']['train']['support_h' if req['row']['arm']=='hp' else 'support_l']).reshape(4,-1)
    seen=np.array(detail['support']['columns']).reshape(4,-1)>0
    check(not (seen & (support==0)).any() and np.array_equal(seen.any(1),support.any(1)),'support audit')
    commit(run/'support.json',dict(all_train=support.tolist(),consumed=seen.tolist()))
    check(next(original,None) is None and longest>=100,'H length/stability')
    result=dict(stable=longest,steps=u,lock=digest(req),rolling=rolling.hexdigest(),tails=tails,points=points,
                backend=mode,startup=startup,coverage=coverage,elapsed=time.monotonic()-start,
                trajectory=sha(run/'trajectory.jsonl.gz'),boundaries=sha(run/'boundaries.json'))
    emit(run,'complete',u,elapsed=result['elapsed'])
    commit(run/'complete.json',result)
    guard(cfg,'train')
    commit(run/'alignment.json',alignment(run,old,req['row']))
    technical(run,req)
    return result
