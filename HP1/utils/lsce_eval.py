"""Sealed test requests, authorized latency only, deterministic derived tables."""
from utils.lsce_runs import *
from utils.lsce_report import summary

def guard(controller,ledger,audit):
    from utils.rsaca_supplement import scorer_identity
    validate_source()
    check(not ledger.fixture and ledger.stage=='formal' and ledger.base==ROOT/'formal'/CODE.name and
        audit==ROOT/'audit'/CODE.name and ledger.plan['execution']==source()['version'] and
        sha(audit/'references.lock.json')==ledger.plan['references'] and
        digest(scorer_identity())==ledger.plan['scorer'] and digest(controller.env)==ledger.plan['environment']
        and sha(audit/'environment.json')==ledger.plan['environment'] and
        ledger.plan['trial']==sha(audit/'trial-admit.json') and
        sha(ROOT/'cpu'/CODE.name/'PASS.json')==ledger.plan['cpu'],'device context')
    return read(path_ok(audit/'external.json'))
def test_one(controller,ledger,audit,k):
    receipt=guard(controller,ledger,audit)
    req,p,target=ledger.external(k,receipt)
    cfg=req['config']
    r=req['row']
    ds=r['dataset']
    check(cfg==config(r,Path(req['train_path']),'test'),'resolved TEST')
    m=controller.m[ds]
    check(digest(m)==ledger.plan['inputs'][ds],'test manifest')
    ids,ref,rh,scorer=refargs(m,'test',req['scorer'])
    check((len(ids),m['stats']['test']['references'])==((1227,6121) if ds=='second_cc' else (1929,9645)) and sha(ref)==rh,'coverage')
    info=p['checkpoint']
    request=dict(receipt=receipt,attempt=req['attempt'],key=k,point=digest(p),model=info['sha256'],scorer=scorer,
        ids=digest(ids),reference=rh,target=str(target),admission='bytes+strict-v2.1')
    if target.exists() and any(target.iterdir()):
        check(read(path_ok(target/'request.json'))==request,'unbound target')
    has_pred=any((target/('prediction.'+x)).exists() for x in ('ready','json','intent.json'))
    if not has_pred:
        check(not any(target.glob('score.*')),'orphan score')
        raw=load_bytes(info,Path(req['train_path']),p['iter'],binding(req,p['iter']),cfg)
        backend(True)
        models=build(cfg,'cuda')
        check(digest(models[0].lsce_initial)==req['initial_sha'],'initial')
        deserialize(raw,info,cfg,models)
        del raw
        put(target/'request.json',request)
    def generate():
        check(not has_pred and read(target/'request.json')==request,'request')
        archive=path_ok(ROOT/'evidence'/CODE.name/'test-inputs')
        archive.mkdir(parents=True,exist_ok=True)
        token=TEST.set(digest(cfg))
        try:
            data,batches=loader(cfg,'test',m['samples'],['test'],archive)
            outputs,_,trace=evaluate(models,batches,data.get_idx_to_word(),p['iter'],'cuda')
            check(trace['sizes']==[1]*len(ids) and not trace['loss_ind_applicable'],'HSIC')
            commit(target/('evaluation.%d.json'%time.time_ns()),trace)
            return outputs
        finally:TEST.reset(token)
    result=bundle(target,digest(request),ids,ref,rh,scorer,generate,score)
    put(target/'complete.json',result)
    return result
def latency(models,data,step,ids,old=False):
    run_eval=evaluate
    if old:from utils.p0_engine import evaluate as run_eval
    indices=list(range(5))+np.linspace(5,len(ids)-1,64,dtype=int).tolist()
    def feed():
        sampler=random.Random(101)
        for i in indices:
            outer=random.getstate()
            try:
                random.setstate(sampler.getstate())
                raw=data.combine([data[i]])
                sampler.setstate(random.getstate())
            finally:random.setstate(outer)
            yield raw
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    rows,_,rec=run_eval(models,feed(),data.get_idx_to_word(),step,'cuda')
    samples=[ids[i] for i in indices]
    check([x['image_id'] for x in rows]==samples and len(set(samples))==69 and rec['sizes']==[1]*69 and
          not rec['loss_ind_applicable'] and rec['rng_before']==rec['rng_after'],'latency coverage')
    res=resource()
    return dict(step=step,ids=samples,record=rec,resource=res,baseline=base,increment=res['allocated']-base,
        latency=[dict(sample=samples[j],model_ms=1000*rec['times'][j],read_ms=1000*rec['read_times'][j]) for j in range(5,69)])
def benchmark(controller,ledger,audit,evidence,event):
    from utils import p0_runs as old
    receipt=guard(controller,ledger,audit)
    backend(True)
    fp=P0/'formal/a03/frozen.json'
    historical=hashed(fp,controller.references['freeze'])
    costs=[]
    for ds in DATA:
        m=controller.m[ds]
        ids=identifiers(m,'val')
        prior=old.manifest(P0/'cpu/a03',ds)
        check(old.identifiers(prior,'val')==ids,'historical IDs')
        for seed in SEEDS:
            for arm in (*ARMS,'P','RP'):
                gc.collect();torch.cuda.empty_cache()
                path=evidence/'latency'/('%s-%s-%s.json'%(ds,arm,seed))
                row=dict(dataset=ds,seed=seed,arm=arm)
                if arm in ARMS:
                    k=matrix('formal',dataset=ds,arm=arm,seed=seed)[0]['logical_key']
                    req,p,_=ledger.external(k,receipt)
                    run=Path(req['train_path']);cfg=req['config']
                    initial=read(run/'initial.json')
                    size=lambda m:sum(math.prod(x['shape']) for x in m.values() if not x['buffer'])
                    extra=size(initial['extra'])
                    row.update(total=size(initial['common'])+extra,added=extra,elapsed=read(run/'complete.json')['elapsed'],
                        max_allocated=max(json.loads(x)['allocated'] for x in (run/'resources.jsonl').read_text().splitlines()))
                else:
                    a='grid_pos' if arm=='P' else 'rn101_pos'
                    k='runs/%s/p0_%s_%s_seed%d'%(a,a,ds,seed)
                    entry=historical['entries'][k]
                    check(not entry['reuse'] and entry['strict_load'] and entry['logical_key']==k and
                          not controller.references['entries'][k]['missing'],'history')
                    cfg=plain(entry['config']);p=entry['best']
                if not path.exists():
                    if arm in ARMS:
                        models=build(cfg,'cuda')
                        reload_selected(models,req,p)
                        dataset,_=loader(cfg,'val',m['samples'],['val'])
                    else:
                        models=old.build(cfg,'cuda')
                        info=p['checkpoint']
                        old.reload_model(models,info,cfg,info['binding'])
                        dataset,_=old.loader(cfg,'val',prior['samples'],['val'])
                    rec=latency(models,dataset,p['iter'],ids,arm not in ARMS)
                    commit(path,dict(rec,receipt=receipt,key=k,weight=p['checkpoint']['sha256']))
                    del models,dataset
                    event('latency',key=k)
                rec=read(path)
                check(rec['key']==k and rec['receipt']==receipt and rec['weight']==p['checkpoint']['sha256'],'latency identity')
                costs.append(dict(row,latency=rec['latency']))
    put(evidence/'costs.json',costs)
    return costs
def finalize(controller,ledger,audit,evidence,event,op):
    receipt=guard(controller,ledger,audit)
    rows=[]
    for k,r in ledger.keys.items():
        req,p,target=ledger.external(k,receipt)
        if op in ('summary','latency'):
            result=read(target/'complete.json')
            check_bundle(target,result,digest(read(target/'request.json')),*refargs(controller.m[r['dataset']],'test',req['scorer']))
        else:
            result=test_one(controller,ledger,audit,k)
            event('test',key=k,score=result['score_sha256'])
        rows.append(dict(dataset=r['dataset'],arm=r['arm'],seed=int(r['seed']),metrics=result['metrics'],val_metrics=p['metrics'],
            val_cider=hashed(p['score_path'],p['score_sha256'])['cider'],test_cider=hashed(result['score_path'],result['score_sha256'])['cider'],
            points=read(Path(req['train_path'])/'complete.json')['points']))
    put(evidence/'selected.json',rows)
    if op=='test':return
    costs=read(evidence/'costs.json') if op=='summary' else benchmark(controller,ledger,audit,evidence,event)
    if op=='latency':return
    summary(evidence,rows,audit/'historical.json',costs)
    put(evidence/'done.json',dict(report=sha(evidence/'lsce_report.json'),receipt=receipt,costs=digest(costs),selected=digest(rows)))

