"""Linux controller. Authority and site measurements are provisioned outside the results tree."""
import os,sys,time,subprocess,platform,re,contextlib,random
from pathlib import Path
from utils.hp_store import (need,identity,parse,encode,filehash,safe,inventory,Journal,exclusive,put,sha)
from utils.hp_protocol import P,CODE,scope,config,matrix,plain
from utils.hp_audit import read,old_run,alignment,technical
from utils.hp_history import OLD,folder,historical,cpu,V
from utils.hp_flow import drive,keys,index,accepted,history
from utils.hp_freeze import points,freeze,consume,validate_result
from utils.hp_window import policy,sequence,capacity,session,window
from utils.hp_analysis import BLIND,baseline,costs,summarize
from utils.lsce_protocol import DATA

def external(path):
    need(path.is_absolute() and path.resolve()==path and path.stat().st_uid==0 and
         not (path.stat().st_mode & 0o022) and path.stat().st_nlink==1,'site authority')
    return read(path)

class Permit:
    def __init__(self,j,site,op,key):
        self.j,self.site,self.op,self.key=j,site,op,key
        self.path=site/'permit.json'
        self.ticket=external(self.path)
        self.live=True
        self()
    def __call__(self):
        t=external(self.path)
        need(self.live and self.j.locked and t==self.ticket and t['anchor']==self.j.anchor and
             t['op']==self.op and t['key']==self.key and time.time_ns()<t['expires'] and
             t['writer']==self.j.plan['writer']==os.geteuid() and t['independent_storage'] is True,'scope expired')
    def sample(self,task):
        self()
        b=external(self.site/'resources'/(task+'.json'))
        need(b['anchor']==self.j.anchor and b['task_id']==task and b['idle_or_owned'] and b['no_inflight'] and
             b['sampled']<=time.time_ns()<b['expires'] and b['children_checked'] and b['device_checked'],'live resources')
        for k,p in [('main',self.j.root),('tmp','/tmp'),('shm','/dev/shm')]:
            st=os.statvfs(p)
            b[k]['free']=min(b[k]['free'],st.f_bavail*st.f_frsize)
            b[k]['inodes']=min(b[k]['inodes'],st.f_favail)
            b[k]['device']=str(os.stat(p).st_dev)
        if task.startswith('F'):
            b['bytes']=max(b['bytes'],int(7.516867*(1<<30))+1)
            b['files']=max(b['files'],13626)
        return capacity(b)
    def proof(self,pre,status):
        self()
        v=external(self.site/'closures'/(identity(pre)+'.json'))
        need(v['anchor']==self.j.anchor and v['pre']==pre and v['state']==status and v['head']==self.j.head
             and v['idle'] and v['cost']>=0 and v['process_tree_checked'] and v['positive_evidence'],'closure')
        return v

def runtime(j,device):
    import torch,torchvision
    from utils.lsce_engine import backend
    from utils.rsaca_supplement import scorer_identity
    old=read(folder(OLD,'audit')/'environment.json')
    if device:
        def gpu(q):return subprocess.check_output(['nvidia-smi','--query-gpu='+q,'--format=csv,noheader'],text=True)
        need(torch.cuda.device_count()==1 and gpu('uuid').strip()==old['gpu_uuid']==j.plan['policy']['uuid']
             and gpu('driver_version,name,memory.total')==old['driver'] and
             (platform.python_version(),torch.__version__,torchvision.__version__,torch.version.cuda,torch.backends.cudnn.version())==
             ('3.8.20','1.8.0+cu111','0.9.0+cu111','11.1',8005) and backend(True)==old['test'] and backend(False)==old['train'],'environment')
    import pycocoevalcap
    src=Path(old['bootstrap']['original'])
    dst=safe(j.root,'audit/dependencies/pycocoevalcap')
    need(list(pycocoevalcap.__path__)==[str(src)],'scorer imports')
    for rel,h in old['bootstrap']['files'].items():
        if isinstance(h,dict):continue
        p=safe(src,rel)
        need(filehash(p)==h,'scorer bytes')
        put(safe(dst,rel),p.read_bytes())
    pycocoevalcap.__path__=[str(dst)]
    live=scorer_identity()
    compare=dict(live,packages=dict(live['packages']))
    compare['packages'][old['bootstrap']['runtime']]=compare['packages'].pop(str(dst))
    need(compare==old['scorer'] and all(dst in Path(v.__file__).resolve().parents for n,v in sys.modules.items()
         if n.startswith('pycocoevalcap.') and getattr(v,'__file__',None)),'scorer mismatch')
    return live

def preflight(j,permit):
    need('cpu' in j.events and 'analysis' not in j.events,'CPU required')
    policy(j.plan['policy'])
    need(j.plan['historical'] and all(filehash(safe(OLD,n))==h for n,h in j.plan['historical'].items()),'old sources')
    for ds in DATA:
        locked=j.plan['comparability'][ds]['P']
        if locked['qualified']:need(baseline(OLD,ds,locked) is not None,'qualified P source')
    h=historical(OLD,True)
    live=runtime(j,True)
    data=dict(blind=BLIND,policy=j.plan['policy'],sources=j.plan['comparability'],scorer=live,
              order=['hp-h','h-hp']*3,reference='first-round-P-only',matrix='HP1')
    need(identity(data)==j.plan['analysis'],'analysis anchor')
    b=permit.sample('preflight')
    j.publish('references','audit/references.lock.json',dict(H=h,historical=j.plan['historical']))
    j.publish('analysis','audit/analysis.lock.json',data)
    j.publish('trial/plan','trial/plan.lock.json',dict(anchor=j.anchor,analysis=identity(data),cpu=identity(j.get('cpu')),
        resources=b,rows=keys('trial'),formal_template=keys('formal'),retry=j.plan['retry']))

def manifest(j,ds):
    p=safe(j.root,'cpu/'+ds+'.json')
    need(filehash(p)==j.get('cpu')['inputs'][ds]['after'],'input')
    m=read(p)
    for v in m['artifacts'].values():need(filehash(Path(v['path']))==v['sha256'],'input artifact')
    return m

def base(j,r,m,split):
    from utils.p0_runs import identifiers
    ids=identifiers(m,split)
    ds=r['dataset']
    count,refs=((1227,6121) if ds=='second_cc' else (1929,9645)) if split=='test' else ((1190,5950) if ds=='second_cc' else (1333,6665))
    need(len(ids)==len(set(ids))==count and m['stats'][split]['references']==refs,'samples')
    return dict(ids=ids,reference=m['artifacts']['eval_anno_path']['sha256'],input=identity(m),split=split,
        initial=j.get('cpu')['initial']['hp_formal_'+ds+'_'+r['seed']],scorer=identity(j.get('analysis')['scorer']),
        plan=identity(j.get(r['stage']+'/plan')))

def review(req):
    run=Path(req['train_path'])
    need(read(run/'alignment.json')==alignment(run,OLD,req['row']),'alignment')
    technical(run,req)
    need(filehash(run/'initial.json')==req['initial_sha'] and read(run/'optimizer.json')==
         read(old_run(OLD,req['row'])/'optimizer.json'),'initial')
    points(req,req['base'])

def strict(req,p,raw,device='cpu'):
    from utils.lsce_engine import build
    from utils.lsce_ledger import deserialize
    cfg=plain(req['config'])
    models=build(cfg,device)
    need(identity(models[0].lsce_initial)==req['initial_sha'] and models[0].lsce_arm==req['row']['arm'],'model route')
    deserialize(raw,p['checkpoint'],cfg,models)
    return models

def training(j,permit,op,k,m,repair):
    r=keys(op)[k]
    want=base(j,r,m,'val')
    done=accepted_prefix(j,op)
    if k not in done:need(k==list(keys(op))[len(done)],'serial order')
    def admit(req):
        permit()
        need(runtime(j,True)==j.get('analysis')['scorer'],'runtime')
        return permit.sample(permit.key)
    def compute(req,folder):
        from utils.hp_train import train
        expected=dict(read(old_run(OLD,r)/'initial.json'),arm='hp')
        with scope(req['config'],op,permit,manifest=m['samples']):
            return train(req,m,expected,OLD)
    def verify(req,result):
        permit()
        need(result==read(Path(req['train_path'])/'complete.json'),'training output')
        review(req)
    value=drive(j,op,k,want,admit,compute,verify,repair=repair,proof=permit.proof)
    if value and len(accepted_prefix(j,op))==len(keys(op)):index(j,op)
    return value

def accepted_prefix(j,op):
    result=[]
    for k in keys(op):
        ds=history(j,op,k)
        if not ds or ds[-1]['id'][:-8]+'accepted' not in j.events:break
        req=j.get(ds[-1]['id'][:-8]+'request')
        review(req)
        result.append(k)
    return result

def published(j,op,k):
    last=history(j,op,k)[-1]['id'][:-8]
    req=j.get(last+'request')
    receipt=j.get(last+'receipt')
    path=safe(j.root,req['run']+'/result.json')
    need(receipt['request']==identity(req) and receipt['call']==req['call'] and receipt['result']==filehash(path)
         and j.get(last+'complete')['result']==receipt['result'],'published call')
    return req,read(path)

def test_item(j,permit,op,k,m,source,repair):
    from utils.lsce_engine import backend,loader,evaluate,score
    req,p=source
    r=req['row']
    archive=safe(j.root,'evidence/test-inputs')
    b=base(j,r,m,'test')
    b.update(admission=identity(j.get('lock/external')),point=identity(p),weight=p['checkpoint']['sha256'],
             key=k,attempt=req['attempt'],step=p['iter'],config=identity(req['config']))
    if op=='score':
        pred,rows=published(j,'predict',k)
        need(pred['base']==b and [z['image_id'] for z in rows]==b['ids'],'wrong prediction')
        verified=read(safe(j.root,pred['run']+'/counts.json'))
        need(len(verified)==len(rows),'count receipt count')
        for path,h in verified.items():
            pth=Path(path)
            need(pth.parent==archive/'counts' and filehash(pth)==h and
                 filehash(pth.with_suffix('.i32'))==read(pth)['sha256'],'count receipt drift')
        b.update(prediction_sha256=identity(rows),prediction_call=pred['call'])
    models=[]
    def admit(call):
        need(runtime(j,op=='predict')==j.get('analysis')['scorer'],'scorer')
        resources=permit.sample(permit.key)
        if op=='predict':
            backend(True)
            with scope(req['config'],'predict',permit,archive,m['samples']):
                models.extend(consume(req,p,lambda a,b,c:strict(a,b,c,'cuda')))
        return resources
    def compute(call,folder):
        permit()
        if op=='score':
            path=safe(j.root,pred['run']+'/result.json')
            need(filehash(path)==b['prediction_sha256'],'score input')
            return score(m['artifacts']['eval_anno_path']['path'],path,b['ids'],b['scorer'])
        with scope(req['config'],'predict',permit,archive,m['samples']):
            archive.mkdir(parents=True,exist_ok=True)
            data,batches=loader(plain(req['config']),'test',m['samples'],['test'],archive)
            outputs,_,trace=evaluate(models,batches,data.get_idx_to_word(),p['iter'],'cuda')
            need(trace['sizes']==[1]*len(b['ids']) and not trace['loss_ind_applicable'],'B1')
            put(folder/'evaluation.json',encode(trace))
            return outputs
    def verify(call,result):
        permit()
        if op=='score':validate_result(result,b,b['prediction_sha256'])
        else:
            need([z['image_id'] for z in result]==b['ids'] and all(set(z)=={'image_id','caption'} and
                 type(z['caption']) is str for z in result),'prediction order')
            hashes={}
            for x in m['samples']:
                if x['split']!='test':continue
                path=safe(archive,'counts/%s-test-%08d.json'%(r['dataset'],int(x['index'])))
                v=read(path)
                need(v['sample_id']==x['sample_id'] and v['path']==str(path.with_suffix('.i32'))
                     and filehash(path.with_suffix('.i32'))==v['sha256'],'count identity')
                hashes[str(path)]=filehash(path)
            dest=j.root/call['run']/'counts.json'
            if repair:need(read(dest)==hashes,'counts repair')
            else:put(dest,encode(hashes))
    return drive(j,op,k,b,admit,compute,verify,repair=repair,proof=permit.proof)


def timeline(j,permit,sources,manifests,action):
    from utils.p0_runs import identifiers
    ids={d:identifiers(m,'val') for d,m in manifests.items()}
    snapshots={};pairs=[]
    for i,k in enumerate(keys('formal')):
        req,p=sources[k]
        old=old_run(OLD,req['row'])
        hreq=read(old/'lock.json')
        locked=read(folder(OLD,'formal')/'test.lock.json')['entries'][hreq['logical_key']]
        h,=[v for v in read(old/'complete.json')['points'] if identity(v)==locked['point_sha256']]
        need(h['checkpoint']['sha256']==j.get('references')['H'][k]['weight'],'H source')
        snapshots[k]=dict(h=h['checkpoint']['sha256'],hp=p['checkpoint']['sha256'])
        pair=[(req,p),(hreq,h)]
        pairs.extend(pair[::-1] if i%2 else pair)
    pol=j.plan['policy']
    expected=sequence(ids,snapshots,pol['session'])
    if action!='timing' or 'window/end' in j.events:
        need(j.get('window/start')['order']==identity(expected),'session source')
        end=j.get('window/end')
        rows=[r for i in range(12) for r in j.get('window/%02d/commit'%i)['rows']]
        result=window(rows,expected,pol,end['monitor'],end['end'])
        need(result==end['report'],'window replay')
        if action=='repair' and 'window/receipt' not in j.events:
            j.publish('window/receipt','evidence/timing/receipt.json',dict(end=identity(end)))
        return result
    import torch,numpy as np,gc
    from utils.lsce_engine import backend,loader,evaluate
    from utils.hp_train import resource
    from utils.seed import capture_rng_state,restore_rng_state
    need(runtime(j,True)==j.get('analysis')['scorer'],'timing environment')
    backend(True)
    state=dict(controller=str(os.getpid())+'-'+Path('/proc/self/stat').read_text().split()[21],
        session=pol['session'],boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        uuid=pol['uuid'],lease=permit.ticket['lease'])
    def observe(kind):
        permit()
        if kind=='begin':return state
        series=external(permit.site/'monitor.json')
        need(series and all(all(m[k]==v for k,v in state.items()) and m['exclusive'] and
             0<=m['load']<=pol['max_load'] for m in series) and
             0<=time.monotonic_ns()-series[-1]['time']<=pol['monitor'],'site monitor')
        return series
    def sample(i,order):
        gc.collect();torch.cuda.empty_cache()
        req,p=pairs[i];r=req['row'];ds=r['dataset']
        m=manifests[ds];cfg=plain(req['config'])
        need(order[0]['arm']==r['arm'] and order[0]['snapshot']==p['checkpoint']['sha256'],'timing whitelist')
        context=scope(cfg,'timing',permit,manifest=m['samples']) if r['arm']=='hp' else contextlib.nullcontext()
        saved=capture_rng_state()
        try:
            with context:
                models=consume(req,p,lambda a,b,c:strict(a,b,c,'cuda'))
                models[0].hp_clock=True
                data,_=loader(cfg,'val',m['samples'],['val'])
                def feed():
                    sampler=random.Random(101)
                    for n in list(range(5))+np.linspace(5,len(ids[ds])-1,64,dtype=int).tolist():
                        outer=random.getstate()
                        try:
                            random.setstate(sampler.getstate())
                            raw=data.combine([data[n]])
                            sampler.setstate(random.getstate())
                        finally:random.setstate(outer)
                        yield raw
                torch.cuda.synchronize()
                start=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                pred,_,rec=evaluate(models,feed(),data.get_idx_to_word(),p['iter'],'cuda')
                need(rec['sizes']==[1]*69 and not rec['loss_ind_applicable'] and rec['rng_before']==rec['rng_after']
                     and [x['image_id'] for x in pred]==[x['sample'] for x in order],'serial')
                res=resource(j.root)
                rows=[dict(x,start=a,end=b,model_ms=1000*t,read_ms=1000*u)
                      for x,(a,b),t,u in zip(order,rec['periods'],rec['times'],rec['read_times'])]
                return dict(rows=rows,raw=rec,resource=res,baseline=start,increment=res['allocated']-start,
                            cache='unknown',output=identity(pred))
        finally:restore_rng_state(saved)
    result=session(j,pol,expected,lambda n:permit.sample('window' if n==6 else 'pair'),sample,observe)
    j.publish('window/receipt','evidence/timing/receipt.json',dict(end=identity(j.get('window/end'))))
    return result

def report(j,permit,sources,m):
    old=folder(OLD,'evidence')
    rows=read(old/'selected.json')+read(folder(OLD,'audit')/'historical.json')
    from utils.hp_tables import expected,export,mechanisms,remote_inventory
    dest=safe(j.root,'evidence/derived/'+j.head)
    publications={};diagnostics={}
    gaps=[];items={d:[] for d in DATA};raw=[]
    for k,(req,p) in sources.items():
        run=Path(req['train_path']);result=read(run/'complete.json')
        resources=[parse(line) for line in (run/'resources.jsonl').read_bytes().splitlines()]
        ds=req['row']['dataset']
        items[ds].append(dict(peak=max(x['allocated'] for x in resources),elapsed=result['elapsed'],startup=result['startup'],
                              points=[x['timing'] for x in result['points']]))
        diagnostics[k]=mechanisms(req,p,dest/(k+'.diagnostics.json'))
        score=read(Path(p['score_path']))
        item=dict(dataset=ds,seed=int(req['row']['seed']),arm='hp',points=result['points'],
                  val_metrics=p['metrics'],val_cider=score['cider'])
        for op in ('predict','score'):
            if not history(j,op,k) or history(j,op,k)[-1]['id'][:-8]+'receipt' not in j.events:
                gaps.append([k,op]);break
            call,x=published(j,op,k)
            publications[k,op]=(call,x)
            need(call['base']['point']==identity(p) and call['base']['admission']==identity(j.get('lock/external')),'TEST binding')
            if op=='predict':
                pred=x;pred_call=call['call']
                need([v['image_id'] for v in pred]==call['base']['ids'],'TEST order')
                for path,h in read(j.root/call['run']/'counts.json').items():
                    need(filehash(Path(path))==h and filehash(Path(path).with_suffix('.i32'))==read(Path(path))['sha256'],'count')
            else:
                need(call['base']['prediction_call']==pred_call,'score parent')
                values=validate_result(x,call['base'],identity(pred))
                item.update(metrics=x['metrics'],test_cider=x['cider'])
                raw.append(dict(key=k,call=call['call'],pred=pred_call,values=values))
        rows.append(item)
    lat=None
    if 'window/receipt' in j.events:lat=timeline(j,permit,sources,m,'summary')
    else:gaps.append('timing')
    report=summarize(rows)
    tables=export(dest,expected(j,sources,publications))
    if not gaps:
        need(tables['prediction']['rows']==tables['cider']['rows']==9468 and tables['latency']['rows']==828,'F coverage')
    put(dest/'inventory.json',encode(remote_inventory(j)))
    report.update(tables=tables,diagnostics=diagnostics,inventory=filehash(dest/'inventory.json'),gaps=gaps,calls=raw,resources=items,latency=lat,
        failures={k:e['data'] for k,e in j.events.items() if k.endswith(('/failed','/cancel','/unstarted'))})
    for ds in DATA:
        quals=j.plan['comparability'][ds]
        p=baseline(OLD,ds,quals['P'])
        ms=lat['stats'][ds+'/hp']['median'] if lat else None
        refs=dict(quals['savings'])
        if lat:refs['h']=dict(refs.get('h',{}),model_ms=lat['stats'][ds+'/h']['median'])
        report[ds]['budget']=costs(ds,items[ds],ms,p,refs)
    return report

def dispatch(root,op,key):
    site=Path('/etc/card-hp')/root.name
    a=external(site/'anchor.json')
    need(root.resolve()==root and CODE.parent==root/'code' and a['root']==str(root) and
         a['execution']==identity(inventory(CODE)) and CODE.name==a['execution'][:16],'root or code')
    j=Journal(root,Path(a['store']),Path(a['heads']),a['anchor'])
    plan=j.plan
    need(plan['fixture'] is False and plan['protocol']==P and plan['execution']==a['execution'] and
         plan['rows']==dict(**keys('trial'),**keys('formal')) and plan['batch']==root.name,'registration')
    for name,module in list(sys.modules.items()):
        if name.split('.')[0] in ('utils','datasets','models','scripts','configs') and getattr(module,'__file__',None):
            need(CODE in Path(module.__file__).resolve().parents,'import '+name)
    if op=='status':return dict(head=j.head,events=len(j.events),last=list(j.events)[-1])
    with j.writer():
        permit=Permit(j,site,op,key)
        try:
            device=op in ('trial','formal','predict','score','timing','preflight')
            with (exclusive(site/'device.lock') if device else contextlib.nullcontext()):
                return execute(j,permit,op,key)
        finally:permit.live=False

def execute(j,permit,op,key):
    permit()
    if op=='summary' and 'lock/external' not in j.events:
        return dict(pending=True,head=j.head,available=list(j.events),missing=[n for n in ('cpu','analysis','trial/index','formal/index','lock/external') if n not in j.events])
    if op=='cpu':return cpu(j,permit)
    need('cpu' in j.events and j.get('cpu')['version']==j.plan['execution'],'CPU')
    if op=='preflight':return preflight(j,permit)
    need('trial/plan' in j.events and identity(j.get('analysis'))==j.plan['analysis'],'preflight')
    from utils.hp_history import ANCHORS
    for rel,h in ANCHORS.items():
        section,name=rel.split('/')
        need(filehash(folder(OLD,section)/name)==h,rel)
    for rel,h in j.plan['historical'].items():need(filehash(safe(OLD,rel))==h,rel)
    repair=op=='repair'
    if repair:
        op,_,key=key.partition('-')
    if repair:permit.sample('repair')
    if op=='timing' and repair:need('window/end' in j.events,'unknown window')
    stage='trial' if op=='trial' else 'formal'
    if key:k=list(keys(stage))[int(key[1])-1]
    if op=='trial':return training(j,permit,op,k,manifest(j,keys(stage)[k]['dataset']),repair)
    need(accepted(j,'trial')==j.get('trial/index') and len(accepted_prefix(j,'trial'))==2,'D admission')
    if 'formal/plan' not in j.events:
        need(op=='formal' and not repair and key=='F1','formal plan')
        j.publish('formal/plan','formal/plan.lock.json',dict(template=identity(j.get('trial/plan')),
            trial=identity(j.get('trial/index')),resources=permit.sample('F1'),rows=keys('formal')))
    m={ds:manifest(j,ds) for ds in DATA}
    need(j.get('formal/plan')['trial']==identity(j.get('trial/index')) and j.get('formal/plan')['template']==identity(j.get('trial/plan')),'formal prerequisite')
    if op=='formal':return training(j,permit,op,k,m[keys(stage)[k]['dataset']],repair)
    inputs={k:base(j,r,m[r['dataset']],'val') for k,r in keys('formal').items()}
    def load(req,p,raw):
        with scope(req['config'],'freeze',permit):strict(req,p,raw)
    sources=freeze(j,inputs,review,load,op if op in ('freeze','admit') else 'verify')
    if op in ('freeze','admit'):return j.head
    if op in ('predict','score'):return test_item(j,permit,op,k,m[keys(stage)[k]['dataset']],sources[k],repair)
    if op=='timing':return timeline(j,permit,sources,m,'repair' if repair else 'timing')
    need(op=='summary','operation')
    value=report(j,permit,sources,m)
    permit()
    dest=safe(j.root,'evidence/derived/'+j.head+'/summary.json')
    put(dest,encode(value))
    return dict(path=str(dest),sha256=filehash(dest),gaps=value['gaps'])
