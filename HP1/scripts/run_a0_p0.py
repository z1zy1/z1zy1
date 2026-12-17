"""P0 single-GPU controller. Managed root only. Stages are receipt-driven."""
import sys,os,json,argparse,subprocess,time,shutil,traceback,platform,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.a0_p0_protocol import *
from utils.p0_ledger import freeze_rows,admit_test,bundle
from utils.p0_runs import (source,validate_source,manifest,identifiers,refargs,seal,train,verify_run,
                           build,backend,reload_model,resource,score,evaluate,loader,verify_initial,torch)
from utils.p0_history import audit,check_scores
from utils.p0_report import preregister,registered,summary
from utils.p0_replay import replay_one,compare
from utils.rsaca_supplement import scorer_identity
from scripts.p0_inputs import audit as input_audit,geometry
from models.semantic_resnet import SOURCE,SOURCE_SHA

OPS=ROOT/'operations'
MATERIAL=ROOT/'material/168a42881f0eba5a'
SEQ=('preflight','replay','trial','trial-admit','train','select','freeze','test','summary')
def put(p,x):
    if p.exists():
        check(digest(read(p))==digest(x),p)
        return sha(p)
    return commit(p,x)
def gitless_runtime():
    import torchvision,torchvision.models.resnet
    return dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
                cuda=torch.version.cuda,resnet=sha(torchvision.models.resnet.__file__),
                interpreter=sys.executable,code=str(CODE),argv=sys.argv)
def stamp():
    return time.strftime('%Y-%m-%d %H:%M:%S %z')
def free_check(gib):
    fs=os.statvfs(str(ROOT))
    check(fs.f_bavail*fs.f_frsize>=gib*2**30 and fs.f_favail>=50000,'space')
    check(shutil.disk_usage('/dev/shm').free>8*2**30,'shm')

def cpu_accept(cpu):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available(),'CPU mask')
    cpu.mkdir(exist_ok=False)
    env=gitless_runtime()
    commit(cpu/'environment.json',env)
    cmd=[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py','-v']
    with (cpu/'tests.log').open('xb') as f:
        result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    log=(cpu/'tests.log').read_text()
    commit(cpu/'tests.json',dict(command=cmd,exit=result.returncode,log=sha(cpu/'tests.log')))
    check(result.returncode==0 and 'skipped' not in log.lower() and 'OK' in log and
          all(('('+name+'.') in log for name in ('test_p0_model','test_p0_flow','test_p0_history',
              'test_p0_report','test_p0_inputs','test_a0_grid_cpu','test_a0_grid_eval_keys')),'CPU tests')
    previews={}
    for stage in CSV:
        previews[stage]=[resolve(ROOT,r,'preflight',cpu.name) for r in matrix(stage)]
    commit(cpu/'preview.json',previews)
    for ds in DATA:
        input_audit(ds,cpu,MATERIAL)
        m=manifest(cpu,ds)
        for r in matrix('trial',dataset=ds):
            cfg=config(r,ROOT/'cpu'/r['trial_id'],'trial')
            cfg.data.num_workers=0
            for split in ('train','val'):
                dataset,_=loader(cfg,split,m['samples'],['train','val'])
                dataset.combine([dataset[i] for i in range(2)])
        print('INPUT PASS',ds,flush=True)
    commit(cpu/'PASS.json',dict(version=source(),time=stamp(),files={p.name:sha(p) for p in cpu.iterdir() if p.is_file()}))

def cpu_check(cpu):
    rc=read(cpu/'PASS.json')
    check(rc['version']==source() and all(sha(cpu/k)==v for k,v in rc['files'].items()),'CPU receipt')

def environment():
    check(torch.cuda.is_available() and torch.cuda.device_count()==1 and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','device')
    check(sha(SOURCE)==SOURCE_SHA,'weights')
    ver=gitless_runtime()
    ver.pop('argv')
    check(ver['python']=='3.8.20' and ver['torch']=='1.8.0+cu111' and ver['torchvision']=='0.9.0+cu111','environment')
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,name,memory.total','--format=csv,noheader'],text=True)
    return dict(runtime=ver,weights=SOURCE_SHA,driver=driver,scorer=scorer_identity(),
                test=backend(True),train=backend(False),cudnn=torch.backends.cudnn.version(),
                device=torch.cuda.get_device_name(0))

class Controller:
    def __init__(self,attempt):
        self.attempt=attempt
        self.cpu=path_ok(ROOT/'cpu'/attempt)
        self.audit=path_ok(ROOT/'audit'/attempt)
        self.report=ROOT/'evidence'/attempt
        self.replay_dir=ROOT/'replay'/attempt
        self.formal=ROOT/'formal'/attempt
        self.trial_dir=ROOT/'trial'/attempt
        self.op=OPS/attempt
        self.m={}
    def record(self,phase,key='-',**fields):
        item=dict(time=stamp(),phase=phase,key=key,**fields)
        print(json.dumps(item),flush=True)
        with (self.op/'progress.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
    def admission(self,stage):
        cpu_check(self.cpu);validate_source()
        self.env=environment()
        self.env['bootstrap']=read(self.op/'device-entry.json')
        check(self.env['bootstrap']['version']==source()['version'],'bootstrap binding')
        for ds in DATA:self.m[ds]=manifest(self.cpu,ds)
        if stage!='preflight':
            check(read(self.audit/'environment.json')==self.env,'environment drift')
            registered(self.report)
            for prev in SEQ[:SEQ.index(stage)]:
                receipt=read(self.op/(prev+'.json'))
                check(receipt['version']==CODE.name and receipt['cpu']==sha(self.cpu/'PASS.json')
                      and receipt['attempt']==self.attempt,prev)
    def initial(self,r):
        return read(self.audit/('initial-%s-%s.json'%(r['dataset'],r['seed'])))[r['arm']]
    def preflight(self):
        free_check(55)
        self.audit.mkdir(exist_ok=True)
        put(self.audit/'environment.json',self.env)
        put(self.audit/'execution.json',source())
        if not (self.report/'preregistration.json').exists():
            preregister(self.report,{d:self.m[d]['artifacts']['eval_anno_path']['path'] for d in DATA})
        registered(self.report)
        put(self.audit/'blind.json',read(self.report/'preregistration.json'))
        if not (self.audit/'budget.json').exists():
            commit(self.audit/'budget.json',dict(resource=resource(),scenarios=read(MATERIAL/'budget.json')['scenarios'],
                safety_GiB=12,temporary_GiB=6,logs_and_inputs_GiB=8,price='unverified'))
        from models.semantic_resnet import validate_shortcuts
        backend(False)
        put(self.audit/'shortcut.json',validate_shortcuts('cuda'))
        for ds in DATA:
            target=self.audit/(ds+'-geometry.json')
            backend(True)
            if not target.exists():geometry(self.cpu/(ds+'.json'),SOURCE,target)
            backend(False)
            check(not read(target)['failures'],'geometry')
            for seed in SEEDS:
                records={}
                for r in matrix('formal',dataset=ds,seed=seed):
                    cfg=config(r,self.formal/r['logical_key'],'train')
                    models=build(cfg,'cpu')
                    records[r['arm']]=models[0].p0_initial
                    del models
                verify_initial(records,records)
                put(self.audit/('initial-%s-%s.json'%(ds,seed)),records)
                self.record('registration',ds,seed=seed)
    def decision(self,ds):
        result=read(self.replay_dir/(ds+'.json'))
        check(result['dataset']==ds and len(result['evidence'])==3 and result['reuse']==all(v['passed'] for v in result['evidence']),'decision')
        for v in result['evidence']:check(sha(v['path'])==v['sha256'],'decision evidence')
        return result['reuse']
    def replay(self):
        for ds in DATA:
            evidence=[]
            for r in matrix('formal',dataset=ds,arm='grid'):
                seed=int(r['seed']);self.record('historical',r['logical_key'])
                case=self.replay_dir/ds/str(seed)
                case.mkdir(parents=True,exist_ok=True)
                m=self.m[ds];scorer=digest(self.env['scorer'])
                ident=resolve(ROOT,r,'replay',self.attempt)
                put(case/'lock.json',seal(ident,m,self.initial(r),self.env))
                if not (case/'audit.json').exists():
                    record=audit(ds,seed)
                    commit(case/'audit.json',record)
                record=read(case/'audit.json')
                check(record['reference_sha256']==m['artifacts']['eval_anno_path']['sha256'],'historical reference')
                if not (case/'result.json').exists():
                    scores={}
                    for point in record['points']:
                        u=point['step'];p=case/('supplement-%05d.json'%u)
                        check(sha(point['prediction'])==point['prediction_sha256'],'historical prediction')
                        if not p.exists():
                            self.record('VAL-supplement',r['logical_key'],step=u)
                            commit(p,score(record['reference'],point['prediction'],identifiers(m,'val'),scorer))
                        rc=read(p)
                        check(rc['prediction_sha256']==point['prediction_sha256'] and rc['scorer']==scorer and
                              rc['reference_sha256']==record['reference_sha256'],'supplement identity')
                        scores[u]=rc['metrics']
                    try:
                        result=check_scores(record,scores)
                        for role in ('original','new'):
                            self.record('replay-'+role,r['logical_key'])
                            if not (case/role/'score.json').exists():
                                replay_one(role=='original',ident['config'],record,m['samples'],case/role,scorer)
                            check(read(case/role/'score.json')['metrics']==record['validation_metrics'],'archived score mismatch')
                        check(read(case/'new/initial.json')==self.initial(r),'G initial')
                        hashes=compare(case,record)
                        result=dict(passed=True,hashes=hashes,supplement=result)
                    except ValueError as error:
                        if not any(x in str(error) for x in ('rescore mismatch','archived prediction mismatch','archived score mismatch')):
                            raise
                        result=dict(passed=False,reason=str(error),trace=traceback.format_exc())
                    result.update(history_key=record['history_key'],train_freeze_sha=record['train_freeze_sha'],
                                  eval_freeze_sha=record['eval_freeze_sha'],audit=sha(case/'audit.json'),
                                  evidence={str(p.relative_to(case)):sha(p) for p in case.rglob('*') if p.is_file()})
                    commit(case/'result.json',result)
                p=case/'result.json'
                evidence.append(dict(path=str(p),sha256=sha(p),passed=read(p)['passed'],seed=seed))
            put(self.replay_dir/(ds+'.json'),dict(dataset=ds,evidence=evidence,reuse=all(v['passed'] for v in evidence)))
            self.record('reuse-decision',ds,reuse=self.decision(ds))
    def reuse(self):return {ds:self.decision(ds) for ds in DATA}
    def runs(self,trial):
        action='trial' if trial else 'train'
        rows=matrix('trial') if trial else schedule(self.reuse())
        base=self.trial_dir if trial else self.formal
        check(not (self.formal/'frozen.json').exists(),'already frozen')
        runs={}
        for r in rows:
            ident=resolve(ROOT,r,action,self.attempt)
            runs[r['logical_key']]=seal(ident,self.m[r['dataset']],self.initial(r),self.env)
        payload=dict(runs=runs,order=list(runs),reuse=self.reuse(),cpu=sha(self.cpu/'PASS.json'),
                     admissions=None if trial else sha(self.trial_dir/'admitted.json'))
        put(base/'runs.lock.json',payload)
        for r in rows:
            lock=runs[r['logical_key']]
            run=Path(lock['train_path'])
            if (run/'complete.json').exists():
                verify_run(lock,self.m[r['dataset']],self.initial(r),strict=False)
                continue
            free_check(18)
            self.record(action,r['logical_key'])
            result=train(lock,self.m[r['dataset']],self.initial(r))
            self.record(action+'-complete',r['logical_key'],elapsed=result['elapsed'],points=len(result['points']))
    def trial(self):self.runs(True)
    def train(self):self.runs(False)
    def trial_admit(self):
        locked=read(self.trial_dir/'runs.lock.json')['runs']
        receipts={};estimates={};reuse=self.reuse()
        for ds in DATA:
            records={};trajectory=set()
            for r in matrix('trial',dataset=ds):
                key=r['logical_key'];lock=locked[key];run=Path(lock['train_path'])
                check(lock==seal(resolve(ROOT,r,'trial',self.attempt),self.m[ds],self.initial(r),self.env),'trial lock')
                result,_=verify_run(lock,self.m[ds],self.initial(r))
                records[r['arm']]=read(run/'initial.json');trajectory.add(result['rolling'])
                overhead=sum(result['points'][0]['timing'].values())
                hours=(result['startup']+max(0,result['elapsed']-result['startup']-overhead)*10000/650+overhead*10)/3600
                estimates[ds+'/'+r['arm']]=hours
                receipts[key]=put(run/'trial-admit.json',dict(result=digest(result),qualified=True,lock=digest(lock)))
            check(len(trajectory)==1,'paired trial trajectory')
            verify_initial(records,{r['arm']:self.initial(r) for r in matrix('trial',dataset=ds)})
        remaining=sum(estimates[r['dataset']+'/'+r['arm']] for r in schedule(reuse))
        free_check(55)
        check(len(receipts)==8,'trial receipts')
        self.record('budget',hours=remaining,estimates=estimates,new=len(schedule(reuse)))
        put(self.trial_dir/'admitted.json',dict(receipts=receipts,hours=remaining,estimates=estimates,reuse=reuse))

    def collect(self,strict):
        reuse=self.reuse()
        locked=read(self.formal/'runs.lock.json')
        check(locked['order']==[r['logical_key'] for r in schedule(reuse)] and
              locked['admissions']==sha(self.trial_dir/'admitted.json'),'schedule')
        records={};initials={};trajectories={}
        for r in matrix('formal'):
            ds=r['dataset'];seed=int(r['seed']);arm=r['arm'];key=r['logical_key']
            ident=resolve(ROOT,r,'train',self.attempt);m=self.m[ds]
            old=arm=='grid' and reuse[ds]
            if old:
                case=self.replay_dir/ds/str(seed)
                evidence=read(case/'result.json')
                check(evidence['passed'] and all(sha(case/k)==v for k,v in evidence['evidence'].items()),'replay')
                hist=read(case/'audit.json')
                if strict:
                    check(hist==audit(ds,seed),'archive changed')
                    models=build(ident['config'],'cpu')
                    saved=torch.load(hist['checkpoint'],map_location='cpu')
                    from utils.p0_init import strict_load
                    strict_load(*models[:2],saved['change_detector_state'],saved['speaker_state'])
                    del models,saved
                points=[]
                for pt in hist['points']:
                    sup=case/('supplement-%05d.json'%pt['step'])
                    check(read(sup)['metrics']==pt['metrics'] and read(sup)['scorer']==digest(self.env['scorer']),'supplement')
                    points.append(dict(pt,iter=pt['step'],supplement=str(sup)))
                best=select(points)
                check(best['iter']==hist['step'],'reuse selection')
                init=read(case/'new/initial.json')
                proof=sha(case/'result.json')
            else:
                lock=locked['runs'][key]
                check(seal(ident,m,self.initial(r),self.env)==lock,'formal lock')
                result,best=verify_run(lock,m,self.initial(r),strict)
                points=result['points']
                trajectories.setdefault((ds,seed),set()).add(result['rolling'])
                init=read(Path(lock['train_path'])/'initial.json')
                proof=digest(result)
            initials.setdefault((ds,seed),{})[arm]=init
            records[key]=dict(ident,reuse=old,strict_load=True,points=points,best=best,
                              accepted_attempt=self.attempt,evidence_sha256=proof,initial_sha=digest(init))
        check(all(len(v)==1 for v in trajectories.values()),'formal pairing')
        for (ds,seed),records_init in initials.items():
            verify_initial(records_init,read(self.audit/('initial-%s-%s.json'%(ds,seed))))
        return freeze_rows(records,reuse)
    def select(self):
        check(not (self.formal/'frozen.json').exists(),'frozen')
        put(self.formal/'selection.json',self.collect(True))
    def freeze(self):
        data=self.collect(True)
        check(data==read(self.formal/'selection.json'),'independent reload')
        hashes=dict(locks=sha(self.formal/'runs.lock.json'),execution=source()['version'],
                    environment=digest(self.env),inputs={d:digest(m) for d,m in self.m.items()},
                    blind=sha(self.report/'preregistration.json'),admissions=sha(self.trial_dir/'admitted.json'))
        frozen=put(self.formal/'frozen.json',dict(data,hashes=hashes))
        put(self.formal/'test.lock.json',dict(freeze=frozen,fixture=False,hashes=hashes,
            keys=[r['logical_key'] for r in schedule(self.reuse())]))
    def test(self):
        lock=read(self.formal/'test.lock.json')
        check(lock['hashes']['execution']==source()['version'] and lock['hashes']['environment']==digest(self.env)
              and lock['hashes']['locks']==sha(self.formal/'runs.lock.json'),'test identities')
        trained=read(self.formal/'runs.lock.json')['runs']
        backend(True)
        for r in schedule(self.reuse()):
            entry=admit_test(lock,ROOT,r,self.attempt)
            key=r['logical_key'];m=self.m[r['dataset']]
            check(lock['hashes']['inputs'][r['dataset']]==digest(m),'test inputs')
            self.record('test',key)
            cfg=plain(entry['config']);folder=path_ok(entry['evaluation_path'])
            p=entry['best'];info=p['checkpoint']
            check(sha(info['path'])==info['sha256'],'selected weight')
            def generate():
                models=build(cfg,'cuda')
                reload_model(models,info,cfg,info['binding'])
                dataset,batches=loader(cfg,'test',m['samples'],['test'])
                rows,_,rec=evaluate(models,batches,dataset.get_idx_to_word(),p['iter'],'cuda')
                check(not rec['loss_ind_applicable'] and set(rec['sizes'])=={1},'test singleton')
                put(folder/'evaluation.json',rec)
                return rows
            evidence=bundle(folder,digest([lock,key,info]),*refargs(m,'test',digest(self.env['scorer'])),generate,score)
            put(folder/'complete.json',evidence)
    def summary(self):
        lock=read(self.formal/'test.lock.json')
        check(sha(self.formal/'frozen.json')==lock['freeze'],'freeze changed')
        frozen=read(self.formal/'frozen.json')
        rows=[]
        for r in matrix('formal'):
            ds=r['dataset'];seed=int(r['seed']);entry=frozen['entries'][r['logical_key']]
            p=entry['best']
            if entry['reuse']:
                case=self.replay_dir/ds/str(seed)
                hist=read(case/'audit.json')
                test=hist['test'];test_cider=None
                val_cider=read(p['supplement'])['cider']
                diag=case/'new/diagnostics.json'
            else:
                test=read(Path(entry['evaluation_path'])/'complete.json')
                check(sha(test['score'])==test['score_sha256'] and sha(p['score'])==p['score_sha256'],'scores')
                test_cider=read(test['score'])['cider'];val_cider=read(p['score'])['cider']
                diag=Path(p['score']).parent/'diagnostics.json'
            check(sha(test['prediction'])==test['prediction_sha256'] and sha(p['prediction'])==p['prediction_sha256'],'predictions')
            rows.append(dict(dataset=ds,seed=seed,arm=r['arm'],metrics=test['metrics'],val_metrics=p['metrics'],
                val_prediction=p['prediction'],test_prediction=test['prediction'],val_cider=val_cider,
                test_cider=test_cider,val_diagnostics=str(diag)))
        result=summary(self.report,rows)
        check(result['validation_ranking']==frozen['ranking'],'rank')
        put(self.report/'rows.json',rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('preview','cpu','status','all','resume')+SEQ)
    parser.add_argument('--attempt',required=True)
    parser.add_argument('--dataset',choices=DATA);parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--arm',choices=P0_ARMS)
    args=parser.parse_args()
    check(re.fullmatch('[a-z][a-z0-9-]{0,39}',args.attempt),'attempt')
    if args.stage=='preview':
        print(json.dumps([r for s in CSV for r in matrix(s) if all(v is None or r[k]==str(v) for k,v in
              [('arm',args.arm),('seed',args.seed),('dataset',args.dataset)])]))
        return
    check(not any([args.arm,args.dataset,args.seed]),'filter only preview')
    validate_source()
    c=Controller(args.attempt)
    if args.stage=='status':
        print((c.op/'progress.jsonl').read_text().splitlines()[-5:]);return
    import fcntl
    mutex=(OPS/'controller.lock').open('a')
    fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c.op.mkdir(exist_ok=True)
    c.record('start',args.stage,pid=os.getpid(),cwd=os.getcwd(),command=sys.argv,version=CODE.name)
    try:
        if args.stage=='cpu':
            cpu_accept(c.cpu)
            c.record('cpu-pass')
            return
        check(os.environ.get('CUDA_VISIBLE_DEVICES')!='','CUDA masked')
        for stage in (SEQ if args.stage in ('all','resume') else [args.stage]):
            target=c.op/(stage+'.json')
            if target.exists():
                check(args.stage=='resume','stage already complete')
                continue
            c.record('checking',stage)
            c.admission(stage)
            c.record('running',stage)
            getattr(c,stage.replace('-','_'))()
            commit(target,dict(time=stamp(),attempt=c.attempt,version=CODE.name,cpu=sha(c.cpu/'PASS.json')))
            c.record('passed',stage)
    except BaseException as error:
        c.record('failure',args.stage,reason=str(error)[:500]);raise
if __name__=='__main__':main()

