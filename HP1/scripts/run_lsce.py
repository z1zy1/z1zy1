"""Single writer. All paths are pinned to the deployed tree and external evidence."""
import os,sys,time,subprocess,platform,socket,argparse,traceback,gc,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.lsce_protocol import *
from utils.lsce_ledger import Ledger,put,hashed,capacity
from utils.lsce_capacity import forecast,admit
from utils.lsce_selection import freeze
V=CODE.name
CPU=ROOT/'cpu'/V
AUDIT=ROOT/'audit'/V
EVIDENCE=ROOT/'evidence'/V
OPS=ROOT/'operations'/V
INPUT='0e53bd9d71539171'
def event(stage,**data):
    rec=dict(time=time.time(),stage=stage,**data)
    print(json.dumps(rec),flush=True)
    with (OPS/'progress.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
def certify():
    from utils.lsce_runs import source,validate_source
    from utils.lsce_engine import torch
    validate_source()
    check(not torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU mask')
    tests=read(CPU/'tests.json')
    check(tests['exit']==0 and sha(CPU/'tests.log')==tests['log'] and tests['version']==source()['version'],'test receipt')
    log=(CPU/'tests.log').read_text()
    check('OK' in log and 'skipped' not in log.lower() and all(p.stem+'.' in log for p in (CODE/'tests').glob('test_*.py')),'regression')
    origin=ROOT/'cpu'/INPUT
    rec=read(origin/'inputs.json')
    check(rec['version'][:16]==INPUT and (ROOT/'operations'/(INPUT+'-inputs')/'exit').read_text().strip()=='0','input receipt')
    deps=['scripts/lsce_cpu.py','scripts/lsce_inputs.py','scripts/p0_inputs.py','utils/lsce_data.py','utils/p0_data.py',
         'utils/a0_grid_counts.py','datasets/rcc_dataset_transformer_levir.py','configs/lsce_registration.json',
         'utils/lsce_protocol.py','utils/config_validation.py']
    for name in deps:check(sha(CODE/name)==sha(ROOT/'code'/INPUT/name),name)
    for ds in DATA:
        p=origin/(ds+'.json')
        m=hashed(p,rec['files'][ds])
        for r in m['samples']:
            if r['split']=='test':
                check('archive' not in r,'TEST archive')
                continue
            a=r['archive']
            check(sha(a['path'])==a['sha256'] and sha(Path(a['path']).with_suffix('.json'))==a['receipt_sha256'],'count archive')
        for s in ('.json','.receipt.json','-train-draws.json','-val-draws.json'):
            src=origin/(ds+s);dst=CPU/src.name
            if not dst.exists():os.link(src,dst)
            check(sha(src)==sha(dst),dst)
    put(CPU/'PASS.json',dict(version=source()['version'],input=rec,tests=tests,dependencies={n:sha(CODE/n) for n in deps}))
def runtime(boot):
    from utils.rsaca_supplement import scorer_identity
    import torch,torchvision
    from utils.lsce_engine import backend
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,'allocation')
    ver=dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
             cuda=torch.version.cuda,interpreter=sys.executable,code=str(CODE))
    check((ver['python'],ver['torch'],ver['torchvision'])==('3.8.20','1.8.0+cu111','0.9.0+cu111'),'version')
    def gpu(keys):return subprocess.check_output(['nvidia-smi','--query-gpu='+keys,'--format=csv,noheader'],text=True)
    env=dict(runtime=ver,driver=gpu('driver_version,name,memory.total'),gpu_uuid=gpu('uuid').strip(),hostname=socket.gethostname(),
             test=backend(True),train=backend(False),cudnn=torch.backends.cudnn.version(),scorer=scorer_identity(),
             bootstrap=boot,device=torch.cuda.get_device_name(0))
    check(env['train']['tf32']==[True,True] and env['train']['workspace']==':4096:8' and
          env['gpu_uuid']=='GPU-a26c9c77-3d0d-169c-aa1c-dfb0c81e6a10','device identity')
    return env
class Controller:
    def __init__(self):
        from utils.lsce_runs import validate_source,source,manifest
        from utils.lsce_scorer import isolate
        validate_source()
        check(not sys.flags.optimize and (ROOT/'owner').read_text().strip()=='LSCE-20261216-2226','owner')
        self.source=source()
        self.cpu=read(CPU/'PASS.json')
        check(self.cpu['version']==self.source['version'] and self.cpu['tests']['exit']==0
             and sha(CPU/'tests.log')==self.cpu['tests']['log'],'CPU admission')
        check((ROOT/'operations'/(V+'-tests')/'exit').read_text().strip()=='0','suite exit')
        self.m={d:manifest(CPU,d) for d in DATA}
        check(all(sha(CPU/(d+'.json'))==self.cpu['input']['files'][d] for d in DATA),'inputs')
        self.env=runtime(isolate())
        put(AUDIT/'environment.json',self.env)
        put(AUDIT/'execution.json',self.source)
        self.initial={}
    def preflight(self):
        from utils.lsce_runs import build,verify_initial
        from scripts.lsce_references import audit
        for ds in DATA:
            for seed in SEEDS:
                expected=read(P0/'audit/a03'/('initial-%s-%d.json'%(ds,seed)))['grid_pos']['common']
                records={}
                for r in matrix('formal',dataset=ds,seed=seed):
                    cfg=config(r,AUDIT/r['logical_key'])
                    models=build(cfg,'cpu')
                    records[r['arm']]=models[0].lsce_initial
                    del models
                verify_initial(records,expected)
                put(AUDIT/('initial-%s-%d.json'%(ds,seed)),records)
                self.initial[ds,str(seed)]=records
                event('initial',dataset=ds,seed=seed)
        if not (AUDIT/'references.lock.json').exists():audit(AUDIT)
        self.references=read(AUDIT/'references.lock.json')
        check(self.references['mode']=='mark_originals' and self.references['historical']==sha(AUDIT/'historical.json')
              and self.references['analysis']==sha(AUDIT/'analysis.lock.json'),'reference provenance')
        event('reference-audit',sha=sha(AUDIT/'references.lock.json'))
    def init(self,r):
        return self.initial[r['dataset'],r['seed']][r['arm']]
    def ledger(self,stage):
        base=ROOT/stage/V
        rows=matrix(stage)
        budget=AUDIT/(stage+'-resources.json')
        trial=stage=='trial'
        if not trial:
            check((AUDIT/'trial-admit.json').is_file(),'formal gate')
        if not budget.exists():put(budget,admit(stage,rows,None if trial else forecast(ROOT/'trial'/V)))
        plan=dict(stage=stage,fixture=False,protocol=PROTOCOL,base=str(base),matrix='H123',rows=rows,
             execution=self.source['version'],environment=digest(self.env),cpu=digest(self.cpu),priority=list(ARMS),
             resources=sha(budget),inputs={d:digest(m) for d,m in self.m.items()},scorer=digest(self.env['scorer']),
             references=sha(AUDIT/'references.lock.json'),analysis=sha(AUDIT/'analysis.lock.json'),blind='pending',
             initial={r['logical_key']:digest(self.init(r)) for r in rows},trial=None if trial else sha(AUDIT/'trial-admit.json'))
        return Ledger(base,plan)
    def verify(self,req):
        from utils.lsce_runs import inspect
        return inspect(req,self.m[req['row']['dataset']])
    def sequence(self,stage):
        from utils.lsce_runs import train,torch,validate_source
        ledger=self.ledger(stage)
        estimates=read(AUDIT/(stage+'-resources.json'))['forecast']
        common={}
        rows=list(ledger.keys.values())
        for index,r in enumerate(rows):
            k=r['logical_key'];i=1
            while not ledger.accepted(k).exists():
                path=ledger.attempt(k,i)
                if (path/'terminal.json').exists() and read(path/'terminal.json')['status']=='failed':
                    i+=1;continue
                req=ledger.request(k,i)
                run=Path(req['train_path'])
                if not (run/'complete.json').exists():
                    if (path/'request.json').exists():
                        check(not (path/'terminal.json').exists(),'lost successful run')
                        ledger.terminal(k,i,'controller lock reacquired, incomplete output')
                        i+=1;continue
                    validate_source()
                    budget=admit(stage,rows[index:],estimates)
                    put(path.parent.parent.parent/'dispatch'/k/('a%03d.json'%i),budget)
                    event('dispatch',key=k,attempt=i,free=budget['mounts'][str(ROOT)]['available'])
                    req=ledger.start(k,i)
                    gc.collect();torch.cuda.empty_cache()
                    try:train(ledger,req,self.m[r['dataset']],self.init(r))
                    except Exception:
                        event('failure',key=k,attempt=i,reason=traceback.format_exc())
                        if not (run/'complete.json').exists():ledger.terminal(k,i,traceback.format_exc())
                        raise
                receipt=ledger.accept(k,i,self.verify)
                event('accepted',key=k,attempt=i,elapsed=read(run/'complete.json')['elapsed'],free=shutil.disk_usage(ROOT).free)
            rec=read(ledger.accepted(k))
            full=hashed(Path(rec['run'])/'complete.json',rec['complete'])
            pair=r['dataset'],r['seed']
            stream=[full['rolling']]+[p['validation_stream'] for p in full['points']]
            if index==0 and stage=='formal':
                if not (AUDIT/'first-key.json').exists():
                    budget=admit(stage,rows[1:],estimates)
                    put(AUDIT/'first-key.json',dict(elapsed=full['elapsed'],key=k,budget=budget))
                    event('first-key',elapsed=full['elapsed'],remaining=23)
            if pair in common and stream!=common[pair][0]:
                import gzip
                old=Path(common[pair][1])
                with gzip.open(old/'trajectory.jsonl.gz') as a,gzip.open(Path(rec['run'])/'trajectory.jsonl.gz') as b:
                    for u,(x,y) in enumerate(zip(a,b),1):
                        check(json.loads(x)['common']==json.loads(y)['common'],('first drift',k,u))
                raise ValueError(('validation drift',k))
            common[pair]=stream,rec['run']
        idx=ledger.index(self.verify)
        put(ledger.base/'success.index.json',idx)
        if stage=='trial':
            forecast_=forecast(ledger.base)
            put(AUDIT/'forecast.json',forecast_)
            if not (AUDIT/'trial-admit.json').exists():
                result=admit('formal',matrix('formal'),forecast_)
                put(AUDIT/'trial-admit.json',dict(plan=ledger.h,index=digest(idx),budget=result))
                event('trial-admit',forecast=forecast_,budget=result['mounts'])
        return ledger
    def run(self,op):
        from utils.lsce_runs import build,reload_selected
        self.preflight()
        if op in ('preflight','reference-audit'):return
        self.sequence('trial')
        if op in ('trial','trial-admit'):return
        ledger=self.sequence('formal')
        if op=='train':return
        def reload(req,p):
            models=build(req['config'],'cpu')
            check(digest(models[0].lsce_initial)==req['initial_sha'],'recheck initial')
            reload_selected(models,req,p)
        receipt=freeze(ledger,reload,AUDIT/'external.json')
        event('freeze',receipt=receipt)
        if op in ('select','freeze'):return
        from utils.lsce_eval import finalize
        finalize(self,ledger,AUDIT,EVIDENCE,event,op)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('op',choices='preview cpu certify preflight reference-audit trial trial-admit train select freeze test latency summary status all resume'.split())
    parser.add_argument('--key')
    args=parser.parse_args()
    if args.op=='preview':
        print(json.dumps([r for s in ('trial','formal') for r in matrix(s) if not args.key or r['logical_key']==args.key]))
        return
    check(not args.key,'full matrix only')
    if args.op=='status':
        for stage in ('trial','formal'):
            print(stage,len(list((ROOT/stage/V/'accepted').glob('*.json'))))
        if (OPS/'progress.jsonl').exists():print((OPS/'progress.jsonl').read_text().splitlines()[-1])
        return
    if args.op=='cpu':
        from scripts.lsce_cpu import run
        return run('tests')
    if args.op=='certify':return certify()
    import fcntl
    check(CODE.parent==ROOT/'code','wrong root')
    with path_ok(ROOT/'operations/device.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU busy')
        OPS.mkdir(exist_ok=True)
        event('controller',pid=os.getpid(),argv=sys.argv)
        Controller().run(args.op)
        event('end',operation=args.op)
if __name__=='__main__':main()

