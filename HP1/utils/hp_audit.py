"""HP evidence checks. Old H is opened explicitly by stage; never replay a checkpoint here."""
from pathlib import Path
import gzip,hashlib,math,itertools
from utils.hp_store import need,identity,parse,filehash,safe
from utils.hp_protocol import P
V='585aa5f418ada588'
def read(p):return parse(p.read_bytes())

def counts(cfg,root,r,paths,values):
    from utils.hp_protocol import guard
    from scripts.lsce_inputs import compare,arrays,archive
    a=guard(cfg,'test',worker=True)
    need(root==a['target'] and r['split']=='test','count scope')
    # Independent pixel pass even for an existing receipt. No trust in an orphan blob.
    result=compare(r['dataset'],paths,values)
    guard(cfg,'test',worker=True)
    return archive(root/'counts',dict(r,**result),arrays(values))

def old_run(old,row):
    stage=row['stage']
    k='lsce_%s_%s_h_%s'%(stage,row['dataset'],row['seed'])
    from utils.hp_history import folder
    base=folder(old,stage)
    idx=read(base/'success.index.json')
    item=idx['entries'][k]
    need(item==read(base/'accepted'/(k+'.json')) and item['attempt']=='a001','historical first')
    run=(base/'runs' if stage=='formal' else base)/k/item['attempt']
    req=read(run/'lock.json')
    att=base/'attempts'/k/item['attempt']
    need(req==read(att/'request.json') and identity(req)==item['request'] and req['stage']==stage
         and req['logical_key']==k and req['row']['arm']=='h' and req['row']['dataset']==row['dataset']
         and req['row']['seed']==row['seed'] and filehash(att/'terminal.json')==item['terminal']
         and filehash(run/'complete.json')==item['complete'] and filehash(run/'initial.json')==req['initial_sha']
         and filehash(base/'plan.lock.json')==idx['plan']==req['plan_sha256'],'historical binding')
    return run

def stream(run,req):
    result=read(run/'complete.json')
    rolling=hashlib.sha256()
    p=run/'trajectory.jsonl.gz'
    need(result['trajectory']==filehash(p) and result['lock']==identity(req),'trajectory source')
    epoch,tail=(264,22) if req['row']['dataset']=='second_cc' else (213,31)
    bounds=read(run/'boundaries.json')
    need(filehash(run/'boundaries.json')==result['boundaries'],'boundary digest')
    u=0
    seen=set()
    with gzip.open(p,'rb') as f:
        for u,line in enumerate(f,1):
            z=parse(line);c=z['common']
            rolling.update(identity(c).encode())
            need(z['request']==result['lock'] and z['step']==u==c['step'] and z['rolling']==rolling.hexdigest()
                 and len(c['ids'])==(tail if u%epoch==0 else 32) and len(c['ids'])==len(set(c['ids']))
                 and not seen.intersection(c['ids']) and len(c['draws']['refs'])==len(c['ids']),('step',u))
            seen.update(c['ids'])
            if not u%epoch:seen.clear()
            if str(u) in bounds or u%epoch in (0,1) or u%1000 in (0,1,999) or u in (1,500,501,650,10000):
                need(bounds[str(u)]==c,('boundary',u))
            yield c
    need(u==result['steps']==req['updates'] and result['rolling']==rolling.hexdigest() and
         result['tails']==list(range(epoch,u+1,epoch)),'length/tails')

def compare(a,b,key):
    if a!=b:
        field=next((k for k in a if k not in b or a[k]!=b[k]),'extra')
        raise ValueError((key,field,identity(a),identity(b),a.get('ids')))

def alignment(run,old,row):
    h=old_run(old,row)
    req=read(run/'lock.json')
    need(req['row']==row,'wrong stage')
    for i,(a,b) in enumerate(itertools.zip_longest(stream(h,read(h/'lock.json')),stream(run,req)),1):
        need(a and b,('short',i))
        compare(a,b,(row['logical_key'],i))
    x,y=[read(p/'complete.json') for p in (h,run)]
    need(x['rolling']==y['rolling'] and x['backend']==y['backend'] and len(x['points'])==len(y['points'])==
         (1 if row['stage']=='trial' else 10),'rolling/backend')
    for a,b in zip(x['points'],y['points']):
        need(a['iter']==b['iter'] and a['validation_stream']==b['validation_stream'],'VAL stream')
        traces=[]
        for p,v in ((h,a),(run,b)):
            trace=read(p/('step-%05d'%v['iter'])/'eval.json')
            need(identity(trace)==v['evaluation'] and trace['sizes']==([64]*18+[38] if row['dataset']=='second_cc' else [64]*20+[53])
                 and identity([trace['generator_before'],trace['generator_after'],trace['consumption'],trace['rng_before'],trace['rng_before']])==v['validation_stream'],'eval digest')
            traces.append({k:trace[k] for k in ('generator_before','generator_after','consumption','sizes','rng_before','rng_after')})
        compare(*traces,('VAL',a['iter']))
    return dict(h=str(h),steps=i,rolling=x['rolling'],streams=[p['validation_stream'] for p in y['points']])

def finite_step(models,u):
    import torch
    det,sp,opt,sch=models[:4]
    expected=2e-4*(u/500 if u<=500 else .05+.95*(.5*(1+math.cos(math.pi*((u-501)/9499)))))
    flags=[]
    need(sch.last_epoch==u-1 and opt.state,'scheduler/Adam')
    for group in opt.param_groups:
        need(group['betas']==(.9,.999) and group['eps']==1e-8 and group['weight_decay']==0 and
             math.isfinite(group['lr']) and math.isclose(group['lr'],expected,rel_tol=1e-10),'optimizer')
        for p in group['params']:
            if p.grad is not None:need(p in opt.state,'Adam state')
            if p in opt.state:
                state=opt.state[p]
                step=state['step']
                need(0<step<=u and int(step)==step,'Adam step')
                for k in ('exp_avg','exp_avg_sq'):
                    v=state[k]
                    need(v.shape==p.shape,'moment shape')
                    flags.append(torch.isfinite(v).all())
                flags.append((state['exp_avg_sq']>=0).all())
    for m in (det,sp):
        for t in itertools.chain(m.parameters(),m.buffers()):flags.append(torch.isfinite(t).all())
    need(bool(torch.stack(flags).all()),'Adam/model finite')

def technical(run,req):
    end=req['updates']
    need(read(run/'complete.json')['stable']>=100,'stability')
    detail=read(run/'coverage.json')
    first=detail['move/out.weight']['first']
    need(0<first<end,'first change successor')
    names=set(read(run/'initial.json')['trainable_names'])
    for u in {1,501,end,first,first+1}:
        probe=read(run/('updates-%d.json'%u))
        need(names<=probe.keys() and all((v['before']!=v['after'])==bool(v['updated']) and
             len(v['before'])==len(v['after'])==64 and v['weight_norm']>=0 for v in probe.values()),'probe')
    if end==650:
        proof=read(run/'post_val_probe.json')
        need(proof['events']==['fetch','restore-A','update-A','restore-B','VAL','score','update-B']
             and proof['branches'][0]['report']==proof['branches'][1]['report'] and
             filehash(run/'pre_val.pt')==proof['before'],'651')
        singleton(read(run/'singleton_probe.json'))
    return first

def singleton(s):
    a,b=s['single'],s['mixed']
    need(s['step']==650 and not a['loss_ind_applicable'] and b['loss_ind_applicable'] and
         all(a[k]==b[k] for k in ('id','choices','prefix','text','eos','truncated','limit')) and
         s['maxima'] and max(s['maxima'])==s['max_error'] and len(s['indices'])==len(s['maxima']),'singleton')
