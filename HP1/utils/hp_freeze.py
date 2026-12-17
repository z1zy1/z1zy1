import math
from pathlib import Path
from utils.hp_store import need,safe,identity,sha,parse,filehash
from utils.hp_flow import keys,accepted,history
from utils.hp_protocol import config
from utils.hp_audit import read
from utils.lsce_protocol import select,numbers,METRICS,REFERENCE

def validate_result(output,base,pred_hash):
    from utils.p0_report import checked_values
    need(output['prediction_sha256']==pred_hash and output['reference_sha256']==base['reference']
         and output['scorer']==base['scorer'] and numbers(output['metrics'])==output['metrics']
         and output['cider']['ids']==base['ids'],'score provenance')
    return checked_values(output['cider'],output['metrics']['CIDEr'],base['ids'])

def points(req,base):
    from utils.lsce_ledger import binding
    run=Path(req['train_path'])
    result=read(run/'complete.json')
    need(result['lock']==identity(req) and result['steps']==req['updates'] and
         [x['iter'] for x in result['points']]==([650] if req['stage']=='trial' else list(range(1000,10001,1000))),'points')
    for p in result['points']:
        step=p['iter'];folder=safe(run,'step-%05d'%step)
        info=p['checkpoint'];ids=base['ids']
        bind=binding(req,step)
        need(read(folder/'point.json')==p and identity(bind)==p['point_id'] and
             info==read(folder/'model.metadata.json') and info['step']==step and info['binding']==bind and
             info['config_digest']==identity(req['config']) and info['path']==str(folder/'model.pt') and
             filehash(folder/'model.pt')==info['sha256'] and (folder/'model.pt').stat().st_size==info['size'],'weight')
        pred=read(folder/'prediction.json');score=read(folder/'score.json')
        need(p['prediction']==str(folder/'prediction.json') and p['score_path']==str(folder/'score.json')
             and p['score_sha256']==identity(score) and p['prediction_sha256']==identity(pred)
             and p['metrics']==score['metrics'] and p['binding']==score['binding']==identity(info)
             and score['ids']==identity(ids) and [v['image_id'] for v in pred]==ids and len(set(ids))==len(ids)
             and all(set(v)=={'image_id','caption'} and isinstance(v['caption'],str) for v in pred),'VAL source')
        validate_result(score,base,identity(pred))
    return result['points']

def rebuild(j,inputs,review):
    j.verify()
    idx=accepted(j,'formal')
    need(idx==j.get('formal/index') and set(idx)==set(keys('formal'))==set(inputs),'formal index')
    details=[];chosen={};sources={}
    for k,row in keys('formal').items():
        req=j.get(history(j,'formal',k)[-1]['id'][:-8]+'request')
        run=safe(j.root,req['run'])
        need(req['row']==row==j.plan['rows'][k] and req['base']==inputs[k] and req['initial_sha']==inputs[k]['initial']
             and req['config']==config(row,run) and req['train_path']==str(run),'source binding')
        review(req)
        ps=points(req,inputs[k])
        chosen[k]=select(ps)
        for p in ps:
            u=sum(math.log(max(p['metrics'][m],1e-12)/REFERENCE[m]) for m in METRICS)/5
            details.append(dict(key=k,attempt=req['attempt'],step=p['iter'],point_id=p['point_id'],point_sha256=identity(p),
                score_path=p['score_path'],score_sha256=p['score_sha256'],weight=p['checkpoint']['sha256'],utility=u,metrics=p['metrics']))
            if p['point_id']==chosen[k]['selected_point_id']:sources[k]=(req,p)
    return dict(details=details,selected=chosen,ranking='NA'),sources

def consume(req,p,load):
    from utils.lsce_ledger import load_bytes,binding
    raw=load_bytes(p['checkpoint'],Path(req['train_path']),p['iter'],binding(req,p['iter']),req['config'])
    return load(req,p,raw)

def freeze(j,inputs,review,load=None,mode='verify'):
    from scripts.hp_independent import independent
    need(mode in ('freeze','admit','verify'),'freeze mode')
    a,sources=rebuild(j,inputs,review)
    b=independent(j.root,j.plan,j.anchor,inputs)
    need(a==b and len(a['details'])==60,'two routes')
    names=['primary','independent','selection','frozen','test.lock','external']
    seen=[k.split('/')[1] for k in j.events if k.startswith('lock/')]
    need(seen==names[:len(seen)],'lock gap')
    for n in names[len(seen):]:
        need(not safe(j.root,('audit/' if n=='external' else 'formal/')+n+'.json').exists(),'unbound lock')
    if mode=='freeze' and 'selection' not in seen:
        for req,p in sources.values():consume(req,p,load)
    hashes={}
    for i,n in enumerate(names):
        if n=='external' and mode=='freeze':break
        key='lock/'+n
        if key not in j.events:need(mode==('admit' if n=='external' else 'freeze'),'missing '+n)
        prefix=j.events[key]['prev'] if key in j.events else j.head
        value=dict(plan=j.anchor,previous=prefix,index=identity(j.get('formal/index')),prior=dict(hashes),
                   entries=(a,b)[i] if i<2 else a['selected'],registration=identity(j.plan['rows']),analysis=j.plan['analysis'])
        if key not in j.events:
            j.publish(key,('audit/' if i==5 else 'formal/')+n+'.json',value)
        need(j.get(key)==value,'lock content')
        hashes[n]=identity(value)
    return sources
