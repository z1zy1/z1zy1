"""Serial dispatch with positive closure proofs. Operations never call a preceding operation."""
from utils.hp_store import need,identity,inventory,safe,parse,encode,put
from utils.hp_protocol import matrix,config

def keys(stage):
    return {r['logical_key']:r for r in matrix(stage)}

def history(j,op,k):
    prefix=op+'/'+k+'/'
    return [e for id,e in j.events.items() if id.startswith(prefix) and id.endswith('/dispatch')]

def drive(j,op,k,base,admit,compute,verify,*,repair=False,proof=None):
    """Must run inside the writer. admit rechecks live process, authority and resources."""
    need(j.locked and op in ('trial','formal','predict','score'),'operation lock')
    j.verify()
    stage=op if op in ('trial','formal') else 'formal'
    row=keys(stage)[k]
    train=op==stage
    past=history(j,op,k)
    failed=unused=n=0
    previous=None
    def finish(pre,req,folder):
        meta=j.get(pre+'complete')
        need(inventory(folder)==meta['inventory'],'completed inventory')
        output=parse((folder/'result.json').read_bytes())
        verify(req,output)
        need(identity(output)==meta['result'],'result identity')
        value=dict(call=req['call'],result=meta['result'],request=identity(req),attempt=req['attempt'])
        names=(['terminal','accepted'] if train else ['publish','link','receipt'])
        for name in names:
            id=pre+name
            dest=(op+'/accepted/'+k+'.json' if name=='accepted' else req['meta']+'/'+name+'.json')
            if id not in j.events:
                record=dict(value,state='success',kind=name)
                if repair and safe(j.root,dest).exists():
                    need(safe(j.root,dest).read_bytes()==encode(record),'publication conflict')
                    j.record(id,record,[dest])
                else:j.publish(id,dest,record)
                if repair:j.record(pre+'repair-'+name,dict(source=meta['result']))
            need(j.get(id)==dict(value,state='success',kind=name),'replay publication')
        return value
    for i,d in enumerate(past,1):
        pre=op+'/'+k+'/d%03d/'%i
        need(d['id']==pre+'dispatch' and d['data']['base']==base,'dispatch binding')
        if pre+'cancel' in j.events:
            need(pre+'request' not in j.events,'cancel with request')
            continue
        if pre+'request' not in j.events:
            need(not safe(j.root,op+'/attempts/'+k+'/a%03d/request.json'%(n+1)).exists(),'unconfirmed request')
            need(i==len(past) and repair and proof,'unknown dispatch')
            evidence=proof(pre,'cancel')
            need(evidence,'no cancel proof')
            j.record(pre+'cancel',evidence)
            return
        n+=1
        req=j.get(pre+'request')
        need(req['base']==base and req['attempt']=='a%03d'%n and req['previous']==previous and
             req['call']==j.plan['batch']+'/'+pre.rstrip('/'),'attempt chain')
        previous=req['call']
        folder=safe(j.root,req['run'])
        if pre+'complete' in j.events:
            need(i==len(past) and pre+'start' in j.events,'earlier success')
            need(repair or pre+('accepted' if train else 'receipt') in j.events,'repair required')
            return finish(pre,req,folder)
        term=pre+'terminal'
        if term not in j.events:
            need(i==len(past) and repair and proof,'unknown call')
            status='failed' if pre+'start' in j.events else 'unstarted'
            evidence=j.get(pre+status)['proof'] if pre+status in j.events else proof(pre,status)
            need(evidence and evidence['state']==status and evidence['idle'] is True and
                 evidence['cost']>=0 and evidence['reason'] and not (folder/'result.json').exists()
                 and (status=='failed' or not folder.exists()),'insufficient closure')
            partial=inventory(folder)
            j.record(pre+status,dict(proof=evidence,partial=partial),[req['run']+'/'+x for x in partial])
            j.publish(term,req['meta']+'/terminal.json',dict(state=status,call=req['call'],proof=identity(evidence)))
            return
        status=j.get(term)['state']
        need(status in ('unstarted','failed') and pre+status in j.events,'bad predecessor')
        failed+=int(status=='failed');unused+=int(status=='unstarted')
    if repair:return
    policy=j.plan['retry'].get(op,dict(failed=0,unstarted=0,cancel=0))
    need(failed<=policy['failed'] and unused<=policy['unstarted'] and len(past)-n<=policy['cancel'],'retry budget')
    i=len(past)+1
    pre=op+'/'+k+'/d%03d/'%i
    a='a%03d'%(n+1)
    meta=op+'/attempts/'+k+'/'+a
    run=op+'/runs/'+k+'/'+a
    folder=safe(j.root,run)
    need(not folder.exists() and not safe(j.root,meta).exists(),'orphan')
    req=dict(base=base,row=row,logical_key=k,attempt=a,call=j.plan['batch']+'/'+pre.rstrip('/'),
             previous=previous,meta=meta,run=run,stage=stage,plan_sha256=j.anchor)
    if train:
        req.update(train_path=str(folder),updates=int(row['updates']),config=config(row,folder),
                   initial_sha=base['initial'],scorer=base['scorer'])
    if op=='score':
        prior=history(j,'predict',k)
        need(prior,'orphan score')
        link=prior[-1]['id'][:-8]
        parent=j.get(link+'receipt')
        need(parent['result']==base['prediction_sha256'] and parent['call']==base['prediction_call'],'prediction parent')
    resource=admit(req)
    need(resource,'admission')
    j.record(pre+'dispatch',dict(base=base,resources=resource))
    j.publish(pre+'request',meta+'/request.json',req)
    j.record(pre+'intent',dict(request=identity(req),target=run))
    j.record(pre+'permit',dict(call=req['call']))
    import os,sys,time
    from pathlib import Path
    stat=Path('/proc/self/stat')
    j.record(pre+'start',dict(call=req['call'],pid=os.getpid(),cwd=os.getcwd(),argv=sys.argv,
             start_ticks=stat.read_text().split()[21] if stat.is_file() else None,started_ns=time.time_ns()))
    output=compute(req,folder)
    j.hook('return')
    verify(req,output)
    put(folder/'result.json',encode(output))
    j.hook('product')
    files=inventory(folder)
    j.record(pre+'complete',dict(inventory=files,result=identity(output),exit=0,ended_ns=time.time_ns()),[run+'/'+p for p in files])
    return finish(pre,req,folder)

def accepted(j,stage):
    out={}
    for k,r in keys(stage).items():
        success=[]
        n=0
        for i,d in enumerate(history(j,stage,k),1):
            pre=stage+'/'+k+'/d%03d/'%i
            need(d['id']==pre+'dispatch' and not success,'first success')
            if pre+'cancel' in j.events:
                need(pre+'request' not in j.events,'cancel conflict')
                continue
            n+=1
            req=j.get(pre+'request')
            need(req['row']==r and req['attempt']=='a%03d'%n and req['logical_key']==k and
                 req['plan_sha256']==j.anchor and req['run']==stage+'/runs/'+k+'/'+req['attempt'],'request')
            state=j.get(pre+'terminal')['state']
            if state!='success':
                need(state in ('failed','unstarted') and pre+state in j.events,'predecessor')
                continue
            a=j.get(pre+'accepted')
            need(a['call']==req['call'] and a['request']==identity(req) and a['result']==j.get(pre+'complete')['result'],'accept')
            success.append(a)
        if success:out[k]=success[0]
    return out

def index(j,stage):
    j.verify()
    out=accepted(j,stage)
    need(set(out)==set(keys(stage)),'incomplete')
    j.publish(stage+'/index',stage+'/success.index.json',out)
    return out
