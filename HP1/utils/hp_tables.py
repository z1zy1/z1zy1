"""Materialize locked long tables from raw run objects. Validation always uses regenerated rows."""
import csv,io
from pathlib import Path
from utils.hp_store import identity,need,put,filehash,safe,parse
from utils.hp_window import SCHEMAS,read_csv,validate
from utils.hp_flow import keys
from utils.hp_audit import read,old_run
from utils.lsce_protocol import ROOT as OLD

def expected(j,sources,publications):
    tables={k:[] for k in SCHEMAS}
    calls=set()
    for event,e in j.events.items():
        tables['event'].append(dict(batch=e['batch'],seq=e['seq'],prev=e['prev'],event=event,source=identity(e)))
        if not event.endswith('/request'):continue
        req=e['data'];pre=event[:-7]
        need(req['call'] not in calls,'reused call')
        calls.add(req['call'])
        op=event.split('/')[0]
        success=pre+('accepted' if op in ('trial','formal') else 'receipt') in j.events
        state='success' if success else next((s for s in ('failed','unstarted','complete') if pre+s in j.events),'unknown')
        cost=j.get(pre+state)['proof']['cost'] if state in ('failed','unstarted') else (
            (e['time']-j.events[pre+'dispatch']['time'])/1e9)
        if success:cost=(j.events[pre+'complete']['time']-j.events[pre+'dispatch']['time'])/1e9
        tables['attempt'].append(dict(stage=op,key=req['logical_key'],attempt=req['attempt'],state=state,call=req['call'],cost=cost))
    for stage in ('trial','formal'):
        for k,r in keys(stage).items():
            rec=dict(stage=stage,key=k,dataset=r['dataset'],arm='hp',seed=int(r['seed']))
            tables['registration'].append(dict(rec,source=identity(r)))
            a=j.get(stage+'/index')[k]
            tables['accepted'].append(dict(rec,source=identity(a)))
            run=safe(j.root,stage+'/runs/'+k+'/'+a['attempt'])
            result=read(run/'complete.json')
            steps=[650] if stage=='trial' else list(range(1000,10001,1000))
            need([x['iter'] for x in result['points']]==steps,'VAL points')
            for step in steps:
                p=read(run/('step-%05d'%step)/'point.json')
                tables['val'].append(dict(stage=stage,key=k,attempt=a['attempt'],step=step,point=p['point_id'],source=identity(p)))
            if stage=='trial':continue
            req,p=sources[k]
            tables['selected'].append(dict(rec,source=identity(p)))
            for name,op in [('prediction','predict'),('cider','score')]:
                if (k,op) not in publications:continue
                call,x=publications[k,op]
                ids=call['base']['ids']
                values=[t['caption'] for t in x] if op=='predict' else x['cider']['values']
                need(len(ids)==len(values),'image coverage')
                h=identity(x)
                for sample,value in zip(ids,values):
                    tables[name].append(dict(stage='formal',key=k,attempt=req['attempt'],step=p['iter'],
                        split='test',sample=sample,call=call['call'],source=h,value=value))
    if 'window/receipt' in j.events:
        tables['latency']=[x for i in range(12) for x in j.get('window/%02d/commit'%i)['rows']]
    return tables

def export(dest,tables):
    files={}
    for name,rows in tables.items():
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(SCHEMAS[name][1]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
        path=dest/(name+'.csv')
        put(path,f.getvalue().encode())
        read_csv(name,path.read_text('utf8'),rows)
        files[name]=dict(rows=len(rows),sha256=filehash(path))
    return files

def mechanisms(req,p,dest):
    row=req['row'];h=old_run(OLD,row)
    best=read(OLD/'formal'/'585aa5f418ada588'/'frozen.json')['entries'][h.parent.name]
    ref,=[q for q in read(h/'complete.json')['points'] if identity(q)==best['point_sha256']]
    a,b=[read(run/('step-%05d'%q['iter'])/'diagnostics.json') for run,q in ((Path(req['train_path']),p),(h,ref))]
    need(a.keys()==b.keys() and set(a)==set(req['base']['ids']),'diagnostics IDs')
    result=[]
    for sample in req['base']['ids']:
        x,y=a[sample],b[sample]
        need(x['changed_pixels']==y['changed_pixels'] and not x['nonfinite'] and not y['nonfinite'] and
             all(len(v[k])==8 for v in (x,y) for k in ('local_mass','global_mass','fallback_mass')),'diagnostics')
        result.append(dict(id=sample,hp=x,h=y,gate_gt_099={arm:v['gate']>.99 if v['changed_pixels'] else None
                           for arm,v in [('hp',x),('h',y)]}))
    from utils.hp_store import encode
    put(dest,encode(result))
    return dict(count=len(result),sha256=filehash(dest))

def remote_inventory(j):
    files={}
    for event in j.events.values():
        for name,h in event['files'].items():
            p=safe(j.root,name)
            files[name]=dict(root=str(j.root),remote=str(p),length=p.stat().st_size,sha256=h)
    return files

