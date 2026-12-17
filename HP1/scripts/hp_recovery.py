"""Read-only local G. Only compressed trajectories and receipts required for indexed model blobs."""
import sys,json,hashlib,math,csv,gzip,statistics
from pathlib import Path,PurePosixPath
from decimal import Decimal as D
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.hp_store import safe,parse,sha,identity,filehash,need

def read(p):return parse(p.read_bytes())
def dec(x):return D(str(x))

def archive(root,remote):
    result={}
    for rel,info in remote.items():
        p=safe(root,rel)
        need(info['remote']==str(PurePosixPath(info['root'])/rel),'remote path')
        here=p.is_file()
        if here:need(p.stat().st_size==info['length'] and filehash(p)==info['sha256'],rel)
        result[rel]=dict(info,local=str(p),recovery='verified' if here else 'index-only')
    return result

def chain(root,events,heads,initial,last,files):
    log={}
    prev=initial
    for i in range(last['seq']+1):
        name='%09d'%i
        raw=safe(events,name).read_bytes()
        e=parse(raw)
        need(e['id'] not in log and e['seq']==i and e['prev']==prev and
             safe(heads,name).read_text()==sha(raw),'local event')
        if not i:need(e['id']=='genesis' and identity(e['data'])==initial,'genesis')
        for rel,h in e['files'].items():
            need(files[rel]['sha256']==h and (files[rel]['recovery']=='verified' or rel.endswith('.pt')),'local source '+rel)
        log[e['id']]=e['data'];prev=sha(raw)
    need(prev==last['sha256'] and len(log)==len(list(events.iterdir()))==len(list(heads.iterdir())),'latest')
    return log

def utility(m):
    names='Bleu_4 METEOR ROUGE_L CIDEr SPICE'.split()
    need(sorted(m)==sorted(names) and all(type(x) in (int,float) and x>=0 and math.isfinite(x) for x in m.values()),'invalid score')
    return sum(math.log(max(m[k],1e-12)/v) for k,v in zip(names,[.4375,.3377,.6942,1.2299,.2607]))/5

def stats(hp,h,l3,l2,rp,g):
    a,b,c,d,e,f=map(dec,(hp,h,l3,l2,rp,g))
    need((a-b)-(c-d)==(a-c)-(b-d) and a-e==a-b+b-e,'paired arithmetic')
    return dict(hp_h=a-b,hp_l3=a-c,I=(a-b)-(c-d),hp_RP=a-e,delta=e-f,margin=5*a-4*e-f)

def recompute(root,history,log):
    idx=log['formal/index']
    entries=log['lock/external']['entries']
    need(set(idx)==set(entries) and len(idx)==6,'index')
    old=read(history/'evidence/selected.json')+read(history/'audit/historical.json')
    ref={(r['dataset'],r['arm'],int(r['seed'])):r for r in old}
    need(len(ref)==len(old),'historical duplicate')
    values={};costs={};n=0
    for ds in ('second_cc','levir_mci'):
        costs[ds]=[]
        for seed in (1111,2222,3333):
            k='hp_formal_%s_%d'%(ds,seed)
            item=idx[k]
            f=root/'formal/runs'/k/item['attempt']
            need(identity(read(f/'lock.json'))==item['request'],'request')
            h=history/'formal/runs'/('lsce_formal_%s_h_%d'%(ds,seed))/'a001'
            roll=hashlib.sha256();u=0
            with gzip.open(f/'trajectory.jsonl.gz') as a,gzip.open(h/'trajectory.jsonl.gz') as b:
                for u,line in enumerate(a,1):
                    x=parse(line);y=parse(next(b))
                    roll.update(identity(x['common']).encode())
                    need(x['step']==u and x['common']==y['common'] and x['rolling']==y['rolling']==roll.hexdigest(),'trajectory')
                need(u==10000 and not b.readline(),'length')
            points=[]
            for step in range(1000,10001,1000):
                p=f/('step-%05d'%step)
                pt=read(p/'point.json')
                score=read(p/'score.json')
                need(pt['iter']==step and identity(score)==pt['score_sha256'] and
                     pt['prediction_sha256']==filehash(p/'prediction.json') and pt['metrics']==score['metrics'],'point')
                points.append((utility(score['metrics']),-step,pt))
            best=max(points)
            need(entries[k]['point_sha256']==identity(best[2]) and entries[k]['selection_utility']==best[0],'selection')
            calls={}
            for op in ('predict','score'):
                done=[x for x in log if x.startswith(op+'/'+k+'/') and x.endswith('/receipt')]
                need(len(done)==1,'effective calls')
                call=log[done[0][:-7]+'request']
                raw=read(root/call['run']/'result.json')
                need(identity(raw)==log[done[0]]['result'] and call['base']['point']==identity(best[2]),'effective result')
                calls[op]=raw
            need(calls['score']['prediction_sha256']==identity(calls['predict']) and
                 [x['image_id'] for x in calls['predict']]==calls['score']['cider']['ids'],'test order')
            n+=len(calls['predict'])
            costs[ds].append(read(f/'complete.json')['elapsed'])
            for field,m in [('val_metrics',best[2]['metrics']),('metrics',calls['score']['metrics'])]:
                for name,v in m.items():
                    args=[ref[ds,a,seed][field][name] for a in ('h','l3','l2','RP','G')]
                    values.setdefault('/'.join((ds,field,name)),[]).append(stats(v,*args))
    need(n==9468,'coverage')
    result={}
    for key,v in values.items():
        means={k:statistics.mean(r[k] for r in v) for k in v[0]}
        result[key]=dict(means={k:str(x) for k,x in means.items()},quality=('na' if means['delta']<=0 else
            'pass' if means['margin']>=0 else 'fail') if key.endswith('/val_metrics/CIDEr') else None)
    lat=[r for i in range(12) for r in log['window/%02d/commit'%i]['rows']]
    need(len(lat)==828 and identity(lat)==log['window/end']['end']['digest'],'window')
    policy=log['genesis']['policy']
    for i,r in enumerate(lat):
        side=i//69;pair=side//2
        need(r['arm']==('hp','h')[(side+pair)%2] and r['dataset']==('second_cc','levir_mci')[pair//3]
             and r['seed']==(1111,2222,3333)[pair%3] and r['section']==('warm' if i%69<5 else 'measure')
             and r['session']==policy['session'] and r['end']>r['start'],'timing order')
        if i:need(0<=r['start']-lat[i-1]['end']<=policy['sample' if i%69 else 'swap' if i%138 else 'pair'],'timing gap')
    return dict(comparisons=result,train_seconds={d:sum(x) for d,x in costs.items()},predictions=n,
                median={d:str(statistics.median(dec(x['model_ms']) for x in lat if x['section']=='measure'
                    and x['arm']=='hp' and x['dataset']==d)) for d in costs})

if __name__=='__main__':
    root,history,events,heads,trust,manifest=[Path(x).resolve() for x in sys.argv[1:]]
    anchor=read(trust)
    need(filehash(manifest)==anchor['manifest'],'inventory identity')
    files=archive(root,read(manifest))
    log=chain(root,events,heads,anchor['anchor'],anchor['latest'],files)
    print(json.dumps(dict(files=files,results=recompute(root,history,log)),ensure_ascii=False))

