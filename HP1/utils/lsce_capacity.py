import os,time,shutil,math
from utils.lsce_ledger import *
G=1<<30
def physical(path):
    files=[x.stat() for x in path.rglob('*')]
    unique={(s.st_dev,s.st_ino):s for s in files}
    return [sum(s.st_blocks*512 for s in unique.values()),len(unique)]
def forecast(base):
    out={}
    for r in matrix('trial'):
        entry=read(base/'accepted'/(r['logical_key']+'.json'))
        run=Path(entry['run'])
        ds=r['dataset'];second=ds=='second_cc'
        full=read(run/'complete.json')
        p=full['points'][0]
        point=run/'step-00650'
        total,n=physical(run)
        snapshot,nv=physical(point)
        probe=(run/'pre_val.pt').stat().st_blocks*512
        track=(run/'trajectory.jsonl.gz').stat().st_blocks*512
        fixed=total-snapshot-probe-track
        test=math.ceil((snapshot-(point/'model.pt').stat().st_blocks*512)*(1227/1190 if second else 1929/1333)*2)
        persistent=2*fixed+math.ceil(1.25*track*10000/650)+10*snapshot+test+(16<<20)
        timing=p['timing']
        updates=[json.loads(x) for x in (run/'resources.jsonl').read_text().splitlines() if '"update"' in x]
        stable=(updates[-1]['elapsed']-updates[-2]['elapsed'])/100
        update=(updates[-1]['elapsed']-full['startup'])/600
        train=full['startup']+max(update,stable)*10000+10*sum(timing.values())
        singleton=read(run/'singleton_probe.json')
        single=singleton.get('wall_seconds',.25)
        out[ds+'_'+r['arm']]=dict(bytes=persistent,inodes=n+10*nv+100,total=total,step=track/650,fixed=fixed,
            snapshot_val=snapshot,probe=probe,test_estimate=test,train_seconds=train,stable=stable,
            test_seconds=single*(1227 if second else 1929)+timing['score'],latency_seconds=single*69)
    return out
def admit(stage,remaining,est=None,temporary=0):
    d={}
    if stage=='trial':
        size=len(remaining)*G+2*G;files=10000;fail=2*G
    else:
        jobs=[est[r['dataset']+'_'+r['arm']] for r in remaining]
        size=sum(x['bytes'] for x in jobs)+2*G
        files=sum(x['inodes'] for x in jobs)+10000
        fail=max([x['bytes'] for x in jobs]+[G])
    for mount,needed,count,extra,temp,safety in [(ROOT,size,files,fail,temporary,12*G),
            (Path('/tmp'),G,2000,G,2*G,G),(Path('/dev/shm'),12*G,5000,G,2*G,2*G)]:
        fs=os.statvfs(str(mount))
        free=fs.f_bavail*fs.f_frsize
        if mount==ROOT:row=capacity(free,fs.f_favail,needed,count,temp,extra,2000)
        else:
            required=needed+extra+temp+safety
            check(free>=required and fs.f_favail>count+5000,('mount',mount,free,required))
            row=dict(available=free,required=required,inodes=fs.f_favail,required_inodes=count+5000)
        d[str(mount)]=dict(row,device=mount.stat().st_dev,persistent=needed,failure=extra,safety=safety)
    return dict(mounts=d,remaining=len(remaining),time=time.time(),forecast=est)

