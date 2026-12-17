"""Historical identity checks. Only provisioned production review may inspect weight bytes."""
from pathlib import Path
from utils.hp_audit import V,old_run,read,stream
from utils.hp_protocol import matrix,CODE,config,scope
from utils.hp_store import need,filehash,identity,safe,put,encode,inventory
from utils.lsce_protocol import select,ROOT as OLD,P0
from utils.hp_analysis import BLIND
import sys,os,subprocess

ANCHORS={'formal/plan.lock.json':'9d03696807fc32360dece648927cfd71b3afdcaa00f1b125f7aed2eecc0d6232',
'formal/frozen.json':'3704ac2b0cb3ac3263437ab3abe0c6b461240e27ad23eab7766c4a66530065bd',
'formal/test.lock.json':'b4bf4f2b8343e9f026e2884bf53e8bd74819a813cba34cbc1b6ecddc898a9379',
'audit/references.lock.json':'94b3cd5e853da24fe485cb9711be6e8824265bb219f1fd309b42b404b99d1272',
'evidence/lsce_report.json':'6b8a3eb688328decd0ef179508f3dc30d90da2db3a81cf8a3e4168f48fd73e12'}
def folder(old,section):return old/section/V if old==OLD else old/section

def historical(old,physical=False):
    from utils.p0_report import checked_values
    for name,h in ANCHORS.items():
        d,n=name.split('/')
        need(filehash(folder(old,d)/n)==h,n)
    form=folder(old,'formal');audit=folder(old,'audit');ev=folder(old,'evidence')
    frozen=read(form/'frozen.json');test=read(form/'test.lock.json')
    need(frozen['entries']==test['entries'] and len(test['entries'])==24,'old lock')
    need(filehash(audit/'historical.json')==read(audit/'references.lock.json')['historical'] and
         filehash(ev/'selected.json')==read(ev/'done.json')['selected'],'historic tables')
    result={}
    for i,row in enumerate(matrix('trial')+matrix('formal')):
        run=old_run(old,row)
        req=read(run/'lock.json')
        k=req['logical_key']
        complete=read(run/'complete.json')
        count=sum(1 for _ in stream(run,req))
        points=complete['points']
        need([p['iter'] for p in points]==([650] if i<2 else list(range(1000,10001,1000))),'H steps')
        for p in points:
            f=run/('step-%05d'%p['iter'])
            need(p==read(f/'point.json') and filehash(f/'eval.json')==p['evaluation'] and
                 filehash(f/'score.json')==p['score_sha256'] and filehash(f/'prediction.json')==p['prediction_sha256'],'H artifacts')
            trace=read(f/'eval.json')
            need(identity([trace['generator_before'],trace['generator_after'],trace['consumption'],trace['rng_before'],trace['rng_before']])==p['validation_stream'],'H VAL stream')
            score=read(f/'score.json')
            ids=[z['image_id'] for z in read(f/'prediction.json')]
            need(score['metrics']==p['metrics'] and score['ids']==identity(ids) and
                 score['prediction_sha256']==p['prediction_sha256'] and score['scorer']==req['scorer'],'H score')
            checked_values(score['cider'],score['metrics']['CIDEr'],ids)
            if physical:
                need(old==OLD and filehash(safe(f,'model.pt'))==p['checkpoint']['sha256'],'H weight')
        rec=dict(steps=count,rolling=complete['rolling'],val=len(points),request=identity(req),
                 initial=req['initial_sha'],optimizer=filehash(run/'optimizer.json'),weights_verified=physical)
        if i<2:
            probe=read(run/'post_val_probe.json')
            need(probe['branches'][0]['report']==probe['branches'][1]['report'],'H probe')
        else:
            lock=test['entries'][k]
            best=select(points)
            need(all(lock[x]==v for x,v in best.items()) and lock['success']==read(form/'accepted'/(k+'.json')),'H freeze')
            chosen,=[p for p in points if p['point_id']==best['selected_point_id']]
            target=form/'evaluations'/k/req['attempt']
            request=read(target/'request.json');score=read(target/'score.json')
            ids=[r['image_id'] for r in read(target/'prediction.json')]
            need(request['model']==chosen['checkpoint']['sha256'] and request['point']==identity(chosen)
                 and score['prediction_sha256']==filehash(target/'prediction.json') and request['ids']==identity(ids)
                 and score['scorer']==req['scorer'] and score['reference_sha256']==request['reference']
                 and filehash(target/'score.json')==read(target/'complete.json')['score_sha256'],'H TEST')
            checked_values(score['cider'],score['metrics']['CIDEr'],ids)
            rec.update(step=chosen['iter'],test=len(ids),weight=request['model'])
        result[row['logical_key']]=rec
    need([x['step'] for x in result.values() if 'step' in x]==[10000,10000,9000,8000,10000,9000],'selection')
    return result

def invariants(a,b):
    need(a.keys()==b.keys(),'input schema')
    for k in a:
        if k not in ('samples','transform_sha256','audit_sha256'):need(a[k]==b[k],k)
    need(len(a['samples'])==len(b['samples']),'size')
    for x,y in zip(a['samples'],b['samples']):
        need(x.keys()==y.keys() and all(x[k]==y[k] for k in x if k!='archive'),'sample')
        if x['split']=='test':need('archive' not in x,'early TEST')
        else:
            for v in (x['archive'],y['archive']):
                p=Path(v['path'])
                need(filehash(p)==v['sha256'] and filehash(p.with_suffix('.json'))==v['receipt_sha256'],'archive')
            need(all(x['archive'][k]==y['archive'][k] for k in x['archive'] if k not in ('path','receipt_sha256')),'shard')
    return dict(before=identity(a),after=identity(b),old=[a['transform_sha256'],a['audit_sha256']],
                current=[b['transform_sha256'],b['audit_sha256']])

def cpu(j,authorize):
    import torch
    from scripts.lsce_inputs import audit
    from utils.lsce_engine import build
    from utils.hp_protocol import initial
    need(not torch.cuda.is_available() and os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__,'CPU')
    root=safe(j.root,'cpu')
    need(not root.exists(),'CPU already started')
    root.mkdir()
    cmd=[sys.executable,'-B','-m','unittest','discover','-s','tests','-v']
    with (root/'tests.log').open('xb') as f:
        rc=subprocess.run(cmd,cwd=CODE,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,TMPDIR=str(root))).returncode
    log=(root/'tests.log').read_text()
    need(rc==0 and 'OK' in log and 'skipped' not in log.lower() and all(p.stem+'.' in log for p in (CODE/'tests').glob('test_*.py')),'regression')
    matches={}
    for r in matrix('trial'):
        ds=r['dataset']
        cfg=config(r,root/r['logical_key'])
        with scope(cfg,'cpu',authorize):
            audit(ds,root,P0/'material/168a42881f0eba5a',cfg=cfg)
        before=folder(OLD,'cpu')/(ds+'.json')
        need(filehash(before)==read(folder(OLD,'formal')/'plan.lock.json')['inputs'][ds],'old input')
        matches[ds]=invariants(read(before),read(root/before.name))
    inits={}
    for r in matrix('formal'):
        cfg=config(r,root/r['logical_key'])
        h=old_run(OLD,r)
        with scope(cfg,'cpu',authorize):
            models=build(cfg,'cpu')
            initial(models,read(h/'initial.json'),read(h/'optimizer.json'))
            inits[r['logical_key']]=identity(models[0].lsce_initial)
    imported={n:filehash(Path(m.__file__)) for n,m in list(sys.modules.items()) if getattr(m,'__file__',None) and Path(m.__file__).is_file()}
    authorize()
    j.publish('cpu','cpu/PASS.json',dict(version=j.plan['execution'],inputs=matches,initial=inits,cmd=cmd,exit=rc,imports=imported,files=inventory(root)))
