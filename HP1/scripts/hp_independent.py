"""No production selector or torch. Rebuild from supplied external plan, heads and actual bytes."""
import csv,math,hashlib
from pathlib import Path
from utils.hp_store import safe,parse,identity,need,filehash,sha

def independent(root,plan,anchor,inputs):
    need(identity(plan)==anchor and str(root)==plan['root'],'external anchor')
    store=Path(plan['store']);heads=Path(plan['heads'])
    files=sorted((store/'events').iterdir())
    prev=anchor;log={}
    need(len(files)==len(list(heads.iterdir()))>0,'independent latest')
    for n,p in enumerate(files):
        raw=p.read_bytes();record=parse(raw)
        need(record['seq']==n and record['prev']==prev and p.name=='%09d'%n and
             record['batch']==plan['batch'] and record['id'] not in log,'independent order')
        prev=sha(raw)
        need((heads/p.name).read_text()==prev,'head')
        for rel,h in record['files'].items():need(filehash(safe(root,rel))==h,rel)
        log[record['id']]=record['data']
    need(log['genesis']==plan,'plan mismatch')
    index=parse((root/'formal/success.index.json').read_bytes())
    expected=['hp_formal_%s_%d'%(d,s) for d in ('second_cc','levir_mci') for s in (1111,2222,3333)]
    need(set(index)==set(expected) and index==log['formal/index'],'keys')
    details=[];chosen={}
    for k in expected:
        prefix='formal/'+k+'/'
        dispatch=[x for x in log if x.startswith(prefix) and x.endswith('/dispatch')]
        count=0;success=None;last=None
        for d,item in enumerate(dispatch,1):
            pre=prefix+'d%03d/'%d
            need(item==pre+'dispatch' and success is None,'first')
            if pre+'cancel' in log:
                need(pre+'request' not in log,'cancel')
                continue
            count+=1
            ad=root/'formal/attempts'/k/('a%03d'%count)
            req=parse((ad/'request.json').read_bytes())
            term=parse((ad/'terminal.json').read_bytes())
            need(req==log[pre+'request'] and term==log[pre+'terminal'] and req['attempt']==ad.name and
                req['logical_key']==k and req['previous']==last and req['row']==plan['rows'][k] and
                req['row']['arm']=='hp' and req['plan_sha256']==anchor and req['base']==inputs[k],'independent request')
            last=req['call']
            if term['state']!='success':
                need(term['state'] in ('failed','unstarted') and pre+term['state'] in log,'failed proof')
                continue
            success=log[pre+'accepted']
            need(success==index[k] and success['request']==identity(req) and success['call']==last and
                 success['result']==log[pre+'complete']['result'],'acceptance')
        need(success and count>0,'no accepted')
        run=root/'formal/runs'/k/ad.name
        result=parse((run/'complete.json').read_bytes())
        need(result['steps']==10000 and len(result['points'])==10 and result['lock']==identity(req),'complete')
        best=-math.inf
        for i in range(10):
            step=(i+1)*1000
            folder=run/('step-%05d'%step)
            p=parse((folder/'point.json').read_bytes())
            bind=dict(request=identity(req),key=k,attempt=ad.name,row=req['row'],step=step,initial=inputs[k]['initial'])
            info=parse((folder/'model.metadata.json').read_bytes())
            need(p==result['points'][i] and p['iter']==step and info==p['checkpoint'] and info['binding']==bind and
                 info['path']==str(folder/'model.pt') and filehash(folder/'model.pt')==info['sha256'] and
                 p['point_id']==identity(bind) and p['score_path']==str(folder/'score.json'),'sample provenance')
            pred=parse((folder/'prediction.json').read_bytes())
            score=parse((folder/'score.json').read_bytes())
            need(score['metrics']==p['metrics'] and identity(score)==p['score_sha256'] and
                 identity(pred)==score['prediction_sha256']==p['prediction_sha256'] and
                 score['binding']==identity(info)==p['binding'] and score['scorer']==inputs[k]['scorer'] and
                 score['reference_sha256']==inputs[k]['reference'] and
                 [z['image_id'] for z in pred]==inputs[k]['ids']==score['cider']['ids'],'score linkage')
            names=['Bleu_4','METEOR','ROUGE_L','CIDEr','SPICE']
            v=[score['metrics'][n] for n in names]
            need(len(score['metrics'])==5 and all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in v),'metrics')
            u=sum(math.log(max(x,1e-12)/y) for x,y in zip(v,[.4375,.3377,.6942,1.2299,.2607]))/5
            details.append(dict(key=k,attempt=ad.name,step=step,point_id=p['point_id'],point_sha256=identity(p),
                score_path=p['score_path'],score_sha256=identity(score),weight=info['sha256'],utility=u,metrics=score['metrics']))
            if u>best:
                best=u
                chosen[k]=dict(selected_point_id=p['point_id'],point_sha256=identity(p),selection_utility=u)
    return dict(details=details,selected=chosen,ranking='NA')
