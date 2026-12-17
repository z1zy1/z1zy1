"""Read raw attempts independently; no controller, selector or model imports."""
import csv,hashlib,json,math,io
from pathlib import Path,PurePosixPath
from decimal import Decimal as D,ROUND_HALF_UP
def h(x):return hashlib.sha256(x).hexdigest()
def obj(x):return h(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode())
def exact(x):
    if not x:raise ValueError('independent audit mismatch')
def read(p,want=None):
    exact(p.resolve()==p)
    data=p.read_bytes()
    if want:exact(h(data)==want)
    return json.loads(data)
def recompute(root,csvpath,local=False):
    path_type=PurePosixPath if local else Path
    ds=('second_cc','levir_mci');arms=('h','l1','l2','l3');seeds=(1111,2222,3333)
    metrics=['Bleu_4','METEOR','ROUGE_L','CIDEr','SPICE']
    ref=[.4375,.3377,.6942,1.2299,.2607]
    idx=read(root/'success.index.json')
    plan=read(root/'plan.lock.json',idx['plan'])
    with csvpath.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    exact(plan['rows']==rows and len(rows)==len(idx['entries'])==24)
    values={};entries={};detail=[]
    for row in rows:
        k=row['logical_key'];rec=idx['entries'][k]
        a=rec['attempt'];j=int(a[1:])
        exact(rec==read(root/'accepted'/(k+'.json')) and j>=1)
        for i in range(1,j+1):
            ad=root/'attempts'/k/('a%03d'%i)
            term=read(ad/'terminal.json')
            req=read(ad/'request.json',term['request'])
            exact(req['row']==row and req['attempt']==ad.name and req['plan_sha256']==idx['plan'] and
                  req['initial_sha']==plan['initial'][k] and term['status']==('success' if i==j else 'failed'))
        run=root/'runs'/k/a
        exact(rec['terminal']==obj(term) and rec['request']==obj(req) and rec['complete']==term['complete']
              and rec['run']==req['train_path']==str(path_type(plan['base'])/'runs'/k/a) and obj(req['config'])==req['config_digest'])
        result=read(run/'complete.json',term['complete'])
        exact(len(result['points'])==10 and result['steps']==10000 and result['lock']==obj(req))
        best=-math.inf
        for t in range(10):
            u=(t+1)*1000
            f=run/('step-%05d'%u)
            p=read(f/'point.json',rec['points'][t])
            info=read(f/'model.metadata.json')
            ident=dict(request=obj(req),key=k,attempt=a,row=row,step=u,initial=req['initial_sha'])
            exact(p==result['points'][t] and p['iter']==u and p['checkpoint']==info and info['binding']==ident and
                  p['point_id']==obj(ident) and info['step']==u and p['binding']==obj(info) and
                  p['score_path']==str(path_type(rec['run'])/f.name/'score.json'))
            if not local:exact(h((f/'model.pt').read_bytes())==info['sha256'])
            pred=read(f/'prediction.json',p['prediction_sha256'])
            s=read(f/'score.json',p['score_sha256'])
            exact(s['binding']==p['binding'] and s['metrics']==p['metrics'] and
                  s['prediction_sha256']==obj(pred) and s['scorer']==plan['scorer'] and
                  s['reference_sha256']==p['reference_sha256'] and obj([x['image_id'] for x in pred])==s['ids'])
            vals=[s['metrics'][m] for m in metrics]
            exact(all(type(x) in (float,int) and math.isfinite(x) and x>=0 for x in vals))
            utility=sum(math.log(max(x,1.e-12)/y) for x,y in zip(vals,ref))/5
            detail.append(dict(key=k,attempt=a,step=u,weight=info['sha256'],utility=utility,**s['metrics']))
            if utility>best:
                best=utility
                winner=dict(selected_point_id=p['point_id'],point_sha256=obj(p),selection_utility=best,success=rec)
                values[row['dataset'],row['arm'],int(row['seed'])]=s['metrics']
        entries[k]=winner
    exact(len(values)==24)
    order={}
    for d in ds+('combined',):
        sets=ds if d=='combined' else (d,)
        def key(a):
            def avg(m):
                return sum(sum(D(str(values[x,a,z][m])) for z in seeds)/3 for x in sets)/len(sets)
            return -avg('CIDEr').quantize(D('.001'),rounding=ROUND_HALF_UP),-avg('SPICE'),arms.index(a)
        order[d]=sorted(arms,key=key)
    return entries,order,detail


