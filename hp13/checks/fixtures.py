"""Fictional, deterministic handoffs. No job, decoder, scorer, data source or updates."""
from types import SimpleNamespace as NS
from .. import lineage as l, evaluation as ev, storage
from ..design import FORMAL,HISTORY,TRIAL,POINTS,SIZES,digest
from ..sampling import N05_PINS

H = digest('fixture')


def shared(k):
    return dict(ds=k.ds,seed=k.seed,stream=digest(['stream',k.seed,k.ds]),plan=H,
                inventory=H,initial=H,common=H,n05=N05_PINS[k.seed] if k.ds=='C' else None)


def common():
    return {l.slot(k):shared(k) for k in FORMAL}


def histories():
    rows = {}
    for k in HISTORY:
        sc = dict(common=H,boundaries=H,schedule=H,extra=H,stream=H) if k.ds=='M' else dict(contract=shared(k))
        v = dict(uid=k.uid,step=k.old_step,scope=sc,weight=digest(k.uid),evidence=digest(k))
        rows[k.uid] = dict(v,decision=digest(v))
    return rows


def ident(k,start,end,role):
    return dict(uid=k.uid,op=role,start=start,step=end,request='q-'+k.uid+'-'+str(start),
                split='train',batch='fiction',attempt=1,package=H)


def segment(k,start,end,role='trial',parent=None):
    i = ident(k,start,end,role)
    b = dict(uid=k.uid,batch=i['batch'],package=H,purpose=role,contract=digest(shared(k)),
             plan=H,initial=H,config=digest({}),stream=shared(k)['stream'])
    commits = {}
    last = parent
    for u in ([640,650] if end==650 else [] if end==651 else [end]):
        item = dict(uid=k.uid,step=u,identity=i,parent=last,state=dict(sha=digest([i,u])))
        if u==end:
            item['model'] = dict(sha=digest([i,'weight']),parts=H,step=u)
        commits[str(u)] = item
        last = digest(item)
    fields = 'before after grad adam scheduler rng inputs cursor forward loss lr branch loader rolling'
    rows = {str(u):dict(dict.fromkeys(fields.split(),digest([k,u])),step=u)
            for u in range(max(start+1,641),end+1)} if role=='trial' else {}
    rolling = H
    if role=='trial':
        # Link synthetic metadata only. Zero model, RNG or optimizer state.
        for u in range(641,end+1):
            item = dict(dict.fromkeys(fields.split(),digest([k,u])),step=u)
            del item['rolling']
            rolling = digest([rolling,item])
            if str(u) in rows:
                rows[str(u)]['rolling'] = rolling
    return dict(identity=i,binding=b,start=start,end=end,commits=commits,restore=parent,
                parent=last,rolling=rolling,traces=rows)


def val(k,a,scale=1.):
    n = SIZES[k.ds][1]
    ids = list(range(n))
    prediction = ['']*n
    step = a['end']
    model = a['commits'][str(step)]['model']
    b = a['binding']
    r = dict(uid=k.uid,op='val' if step!=650 else 'trialval',weight=model['sha'],step=step,
             batch='fiction',package=H,attempt=1,request='v-'+k.uid+'-'+str(step),ids=digest(ids),
             environment=H,vocab=H,data=H,configuration={},common=common(),evidence={})
    targets = dict(rows=[k.uid,step],sha256=digest([k.uid,step]))
    result = dict(prediction=prediction,targets=targets)
    loaded = dict(uid=k.uid,weight=model['sha'],step=step,binding=digest(b),purpose=b['purpose'])
    p = dict(binding=b,audit={},segment=l.projection(a),proof=model)
    g = l.generation(k,r,p,result,loaded)
    raw = dict(uid=k.uid,ds=k.ds,step=step,split='val',weight=g['weight'],ids=g['ids'],
               generation=digest(g),reference=H,dependencies=H,e02=H,layout='shared',inputs=H,
               prediction=g['prediction'],cider=dict(ids=ids,values=[scale*ev.BASE[3]]*n),
               metrics={name:scale*v for name,v in zip(ev.METRICS,ev.BASE)})
    vals = [scale*ev.BASE[4]]*n
    raw.update(request='score',attempt=1,
               spice=dict(input=ids,output=ids,java=ids,values=vals,mapped=vals,original_order=vals))
    return g,raw,r,p,loaded,targets


def artifact(k,t,scale=1.):
    a = segment(k,t-1000,t,'formal',None if t==1000 else H)
    g,raw,*_ = val(k,a,scale)
    return dict(generation=g,raw=raw)


def candidate(k,t,scale=1.):
    x = artifact(k,t,scale)
    return l.score_summary(k,x['generation'],x['raw'])


def reload_proof(k,row):
    g = row['generation']
    m = dict(uid=k.uid,weight=g['weight'],step=g['step'],binding=g['binding'],purpose='formal')
    return dict(uid=k.uid,step=row['step'],weight=row['weight'],model=m,generation=digest(g),
                proof=g['targets'],backend=g['backend'])


def trial(k,candidate):
    a = segment(k,0,650)
    b = segment(k,650,651,parent=a['parent'])
    c = segment(k,640,651,parent=digest(a['commits']['640']))
    g,raw,_,_,model,_ = val(k,a)
    p = dict(main=a,from650=b,from640=c,generation=g,raw=raw,model=model)
    e = dict(main=digest(a),from650=digest(b),from640=digest(c),trialval=digest(g),
             trialscore=digest(raw),E02=H)
    e['D04.candidate'] = candidate
    r = dict(package=H,batch='fiction',technical=k.uid.replace('U1-','T11-'),evidence=e,common=common())
    return r,p


def trials(candidate):
    return {k.uid:l.technical(k,*trial(k,candidate)) for k in TRIAL}
