"""Typed hand-offs. Only externally authenticated projections may enter these checks."""
from .design import FORMAL, TRIAL, HISTORY, SIZES, POINTS, canonical, digest, require
from .protocol import hex64, safe_id
from .sampling import N05_PINS


def slot(k):
    return '%s-%d'%(k.ds,k.seed)


def contract(k,proof,inventory,common,initial):
    return dict(ds=k.ds,seed=k.seed,stream=proof['stream'],plan=proof['plan'],
                inventory=inventory,common=common,initial=initial,
                n05=digest(proof['n05']) if k.ds=='C' else None)


def check_contract(k,c):
    require(set(c)==set('ds seed stream plan inventory common initial n05'.split()) and
            (c['ds'],c['seed'])==(k.ds,k.seed) and
            all(hex64(c[x]) for x in ('stream','plan','inventory','common','initial')) and
            c['n05']==(N05_PINS[k.seed] if k.ds=='C' else None),'common stream identity')


def authorized_plan(k,c,e):
    check_contract(k,c)
    require(digest(c)==e['C05.contract'] and c['stream']==e['C05.offline'] and
            (k.ds!='C' or e['N05']==c['n05']),'C05 contract')


def common_map(history):
    out = {}
    for k in HISTORY:
        if k.ds!='M':
            c = history[k.uid]['scope']['contract']
            check_contract(k,c)
            out[slot(k)] = c
    return out


def ticket(k,split,receipt,data,freeze=None):
    require(split in ('val','test') and (hex64(freeze) if split=='test' else freeze is None),
            'audit phase')
    return dict(ds=k.ds,uid=k.uid,split=split,ids=receipt['ordered'],vocab=receipt['generation_vocab'],
                reference=receipt['reference'],data=data,projection=receipt['projection'],freeze=freeze)


def verify_ticket(k,r,t):
    split,e = r['split'],r['evidence']
    require(set(t)==set('ds uid split ids vocab reference data projection freeze'.split()) and
            digest(t)==e['B04.'+split] and t['uid']==k.uid and t['ds']==k.ds and
            t['split']==split and t['ids']==r['ids'] and
            all(hex64(t[n]) for n in ('ids','vocab','reference','data','projection')),
            'input approval')
    if split=='test':
        item = r['frozen']['items'][k.uid]
        require(t['freeze']==e['G02'] and t['vocab']==item['vocab'] and
                t['data']==item['data'],'frozen vocabulary')
    else:
        require(t['freeze'] is None,'VAL phase')
    if r['role']=='score':
        require(r['reference']==t['reference'],'audited reference order or content')
    else:
        require(r['vocab']==t['vocab'] and r['data']==t['data'],'audited generation view')


def segment_check(k,obj,purpose,start,end,package,batch):
    ident,b = obj['identity'],obj['binding']
    require(ident['uid']==b['uid']==k.uid and ident['op']==b['purpose']==purpose and
            ident['batch']==b['batch']==batch and ident['package']==b['package']==package and
            ident['split']=='train' and (ident['start'],ident['step'])==(start,end) and
            (obj['start'],obj['end'])==(start,end) and type(ident['attempt']) is int and
            ident['attempt']>0 and safe_id(ident['request']) and hex64(obj['rolling']),
            'segment identity')
    expected = ([640,650] if end==650 else []) if purpose=='trial' else [end]
    require(set(obj['commits'])==set(map(str,expected)),'checkpoint inventory')
    parent = obj['restore']
    require(hex64(parent) if start else parent is None,'restore identity')
    for u in expected:
        item = obj['commits'][str(u)]
        who = item['identity']
        require(item['uid']==k.uid and item['step']==u and item['parent']==parent and
                all(who[n]==ident[n] for n in ident if n!='attempt') and
                (who['attempt']==ident['attempt'] or u==640 and 1<=who['attempt']<ident['attempt'])
                and hex64(item['state']['sha']) and ('model' in item)==(u==end),
                'checkpoint parent')
        parent = digest(item)
    require(parent==obj['parent'],'last parent')
    if end!=651:
        model = obj['commits'][str(end)]['model']
        require(hex64(model['sha']) and model['parts'],'model commitment')
        return model


def projection(obj):
    """Expose only checkpoint identities. Never export trace rows or tracker events."""
    return {n:obj[n] for n in ('identity','binding','start','end','restore','commits','parent','rolling')}


def training_link(k,r,p):
    end = r['step']
    tech = r['op']=='trialval'
    purpose = 'trial' if tech else 'formal'
    obj = p['segment']
    evidence = r['evidence']
    require(obj==projection(obj),'training projection')
    receipt = digest(obj)
    require(receipt==evidence['trial650' if tech else 'F01.segment'] and
            (tech or digest(obj['commits'][str(end)])==evidence['F02.segment']),
            'training receipt')
    model = segment_check(k,obj,purpose,0 if tech else end-1000,end,r['package'],r['batch'])
    b = obj['binding']
    require(p['proof']==dict(model,step=end) and model['sha']==r['weight'] and
            b==p['binding'] and b['config']==digest(r['configuration']) and
            b['contract']==digest(r['common'][slot(k)]),'training model binding')


def decode_rule(k):
    return digest(dict(beam=1,sample_max=1,unk=1,start=2,end=3,sep=4,
                       width=64,length=23 if k.ds=='S' else 41))


def generation(k,r,p,result,model):
    b = p['binding']
    return dict(uid=k.uid,op=r['op'],step=r['step'],purpose=b['purpose'],split='val',
                weight=r['weight'],package=r['package'],batch=r['batch'],request=r['request'],
                attempt=r['attempt'],config=b['config'],initial=b['initial'],plan=b['plan'],
                contract=b['contract'],backend=r['environment'],vocab=r['vocab'],ids=r['ids'],
                data=r['data'],decoder=decode_rule(k),model=digest(model),binding=digest(b),
                checkpoint=p['segment']['parent'],source=digest(p['segment']),
                audit=digest(p['audit']),prediction=digest(result['prediction']),
                targets=result['targets']['sha256'],count=len(result['prediction']))


def check_generation(k,g,op):
    require(set(g)==set(('uid op step purpose split weight package batch request attempt config initial '
                         'plan contract backend vocab ids data decoder model binding checkpoint source '
                         'audit prediction targets count').split()) and g['uid']==k.uid and
            g['op']==op and g['split']=='val' and g['decoder']==decode_rule(k) and
            type(g['step']) is int and g['count']==SIZES[k.ds][1] and safe_id(g['request']) and
            type(g['attempt']) is int and g['attempt']>=1 and safe_id(g['batch']) and
            ((op=='trialval' and g['purpose']=='trial' and g['step']==650 and k in TRIAL)
             or (op=='val' and g['purpose']=='formal' and g['step'] in POINTS and k in FORMAL)),
            'VAL generation identity')
    require(all(hex64(g[n]) for n in g if n not in
                'uid op step purpose split request batch attempt count'.split()),'generation hashes')


def score_link(k,r,g):
    op = 'trialval' if r['op']=='trialscore' else 'val'
    check_generation(k,g,op)
    require(digest(g)==r['evidence'][op] and
            all(g[n]==r[n] for n in ('uid','step','weight','ids','initial','plan','prediction',
                                     'package','data','batch')) and
            g['audit']==r['evidence']['B04.val'] and
            g['contract']==digest(r['common'][slot(k)]),'generation to score')


def score_summary(k,g,raw):
    from .scoring import vectors
    check_generation(k,g,'trialval' if g['purpose']=='trial' else 'val')
    require(raw['generation']==digest(g) and raw['ds']==k.ds and raw['layout']=='shared' and
            all(raw[n]==g[n] for n in ('uid','split','step','weight','prediction','ids')) and
            all(hex64(raw[n]) for n in ('dependencies','reference','e02','inputs')) and
            digest(raw['cider']['ids'])==g['ids'] and
            len(raw['cider']['values'])==g['count'],'raw scoring identity')
    require(safe_id(raw['request']) and type(raw['attempt']) is int and raw['attempt']>=1 and
            vectors(raw['cider']['ids'],raw['metrics'],raw['cider'],raw['spice'])==
            raw['spice']['original_order'],'scoring order or attempt')
    result = {n:g[n] for n in ('uid','step','weight','ids','initial','plan','data','prediction','split')}
    result.update(environment=raw['dependencies'],reference=raw['reference'],e02=raw['e02'],
                  metrics=raw['metrics'],vector=digest(raw['cider']),scoring=digest(raw),generation=g)
    return dict(result,receipt=digest(result))


def completion(row):
    """Opaque, score-free predecessor projection from a sealed score result."""
    g = row['generation']
    return dict(uid=g['uid'],step=g['step'],package=g['package'],batch=g['batch'],
                contract=g['contract'],checkpoint=g['checkpoint'],receipt=row['receipt'],
                binding=g['binding'],purpose=g['purpose'])


def predecessor(k,r,p):
    start,e = r['start'],r['evidence']
    if r['op']=='trial':
        if start:
            parent = p['main']
            segment_check(k,parent,'trial',0,650,r['package'],r['batch'])
            require(digest(parent)==e['main'] and
                    digest(parent['commits'][str(start)])==e['restore'] and
                    parent['binding']==p['binding'],'resume parent')
        elif k!=TRIAL[0]:
            prior = TRIAL[TRIAL.index(k)-1]
            require(digest(p['previous'])==e['previous_trial'],'trial order')
            prev = p['previous']
            trial_document(prior,prev,e['D04.candidate'])
            require(prev['batch']==r['batch'] and prev['package']==r['package'] and
                    prev['contract']==digest(r['common'][slot(prior)]) and
                    (prior.ds!=k.ds or prev['e02']==e['E02']),'previous trial provenance')
        return
    if not start and k==FORMAL[0]:
        return
    prior = k if start else FORMAL[FORMAL.index(k)-1]
    prev = p['previous']
    require(digest(prev)==e['previous_candidate' if start else 'previous_key'] and
            prev['purpose']=='formal' and prev['uid']==prior.uid and prev['step']==(start or 10000)
            and prev['contract']==digest(r['common'][slot(prior)]) and
            prev['batch']==r['batch'] and prev['package']==r['package'] and
            hex64(prev['receipt']) and hex64(prev['checkpoint']),'formal predecessor')
    if start:
        require(prev['checkpoint']==e['restore'] and prev['binding']==digest(p['binding']),
                'candidate restore')


def trial_document(k,d,candidate):
    require(isinstance(d,dict) and set(d)==set('uid technical candidate segments parents score generation trace binding '
                        'package batch contract e02 seal'.split()) and
            d['uid']==k.uid and d['technical']==k.uid.replace('U1-','T11-') and
            d['candidate']==candidate and len(d['segments'])==3 and len(d['parents'])==2 and
            d['seal']==digest({n:v for n,v in d.items() if n!='seal'}) and
            all(map(hex64,d['segments']+d['parents']+[d[n] for n in
                ('score','generation','trace','binding','package','contract','e02')])) and
            safe_id(d['batch']),'E03 trial document')


def technical(k,r,p):
    from .training import compare_trial
    e = r['evidence']
    a,b,c = items = [p[n] for n in ('main','from650','from640')]
    for x,start,end,name in zip(items,(0,650,640),(650,651,651),('main','from650','from640')):
        require(digest(x)==e[name],'segment source')
        segment_check(k,x,'trial',start,end,r['package'],r['batch'])
    parents = [digest(a['commits'][str(u)]) for u in (640,650)]
    require(b['restore']==parents[1] and c['restore']==parents[0] and
            a['binding']==b['binding']==c['binding'] and
            len({x['identity']['request'] for x in items})==3,'trial resume parent')
    for x in items:
        rows = x['traces']
        require(set(rows)=={str(u) for u in range(max(641,x['start']+1),x['end']+1)}
                and rows[str(x['end'])]['rolling']==x['rolling'],'trial trace endpoint')
        prev = a['rolling'] if x is b else None
        for u in range(max(641,x['start']+1),x['end']+1):
            row = rows[str(u)]
            if prev is not None:
                require(digest([prev,{n:v for n,v in row.items() if n!='rolling'}])==row['rolling'],
                        'trial rolling chain')
            prev = row['rolling']
    trace = compare_trial(*[{int(u):v for u,v in x['traces'].items()} for x in items])
    g,raw = p['generation'],p['raw']
    require(g['source']==digest(projection(a)) and g['model']==digest(p['model']) and
            g['binding']==digest(a['binding']) and g['checkpoint']==parents[1] and
            g['weight']==a['commits']['650']['model']['sha'] and
            g['contract']==digest(r['common'][slot(k)]) and g['package']==r['package'] and
            g['batch']==r['batch'] and g['purpose']=='trial' and digest(g)==e['trialval'] and
            raw['e02']==e['E02'] and digest(raw)==e['trialscore'],'trial validation')
    require(all(g[n]==a['binding'][n] for n in ('config','initial','plan','contract')) and
            all(g[n]==p['model'][n] for n in ('uid','purpose','step','weight','binding')),
            'trial model projection')
    score_summary(k,g,raw)
    d = dict(uid=k.uid,technical=r['technical'],candidate=e['D04.candidate'],
             segments=list(map(digest,items)),parents=parents,score=digest(raw),generation=digest(g),
             trace=trace,binding=g['binding'],package=r['package'],batch=r['batch'],
             contract=g['contract'],e02=raw['e02'])
    return dict(d,seal=digest(d))
