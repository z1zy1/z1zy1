"""Business handlers; the only external entry is dispatch.execute(grant)."""
import contextlib
import gzip
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import evaluation, sampling, storage, training, lineage
from .design import WIDTH, SIZES, SWITCH, canonical, digest, require, sha
from .model import Model
from .pixels import project, read_pair
from .protocol import boundary, hex64
from utils.seed import seed_worker, seed_everything, capture_rng_state, restore_rng_state


def source(run, name, expected):
    raw = boundary(run.view,name).read_bytes()
    require(sha(raw)==expected,'signed projection')
    return raw


def plan(run,p):
    """Only the sampling role sees the TRAIN-only label projection."""
    key = run.key
    train,tokens = p['train'],p['tokens']
    require(digest([train,tokens])==run.req['evidence']['B04.labels'],'TRAIN labels')
    n05 = p.get('n05')
    if key.ds=='C':
        sampling.verified_n05(n05,key.seed)
        require(digest(n05)==run.req['evidence']['N05'],'loader provenance')

    def history():
        if key.ds=='S':
            import io
            data = source(run,'r6.jsonl.gz',p['trajectory'])
            return (json.loads(line) for line in gzip.GzipFile(fileobj=io.BytesIO(data)))

    candidate = list(sampling.candidate_batches(key,train,n05=n05,trajectory=history()))
    proof = sampling.verify_plan(key,train,tokens,candidate,n05=n05,
                                 trajectory=history(),anchors=p.get('anchors'))
    inventory,positive = p['inventory'],p['positive']
    require(len(inventory)==len(positive)==len(train) and all(type(x) is bool for x in positive)
            and digest(inventory)==run.req['data'] and
            digest([key.ds,inventory,positive])==run.req['evidence']['B04.coverage'],'coverage source')
    first = next((u for u,b in enumerate(candidate,1) if any(positive[i] for i,_ in b['refs'])),None)
    run.guard()
    # Only the isolated supervisor reads the complete release. Prefetch has IDs only.
    reg = p['registration']
    from .checkpoints import c04_digest
    require(reg['uid']==key.uid and c04_digest(reg)==run.req['evidence']['C04'],'plan registration')
    contract = lineage.contract(key,proof,run.req['data'],reg['common'],reg['initial'])
    lineage.check_contract(key,contract)
    schedule = {str(u):batch['ids'] for u,batch in enumerate(candidate,1)}
    storage.record(run.work/'schedule.json',schedule,run.guard)
    with gzip.open(run.work/'released.jsonl.gz','xb') as stream:
        for u,batch in enumerate(candidate,1):
            if u%100==1:
                run.guard()
            rows = sampling.release(key,proof,u,batch,train,tokens)
            stream.write(canonical([batch,rows])+b'\n')
    return dict(proof=proof,contract=contract,schedule=digest(schedule),first_nonempty=first,coverage=digest([proof['stream'],first]))


def verify_assets(key,assets,inventory,expected):
    require(len(inventory)==SIZES[key.ds][0] and digest(inventory)==expected and assets,
            'training inventory')
    for name,item in assets.items():
        i = item['index']
        require(type(i) is int and 0<=i<len(inventory) and name==item['id'] and
                set(item)=={'id','index','global_index','split','ds','assets'} and
                item['ds']==key.ds and item['split']=='train' and digest(item)==inventory[i],
                'unverified training assets')


def verify_release(key,proof,u,entry):
    batch,rows = entry
    require(batch['step']==u and digest(entry)==proof['batch_hashes'][str(u)]
            and [r['id'] for r in rows]==batch['ids'] and key.seed==proof['seed']
            and key.ds==proof['ds'], 'wrong release or slot')
    return rows


def pair(key,root,item):
    features,ids = read_pair(key,root,item)
    sem = project(key,ids,np.ones_like(ids,bool))
    return dict(before=torch.from_numpy(features[0]),after=torch.from_numpy(features[1]),semantic=sem)


class Features:
    """Prefetch image pairs only. Workers never receive rows, slots or a grant."""
    def __init__(self,key,root,assets,schedule,steps):
        self.key,self.root,self.assets = key,root,assets
        self.batches = [schedule[str(u)] for u in steps]

    def __len__(self):
        return len(self.batches)

    def __getitem__(self,index):
        names = self.batches[index]
        out = torch.utils.data.dataloader.default_collate(
            [pair(self.key,self.root,self.assets[name]) for name in names])
        return dict(out,ids=names)


def attach(run,p,u,features):
    from .release import current
    run.guard()
    entry = current(run,p,u)
    rows = verify_release(run.key,p['proof'],u,entry)
    require(features['ids']==[r['id'] for r in rows] and
            all(all(r[n]==p['assets'][r['id']][n] for n in ('index','global_index')) for r in rows),
            'current TRAIN batch')
    out = dict(features,draw=torch.tensor([[r['index'],r['global_index'],r['slot']] for r in rows]))
    for name in ('tokens','target','mask'):
        out[name] = torch.tensor([r[name] for r in rows])
    return out


def cuda_batch(raw):
    out = {}
    for k,v in raw.items():
        if k=='semantic':
            v = {n:t.cuda() for n,t in v.items()}
        elif k not in ('draw','ids'):
            v = v.cuda()
        out[k] = v
    return out


def configuration(key, requested, model):
    """Compare the signed request to effective constructor fields and tensors."""
    from .model import config
    cfg = config(key)
    actual = dict(uid=model.key.uid, dataset=cfg.data.dataset, seed=cfg.train.seed,
                  switches=list(SWITCH[model.key.arm]), width=WIDTH[model.key.ds],
                  workers=8, batches=[32,64,1], seq_per_img=1, vocab=model.speaker.vocab_size,
                  length=model.speaker.seq_length, data_classes=cfg.data.num_semantic_classes,
                  classes=[model.detector.semantic_embedding.num_embeddings,
                           model.detector.semantic_cross_fusion.class_embedding.num_embeddings])
    require(canonical(actual)==canonical(requested) and actual['uid']==key.uid,
            'requested/effective model drift')
    return actual


def registration(run,p,model):
    from .checkpoints import check_initial
    request = run.req['configuration']
    actual = configuration(run.key,request,model)
    reg = check_initial(model,p['historical_initial'])
    return dict(reg,requested=request,actual=actual,
                order=[k for k,_ in model.named_parameters()],
                buffers=[k for k,_ in model.named_buffers()])


def initial(run,p):
    run.guard()
    model = Model(run.key,run.req['switches'])
    return registration(run,p,model)


def train_context(run,p):
    key,req = run.key,run.req
    run.guard()
    proof = p['proof']
    require(sampling.validate_plan(key,proof)==req['evidence']['C05.offline'],'sampling approval')
    if key.ds=='C':
        require(digest(proof['n05'])==req['evidence']['N05'],'N05')
    mode = training.configure()
    require(digest(mode)==req['environment'],'training backend')
    seed_everything(key.seed)
    model = Model(key,req['switches'])
    reg = registration(run,p,model)
    from .checkpoints import c04_digest
    from .release import validate
    require(c04_digest(reg)==req['evidence']['C04'],'initial approval')
    validate(run,p)
    contract = lineage.contract(key,proof,req['data'],reg['common'],reg['initial'])
    require(contract==p['contract'],'registered common plan')
    binding = dict(batch=req['batch'],uid=key.uid,package=req['package'],data=req['data'],
                   plan=proof['plan'],stream=proof['stream'],initial=reg['initial'],
                   config=digest(reg['actual']),contract=digest(contract),environment=req['environment'],purpose=req['op'])
    require(binding==p['binding'],'training identity')
    return mode,model,binding


def segment(run,p):
    mode,model,binding = train_context(run,p)
    r = run.req
    start,end = (640 if run.resume_commit else r['start']),r['step']
    steps = list(range(start+1,end+1))
    engine = training.Engine(model.cuda(),binding,mode,r['op'],run.issue())
    commits,traces = {},{}
    if run.resume_commit:
        storage.restore_local(engine,run)
        commits['640'] = run.resume_commit
    elif start:
        storage.restore(engine,run,p['restore'])
    data = Features(run.key,run.view,p['assets'],p['schedule'],steps)
    loader = DataLoader(data,batch_size=None,num_workers=8,generator=engine.loader,
                        worker_init_fn=seed_worker if run.key.ds=='C' else None)
    def batches():
        for u,cpu in zip(steps,loader):
            yield cuda_batch(attach(run,p,u,cpu))

    def save(u,state,pure):
        proof = storage.checkpoint(run,u,state,pure)
        obj = json.loads(boundary(run.work,'%05d.committed'%u).read_bytes())
        require(digest(obj)==proof,'checkpoint publication')
        commits[str(u)] = obj
        return proof

    path = run.work/'trajectory.jsonl.gz'
    with gzip.open(path,'xb') as log:
        for row in run.resume_rows:
            log.write(canonical(row)+b'\n')

        def observe(u,row):
            if p.get('committed_prefix') and u<=p['committed_prefix']['end']:
                require(digest(row)==p['committed_prefix']['hashes'][str(u)],'replay divergence')
            if r['op']=='trial' and u>=641:
                traces[str(u)] = row
            log.write(canonical(row)+b'\n')
            if u in (640,650) or u==end:
                log.flush()
        result = engine.segment(start,end,batches(),observe,save)
        obj = dict(result,start=r['start'],identity=storage.physical(r),binding=binding,commits=commits,
                   traces=traces,restore=r['evidence']['restore'] if r['start'] else None)
        storage.stage_segment(run,obj)
    return storage.finish_segment(run,obj,path)


def supplement_steps(ds,first):
    require(first is None or type(first) is int and 1<=first<=10000,'first positive')
    tail = (SIZES[ds][0]+31)//32
    return sorted({u for u in (first,tail) if u is not None and u>2})


def compare(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        require(set(a)==set(b),path+' fields')
        for name in a:
            compare(a[name],b[name],path+'/'+name)
    else:
        require(canonical(a)==canonical(b),'first divergence '+path)


def actions(key,proof,extra):
    return [dict(uid=key.uid,route=route,step=u,kind='update' if u<=2 else 'forward',
                 batch=proof['batch_hashes'][str(u)],stream=proof['stream'])
            for u in [1,2]+extra for route in ('old','new')]


def measure(run,action,count,call):
    run.guard()
    tag = '%05d-%s'%(action['step'],action['route'])
    intent = dict(action,attempt=run.req['attempt'],request=run.req['request'],pairs=count)
    storage.record(run.work/(tag+'.intent'),intent,run.guard)
    try:
        value = call()
    except BaseException:
        # The action may already have consumed all or part of its allowance.
        storage.record(run.work/(tag+'.uncertain'),intent,lambda:None)
        raise
    storage.record(run.work/(tag+'.done'),dict(intent,result=digest(value)),lambda:None)
    run.guard()
    return value


def compatibility(run,p):
    from .legacy import Reference
    key = run.key
    mode,model,binding = train_context(run,p)
    initial = training.fingerprint(model.state_dict())
    first = p['first_nonempty']
    require(digest([p['proof']['stream'],first])==run.req['evidence']['coverage'],'coverage evidence')
    extra = supplement_steps(key.ds,first)
    require(extra==run.req['supplements'],'supplement order')
    run.extra = set(extra)
    data = Features(key,run.view,p['assets'],p['schedule'],[1,2]+extra)
    permits = iter(p['actions'])
    rng = capture_rng_state()
    def engine(route,supplement=None):
        permit = run.issue(route,supplement)
        current = Reference(key,permit) if route=='old' else Model(key,SWITCH[key.arm])
        require(training.fingerprint(current.state_dict())==initial,'reference initial')
        return training.Engine(current.cuda(),binding,mode,'compat',permit)

    def pair_check(engines,states,batch,step,forward):
        outputs = []
        for i,e in enumerate(engines):
            restore_rng_state(states[i])
            op = next(permits)
            require(op['route']==e.permit.route and op['step']==step and
                    op['kind']==('forward' if forward else 'update'),'action order')
            row = measure(run,op,len(batch['ids']),
                          lambda:e.forward(batch) if forward else e.step(batch,step))
            states[i] = capture_rng_state()
            outputs.append(row)
        try:
            compare(*outputs,path=key.uid+'/%d'%step)
        except ValueError as exc:
            storage.record(run.work/'divergence.json',dict(uid=key.uid,step=step,reason=str(exc),
                           inputs=digest(batch['ids']),old=digest(outputs[0]),new=digest(outputs[1])),run.guard)
            raise
        return outputs[0]

    try:
        engines = [engine('old'),engine('new')]
        states = [rng,rng]
        rows = [pair_check(engines,states,cuda_batch(attach(run,p,i+1,data[i])),i+1,False) for i in range(2)]
        del engines
        require(next((i for i,v in enumerate(rows,1) if v['nonempty']),None)
                ==(first if first in (1,2) else None),'first nonempty')
        more = []
        for index,u in enumerate(extra,2):
            batch = cuda_batch(attach(run,p,u,data[index]))
            row = pair_check([engine('old',u),engine('new',u)],[rng,rng],batch,u,True)
            require(u!=first or row['nonempty']>0,'supplement miss')
            more.append(dict(step=u,trace=row))
            del batch
        return dict(uid=key.uid,contract=p['contract'],actions=p['actions'],initial=binding['initial'],plan=binding['plan'],
                    backend=digest(mode),old_source=p['old_source'],updates=rows,
                    supplement=more,compared=True,first_nonempty=first)
    finally:
        restore_rng_state(rng)


def generation_rows(key,split,rows):
    expected = {'id','ds','split','index','assets','global_index'}
    ids = []
    for i,row in enumerate(rows):
        require(set(row)==expected and row['ds']==key.ds and row['split']==split
                and row['index']==i,'generation view')
        require(all(set(entry)=={'id','phase','file','bytes','sha256'} for entry in row['assets'].values()),
                'asset projection')
        ids.append(row['id'])
    require(len(ids)==len(set(ids))==SIZES[key.ds][1 if split=='val' else 2],'generation order')
    return ids


class OrderedPairs:
    """Immutable validation/test projections, never references."""
    def __init__(self,key,root,rows):
        self.key,self.root,self.rows = key,root,rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row = self.rows[i]
        return dict(pair(self.key,self.root,row),ids=row['id'])


def windows(ds,ids,op,start=0):
    if op=='reload':
        return [list(range(i//64*64,i//64*64+len(names)))
                for i,names in evaluation.reload_batches(ds,ids)]
    width = 1 if op=='test' else 64
    require(0<=start<=len(ids) and (op=='test' or not start),'generation cursor')
    return [list(range(i,min(i+width,len(ids)))) for i in range(start,len(ids),width)]


def temperature(before,after,previous):
    import math
    require(math.isfinite(before) and math.isfinite(after) and before==previous and
            after==float(torch.tensor(before,dtype=torch.float32).clamp(.001,.5)),
            'in-memory temperature')


def generate(run,p):
    from .checkpoints import load_model
    from .reuse import val_signature,compare_val
    req,key = run.req,run.key
    op = req['op']
    ids = generation_rows(key,req['split'],p['rows'])
    words = {int(k):v for k,v in p['words'].items()}
    require(len(words)==(956 if key.ds=='S' else 860) and digest(ids)==req['ids']
            and digest(p['words'])==req['vocab'],'vocabulary or ID order')
    run.guard()
    mode = training.configure(op=='test')
    require(digest(mode)==req['environment'],'generation backend')
    model = Model(key,req['switches'])
    configuration(key,req['configuration'],model)
    purpose = {'trialval':'trial','compatval':'compatval'}.get(op,'formal')
    expected = dict(uid=key.uid,step=req['step'],purpose=purpose,
                    weight=req['weight'],binding=p['binding'])
    path = boundary(run.view,'model.pt')
    proof = load_model(model,path,p['proof'],expected)
    model.cuda().eval()
    temp = []
    def projected(start=0):
        run.guard()
        intervals = windows(key.ds,ids,op,start)
        offset = 101 if key.ds=='S' else (303 if op=='test' else 202)
        generator = torch.Generator().manual_seed(key.seed+offset)
        view = OrderedPairs(key,run.view,p['rows'])
        loader = DataLoader(view,batch_sampler=intervals,num_workers=8,generator=generator,
                            worker_init_fn=seed_worker if key.ds=='C' else None)
        for indices,batch in zip(intervals,loader):
            require(batch['ids']==[ids[i] for i in indices],'generation order')
            yield indices,batch

    @torch.no_grad()
    def decode(batch):
        run.guard()
        if op!='test' and not temp:
            storage.generation_intent(run)
        x = cuda_batch(batch)
        t = float(model.detector.temp)
        z = model.detector(x['before'],x['after'],x['semantic'])[0]
        after = float(model.detector.temp)
        temperature(t,after,temp[-1][1] if temp else proof['temperature'])
        temp.append([t,after])
        return evaluation.greedy(model.speaker,z,words)

    if op=='test':
        binding = storage.test_binding(req)
        with contextlib.closing(storage.Journal(run.out/'predictions.sqlite',binding,ids,
                                              req['attempt'],run.guard)) as journal:
            for indices,batch in projected(journal.count):
                i, = indices
                journal.begin(i)
                row, = decode(batch)
                journal.commit(i,ids[i],row)
            require(sha(path.read_bytes())==req['weight'],'disk model drift')
            storage.seal_context(run,dict(model=proof,temperature=temp))
            seal,pred,rows = journal.seal()
        storage.record(run.work/'events.json',rows,run.guard)
        result = dict(seal=seal,prediction=pred)
    elif op=='reload':
        batches = [(batch['ids'],decode(batch)) for _,batch in projected()]
        result = dict(proof=evaluation.verify_reload(key.ds,ids,p['targets'],batches),
                      weight=req['weight'],step=req['step'],uid=key.uid,
                      generation=digest(p['generation']),backend=req['environment'])
        require(digest(proof)==p['generation']['model'],'loaded model drift')
    else:
        rows = []
        for _,batch in projected():
            rows.extend(decode(batch))
        require(len(rows)==len(ids),'incomplete output')
        texts = [r['text'] for r in rows]
        if op=='compatval':
            sig = val_signature(key.ds,ids,texts,p['serializer'],[r['buffer'] for r in rows])
            result = dict(current=sig,origin=p['origin'],backend=digest(mode),original=p['original'],level=compare_val(p['original'],sig))
        else:
            result = dict(targets=evaluation.targets(key.ds,ids,rows),
                          prediction=[dict(image_id=i,caption=t) for i,t in zip(ids,texts)])
            result['generation'] = lineage.generation(key,req,p,result,proof)
    require(sha(path.read_bytes())==req['weight'],'disk model drift')
    return dict(result,model=proof,temperature=temp)
