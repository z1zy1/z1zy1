"""Business handlers; the only external entry is dispatch.execute(grant)."""
import contextlib
import gzip
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import evaluation, sampling, storage, training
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
    # The supervisor exposes only the signed segment (or exact compatibility
    # batches) under the consumer view. No full label file reaches either route.
    with gzip.open(run.work/'released.jsonl.gz','xb') as stream:
        for u,batch in enumerate(candidate,1):
            if u%100==1:
                run.guard()
            rows = sampling.release(key,proof,u,batch,train,tokens)
            stream.write(canonical([batch,rows])+b'\n')
    return dict(proof=proof,first_nonempty=first,coverage=digest([proof['stream'],first]))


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


class Released:
    """One audited batch per DataLoader item. No change flag or unselected slots."""
    def __init__(self, key, root, assets, entries, proof, steps):
        self.key,self.root,self.assets = key,root,assets
        self.entries,self.proof,self.steps = entries,proof,steps
        require(len(entries)==len(steps) and [x[0]['step'] for x in entries]==steps,'released range')

    def __len__(self):
        return len(self.steps)

    def __getitem__(self,index):
        rows = verify_release(self.key,self.proof,self.steps[index],self.entries[index])
        items = []
        for row in rows:
            item = self.assets[row['id']]
            require(item['id']==row['id'] and item['ds']==self.key.ds and item['split']=='train'
                    and item['index']==row['index'] and item['global_index']==row['global_index'],'TRAIN asset')
            items.append(pair(self.key,self.root,item))
        result = torch.utils.data.dataloader.default_collate(items)
        result.update(ids=[r['id'] for r in rows],
                      draw=torch.tensor([[r['index'],r['global_index'],r['slot']] for r in rows]))
        for name in ('tokens','target','mask'):
            result[name] = torch.tensor([r[name] for r in rows])
        return result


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
    require(digest(reg)==req['evidence']['C04'],'initial approval')
    binding = dict(batch=req['batch'],uid=key.uid,package=req['package'],data=req['data'],
                   plan=proof['plan'],stream=proof['stream'],initial=reg['initial'],
                   config=digest(reg['actual']),environment=req['environment'],purpose=req['op'])
    require(binding==p['binding'],'training identity')
    raw = source(run,'segment.jsonl.gz',p['segment'])
    entries = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    require(set(p['assets'])=={name for batch,_ in entries for name in batch['ids']},
            'segment projection')
    return mode,model,binding,entries


def segment(run,p):
    mode,model,binding,entries = train_context(run,p)
    r = run.req
    start,end = r['start'],r['step']
    steps = list(range(start+1,end+1))
    engine = training.Engine(model.cuda(),binding,mode,r['op'],run.issue())
    if start:
        storage.restore(engine,run,p['restore'])
    data = Released(run.key,run.view,p['assets'],entries,p['proof'],steps)
    loader = DataLoader(data,batch_size=None,num_workers=8,generator=engine.loader,
                        worker_init_fn=seed_worker if run.key.ds=='C' else None)
    def batches():
        for cpu in loader:
            yield cuda_batch(cpu)

    def save(u,state,pure):
        return storage.checkpoint(run,u,state,pure)

    with gzip.open(run.work/'trajectory.jsonl.gz','xb') as log:
        def observe(u,row):
            if p.get('committed_prefix') and u<=p['committed_prefix']['end']:
                require(digest(row)==p['committed_prefix']['hashes'][str(u)],'replay divergence')
            log.write(canonical(row)+b'\n')
        return engine.segment(start,end,batches(),observe,save)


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


def compatibility(run,p):
    from .legacy import Reference
    key = run.key
    mode,model,binding,entries = train_context(run,p)
    initial = training.fingerprint(model.state_dict())
    first = p['first_nonempty']
    require(digest([p['proof']['stream'],first])==run.req['evidence']['coverage'],'coverage evidence')
    extra = supplement_steps(key.ds,first)
    require(extra==run.req['supplements'],'supplement order')
    run.extra = set(extra)
    data = Released(key,run.view,p['assets'],entries,p['proof'],[1,2]+extra)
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
            row = e.forward(batch) if forward else e.step(batch,step)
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
        rows = [pair_check(engines,states,cuda_batch(data[i]),i+1,False) for i in range(2)]
        del engines
        require(next((i for i,v in enumerate(rows,1) if v['nonempty']),None)
                ==(first if first in (1,2) else None),'first nonempty')
        more = []
        for index,u in enumerate(extra,2):
            batch = cuda_batch(data[index])
            row = pair_check([engine('old',u),engine('new',u)],[rng,rng],batch,u,True)
            require(u!=first or row['nonempty']>0,'supplement miss')
            more.append(dict(step=u,trace=row))
        return dict(uid=key.uid,initial=binding['initial'],plan=binding['plan'],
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
        x = cuda_batch(batch)
        t = float(model.detector.temp)
        z = model.detector(x['before'],x['after'],x['semantic'])[0]
        temp.append([t,float(model.detector.temp)])
        return evaluation.greedy(model.speaker,z,words)

    if op=='test':
        binding = dict(storage.invariant(req),permit=req['evidence']['TEST'],
                       freeze=req['evidence']['G02'],ids=digest(ids),vocab=req['vocab'])
        item = req['frozen']['items'][key.uid]
        binding['issued'] = digest([key.uid,item,binding['freeze'],binding['permit']])
        with contextlib.closing(storage.Journal(run.out/'predictions.sqlite',binding,ids,
                                              req['attempt'],run.guard)) as journal:
            for indices,batch in projected(journal.count):
                i, = indices
                journal.begin(i)
                row, = decode(batch)
                journal.commit(i,ids[i],row)
            seal,pred,rows = journal.seal()
        storage.record(run.work/'events.json',rows,run.guard)
        result = dict(seal=seal,prediction=pred)
    elif op=='reload':
        batches = [(batch['ids'],decode(batch)) for _,batch in projected()]
        result = dict(proof=evaluation.verify_reload(key.ds,ids,p['targets'],batches),
                      weight=req['weight'],step=req['step'])
    else:
        rows = []
        for _,batch in projected():
            rows.extend(decode(batch))
        require(len(rows)==len(ids),'incomplete output')
        texts = [r['text'] for r in rows]
        if op=='compatval':
            sig = val_signature(key.ds,ids,texts,p['serializer'],[r['buffer'] for r in rows])
            result = dict(current=sig,original=p['original'],level=compare_val(p['original'],sig))
        else:
            result = dict(targets=evaluation.targets(key.ds,ids,rows),
                          prediction=[dict(image_id=i,caption=t) for i,t in zip(ids,texts)])
    require(sha(path.read_bytes())==req['weight'],'disk model drift')
    return dict(result,model=proof,temperature=temp)
