"""Append-only plan, success chain and two-phase score publication."""
import os,contextlib,contextvars,time,hashlib,tempfile,io
from utils.lsce_protocol import *
from utils.p0_report import checked_values
TEST=contextvars.ContextVar('lsce_test',default=None)
def require_test(cfg):
    check(TEST.get()==digest(cfg),'no active TEST request')
def put(p,x):
    path_ok(p)
    if p.exists():
        check(sha(p)==digest(x),p)
        return sha(p)
    return commit(p,x)
def hashed(p,h):
    check(sha(path_ok(p))==h,p)
    return read(p)
def publish(folder,name,header,make,verify):
    p=path_ok(folder/(name+'.json'))
    staging=path_ok(folder/(name+'.ready'))
    ticket=path_ok(folder/(name+'.intent.json'))
    receipt=path_ok(folder/(name+'.identity.json'))
    if not ticket.exists():
        check(not p.exists() and not receipt.exists(),'unbound '+name)
        if not staging.exists():
            commit(folder/(name+'.call.%d.json'%time.time_ns()),header)
            data=make()
            verify(data)
            commit(staging,data)
        verify(read(staging))
        commit(ticket,dict(header=header,sha256=sha(staging)))
    info=read(ticket)
    check(info['header']==header,'wrong intent')
    if not p.exists():
        check(not receipt.exists() and sha(staging)==info['sha256'],'incomplete publication')
        os.link(str(staging),str(p))
    x=hashed(p,info['sha256'])
    verify(x)
    put(receipt,info)
    return x
def bundle(folder,binding,ids,reference,refhash,scorer,generate,grade):
    check(sha(reference)==refhash and len(ids)==len(set(ids)),'reference')
    head=dict(binding=binding,reference_sha256=refhash,scorer=scorer,ids=digest(ids))
    pred=folder/'prediction.json'
    if any(folder.glob('score.*')):check(pred.exists() and (folder/'prediction.intent.json').exists(),'orphan score')
    if not (folder/'binding.json').exists():
        check(not any(folder.glob('prediction.*')),'orphan prediction')
    put(folder/'binding.json',head)
    def verify(x):
        check([v['image_id'] for v in x]==ids and all(set(v)=={'image_id','caption'} and isinstance(v['caption'],str) for v in x),'ID order')
    publish(folder,'prediction',head,generate,verify)
    head=dict(head,prediction_sha256=sha(pred))
    def verify_score(x):
        check(all(x[k]==head[k] for k in head),'score binding')
        checked_values(x['cider'],numbers(x['metrics'])['CIDEr'],ids)
    def create():
        result=grade(reference,pred,ids,scorer)
        check(sha(pred)==head['prediction_sha256'] and sha(reference)==refhash,'changed score inputs')
        return dict(result,binding=binding,ids=head['ids'])
    result=publish(folder,'score',head,create,verify_score)
    return dict(head,prediction=str(pred),score_path=str(folder/'score.json'),score_sha256=sha(folder/'score.json'),metrics=result['metrics'])
def check_bundle(folder,point,binding,ids,ref,refhash,scorer):
    def fail(*a):raise ValueError('missing bundle')
    for name in ('prediction','score'):
        for suffix in ('.json','.intent.json','.identity.json'):
            check(path_ok(folder/(name+suffix)).is_file(),name)
    x=bundle(folder,binding,ids,ref,refhash,scorer,fail,fail)
    check(all(point[k]==v for k,v in x.items()),'point binding')
def load_bytes(info,run,step,binding,cfg):
    path=path_ok(run/('step-%05d/model.pt'%step))
    check(info==read(path_ok(path.with_suffix('.metadata.json'))) and info['binding']==binding and
        info['step']==step and info['path']==str(path) and info['config_digest']==digest(cfg),'checkpoint metadata')
    raw=path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==info['sha256'] and len(raw)==info['size'],'checkpoint bytes')
    return raw
def deserialize(raw,info,cfg,models):
    import torch
    from utils.lsce_init import strict_load
    x=torch.load(io.BytesIO(raw),map_location='cpu')
    check(x['binding']==info['binding'] and x['global_step']==info['step'] and x['model_cfg']==cfg,'internal identity')
    strict_load(*models[:2],x['change_detector_state'],x['speaker_state'])
    check(models[0].lsce_arm==cfg.train.lsce_arm,'wrong target arm')
class Ledger:
    def __init__(self,base,plan,fixture=False):
        self.base=path_ok(base)
        self.fixture=fixture
        self.stage=plan['stage']
        check(plan['protocol']==PROTOCOL and plan['matrix']=='H123' and plan['rows']==matrix(self.stage)
            and plan['fixture'] is fixture and plan['base']==str(base),'immutable plan')
        if fixture:check(ROOT not in base.parents and (base/'fixture-only').is_file(),'fixture')
        else:check(base.parent==ROOT/self.stage and base.name==CODE.name and CODE.parent==ROOT/'code','wrong root')
        self.plan=plan
        self.keys={r['logical_key']:r for r in plan['rows']}
        self.h=put(base/'plan.lock.json',plan)
    def request(self,k,i):
        r=self.keys[k];a='a%03d'%i
        run=path_ok(self.base/r['path'].format(a=a))
        cfg=config(r,run)
        prior=None
        if i>1:
            last=self.attempt(k,i-1)/'terminal.json'
            check(read(last)['status']=='failed','earlier success')
            prior=sha(last)
        return dict(plan_sha256=self.h,row=r,logical_key=k,attempt=a,train_path=str(run),
            config=cfg,config_digest=digest(cfg),initial_sha=self.plan['initial'][k],previous=prior,
            stage=self.stage,updates=int(r['updates']),scorer=self.plan['scorer'])
    def attempt(self,k,i):
        check(k in self.keys and i>0,'key')
        return path_ok(self.base/'attempts'/k/('a%03d'%i))
    def accepted(self,k):return path_ok(self.base/'accepted'/(k+'.json'))
    def start(self,k,i):
        check(k in self.keys and all(self.accepted(j).exists() for j in list(self.keys)[:list(self.keys).index(k)]),'dispatch order')
        check(not self.accepted(k).exists() and not (self.base/'success.index.json').exists(),'already successful')
        check(sha(self.base/'plan.lock.json')==self.h,'plan drift')
        path=self.attempt(k,i)
        req=self.request(k,i)
        check(not path.exists() and not Path(req['train_path']).exists(),'reopening attempt')
        commit(path/'request.json',req)
        return req
    def terminal(self,k,i,error=None):
        p=self.attempt(k,i)
        request=self.request(k,i)
        hashed(p/'request.json',digest(request))
        run=Path(request['train_path'])
        obj=dict(status='failed' if error else 'success',request=digest(request),error=error,
            complete=sha(run/'complete.json') if not error else None)
        if error:check(not (run/'complete.json').exists(),'complete attempt')
        put(p/'terminal.json',obj)
        return obj
    def accept(self,k,i,inspect):
        p=self.attempt(k,i)
        for j in range(1,i):
            prev=self.attempt(k,j)
            fail=read(prev/'terminal.json')
            check(fail['error'] and fail==self.terminal(k,j,fail['error']),'prior failure')
        req=self.request(k,i)
        run=Path(req['train_path'])
        result=inspect(req)
        check(digest(result)==sha(run/'complete.json'),'complete mismatch')
        term=self.terminal(k,i)
        rec=dict(key=k,attempt=req['attempt'],request=digest(req),terminal=digest(term),run=str(run),
            points=[digest(x) for x in result['points']],complete=term['complete'],
            target=str(self.base/'evaluations'/k/req['attempt']) if self.stage=='formal' else None)
        put(self.accepted(k),rec)
        return rec
    def index(self,inspect):
        check({p.stem for p in (self.base/'accepted').glob('*.json')}==set(self.keys),'success keys')
        entries={}
        for k in self.keys:
            a=read(self.accepted(k))['attempt']
            check({p.name for p in self.attempt(k,1).parent.iterdir()}=={'a%03d'%i for i in range(1,int(a[1:])+1)},'attempt sequence')
            entries[k]=self.accept(k,int(a[1:]),inspect)
        return dict(plan=self.h,entries=entries)
    def chain(self,receipt):
        check(self.stage=='formal' and sha(path_ok(self.base/'plan.lock.json'))==self.h,'plan')
        p=self.base
        lock=hashed(p/'test.lock.json',receipt['test'])
        frozen=hashed(p/'frozen.json',receipt['freeze'])
        s=hashed(p/'selection.json',frozen['selection'])
        idx=hashed(p/'success.index.json',s['index'])
        check(lock['freeze']==receipt['freeze'] and all(x['plan']==self.h and x['entries'].keys()==self.keys.keys()
              for x in (lock,frozen,s,idx)) and lock['entries']==frozen['entries']==s['entries'],'frozen keys')
        for k,r in idx['entries'].items():
            e=s['entries'][k]
            check(e['success']==r and digest(r)==sha(self.accepted(k)) and
                e['point_sha256'] in r['points'] and r['key']==k,'accepted point')
        return s
    def external(self,k,receipt):
        if not self.fixture:
            check(receipt==read(path_ok(ROOT/'audit'/CODE.name/'external.json')),'independent receipt')
        e=self.chain(receipt)['entries'][k]
        rec=e['success'];i=int(rec['attempt'][1:])
        path=self.attempt(k,i)
        req=self.request(k,i)
        check(digest(req)==rec['request']==sha(path/'request.json') and rec['run']==req['train_path'],'attempt')
        term=hashed(path/'terminal.json',rec['terminal'])
        check(term['status']=='success' and term['request']==rec['request'] and term['complete']==rec['complete'],'terminal')
        run=path_ok(rec['run'])
        full=hashed(run/'complete.json',rec['complete'])
        check(select(full['points'])=={j:e[j] for j in ('selected_point_id','point_sha256','selection_utility')},'wrong selection')
        point,=[x for x in full['points'] if x['point_id']==e['selected_point_id']]
        target=path_ok(self.base/'evaluations'/k/rec['attempt'])
        check(sha(path_ok(run/('step-%05d/point.json'%point['iter'])))==digest(point)==e['point_sha256']
            and str(target)==rec['target'],'target')
        return req,point,target
def binding(req,step):
    return dict(request=digest(req),key=req['logical_key'],attempt=req['attempt'],row=req['row'],step=step,initial=req['initial_sha'])
def capacity(free,inodes,remaining,files,temp=0,fail=0,fail_files=0):
    needed=remaining+fail+max(temp,6<<30)+(12<<30)
    count=files+fail_files+50000
    check(free>=needed and inodes>=count,('storage',free,needed,inodes,count))
    return dict(available=free,required=needed,inodes=inodes,required_inodes=count)

