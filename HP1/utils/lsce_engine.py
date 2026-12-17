"""Common training, probe and evaluation operations. Inputs are authorized by run_lsce."""
import copy,hashlib,io,math,os,random,shutil,subprocess,time
from pathlib import Path
import numpy as np
import torch
from utils.lsce_protocol import (ROOT, CODE, check, commit, digest, path_ok, read, sha, numbers, plain)
from utils.seed import capture_rng_state,restore_rng_state,seed_everything
from utils.utils import build_optimizer,build_lr_scheduler,build_transfer_parameter_groups,decode_sequence_transformer
from utils.lsce_init import (check_optimizer,verify_live,update_probe,
                           strict_load,named,digest as tensor_sha)
from utils.lsce_data import loader,unpack,common_draws
from models.CARD import CARD
from models.transformer_decoder import DynamicSpeaker
from utils.semantic_controls import build_control_models
from utils.lsce_init import diagnostic_rows,Tracker

def batch_digest(x):
    return digest([(str(v.dtype),list(v.shape),tensor_sha(v)) if torch.is_tensor(v) else v
                   for v in (x.values() if isinstance(x,dict) else x)])
def structured(x):
    if torch.is_tensor(x):return [str(x.dtype),list(x.shape),tensor_sha(x)]
    if isinstance(x,dict):return {str(k):structured(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return list(map(structured,x))
    return x
def training_hash(models,exclude_temp=False):
    det,sp,opt,sch=models[:4]
    return [digest(structured(x)) for x in ({k:v for k,v in det.state_dict().items() if not(exclude_temp and k=='temp')},
            sp.state_dict(),opt.state_dict(),sch.state_dict())]
def rng():
    s=capture_rng_state()
    return digest([repr(s['python']),hashlib.sha256(s['numpy'][1].tobytes()).hexdigest(),
                   repr(s['numpy'][2:]),tensor_sha(s['torch']),[tensor_sha(x) for x in s.get('cuda',[])]])

def backend(test):
    torch.backends.cudnn.enabled=test
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    return dict(cudnn=test,deterministic=torch.are_deterministic_algorithms_enabled(),
                benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
                tf32=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32],
                workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))

def resource():
    fs=os.statvfs(str(ROOT))
    mem=lambda p:Path('/sys/fs/cgroup/'+p).read_text().strip() if Path('/sys/fs/cgroup/'+p).exists() else None
    return dict(time=time.time(),free=fs.f_bavail*fs.f_frsize,inodes=fs.f_favail,shm=shutil.disk_usage('/dev/shm').free,
        allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
        memory=mem('memory.current'),peak=mem('memory.peak'),
        tmp_free=shutil.disk_usage('/tmp').free,load=os.getloadavg(),
        cpu=mem('cpu.stat'),worker_memory=mem('memory.stat'),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,temperature.gpu,utilization.gpu,clocks.sm',
                                     '--format=csv,noheader,nounits'],text=True).strip())

def build(cfg,device,fixture=None):
    seed_everything(cfg.train.seed)
    detector,speaker=build_control_models(cfg,CARD,DynamicSpeaker,fixture_state=fixture)
    detector.to(device);speaker.to(device)
    params,_=build_transfer_parameter_groups(detector,speaker,cfg,None)
    opt=build_optimizer(params,cfg)
    sch,per_step=build_lr_scheduler(opt,cfg)
    check(per_step,'LR schedule')
    groups=check_optimizer(detector,speaker,opt)
    verify_live(detector,speaker,detector.lsce_initial)
    return detector,speaker,opt,sch,groups

def finite(*tensors):
    flags=[torch.isfinite(t).all() for t in tensors if torch.is_tensor(t)]
    check(not flags or bool(torch.stack(flags).all()),'nonfinite')

def forward(det,batch,step):
    det.set_global_step(step)
    output=det(batch['feature_before'],batch['feature_after'],
        **{k:batch[k] for k in ('semantic_before','semantic_after','semantic_diff','semantic_confidence','grid_counts','semantic_pixels','subgrid_counts')})
    f=det.semantic_cross_fusion
    finite(*output[:5],f.lsce_q,f.lsce_z,f.lsce_summary,f.lsce_delta,f.lsce_area,f.last_reliability_gate,*det.lsce_temp)
    check(det.loss_ind_applicable==(len(batch['image_id'])>1),'HSIC policy')
    return output[:3]

def state_hash(models):
    return digest([{k:tensor_sha(t) for k,t in m.state_dict().items()} for m in models])

def train_step(models,batch,draws,u,tracker,probe=False,trace=False):
    det,sp,opt,sch=models[:4]
    start=time.monotonic()
    ids=list(batch['image_id'])
    lr=opt.param_groups[0]['lr']
    expected=2e-4*(u/500 if u<=500 else .05+.95*(.5*(1+math.cos(math.pi*((u-501)/9499)))))
    check(lr==expected and len(ids)>=2 and len(draws)==len(ids),('LR or batch',u,lr,expected))
    common=dict(step=u,ids=ids,draws=common_draws(draws),tensors=digest([r['sample_sha'] for r,_,_ in draws]),rng=rng(),lr=lr)
    opt.zero_grad()
    z,con,ind=forward(det,batch,u-1)
    logits=[]
    if trace:hook=sp.logit.register_forward_hook(lambda m,x,y:logits.append(tensor_sha(y)))
    loss,_,_=sp._forward(z,batch['caption_tokens'].squeeze(1),batch['caption_mask'].squeeze(1).float(),
                         labels_with_ignore=batch['labels_with_ignore'].squeeze(1))
    total=loss+.001*con+.001*ind
    finite(total,loss,con,ind)
    total.backward()
    params=named(det,sp)
    finite(*(p.grad for p in params.values()))
    report=dict(common=common,loss=[x.item() for x in (total,loss,con,ind)],temp=[x.item() for x in det.lsce_temp])
    if trace:
        hook.remove()
        f=det.semantic_cross_fusion
        report['gradients']={k:tensor_sha(p.grad) if p.grad is not None else None for k,p in params.items()}
        report['features']=[tensor_sha(t) for t in (f.lsce_q,f.lsce_area,f.lsce_delta,f.last_reliability_gate,f.lsce_z)]
        report['logits']=logits
        check(logits,'speaker trace')
    track=tracker.before(opt,u)
    probe_start=time.monotonic()
    if probe:post=update_probe(det,sp,opt)
    probe_seconds=time.monotonic()-probe_start
    opt.step()
    report['updates']=track()
    sch.step()
    if trace:report['state']=training_hash(models)
    probe_start=time.monotonic()
    if probe:report['probe']=post()
    if probe:report['probe_seconds']=probe_seconds+time.monotonic()-probe_start
    finite(*params.values(),*det.buffers())
    common['rng_after']=rng()

    return report

def checkpoint(models,cfg,step,path,binding):
    path_ok(path)
    det,sp=models[:2]
    check(not path.exists(),path)
    data=dict(change_detector_state=det.state_dict(),speaker_state=sp.state_dict(),
              model_cfg=cfg,global_step=step,binding=binding)
    with path.open('xb') as f:torch.save(data,f);f.flush();os.fsync(f.fileno())
    path.chmod(0o444)
    info=dict(path=str(path),size=path.stat().st_size,sha256=sha(path),step=step,
              config_digest=digest(cfg),binding=binding)
    commit(path.with_suffix('.metadata.json'),info)
    return info

def prediction(rows,ids):
    check(len(rows)==len(ids)==len(set(ids)) and {r['image_id'] for r in rows}==set(ids)
          and all(set(r)=={'image_id','caption'} and isinstance(r['caption'],str) for r in rows),'prediction IDs')
    return {r['image_id']:r['caption'] for r in rows}

def score(reference,pred,ids,identity):
    from utils.eval_utils_spot import score_generation
    from pycocoevalcap.cider.cider import Cider
    from utils.p0_report import bind_cider
    from unittest.mock import patch
    prediction(read(pred),ids)
    saved=[]
    original=Cider.compute_score
    def capture(self,gts,res):
        order=list(gts.keys())
        check(len(order)==len(ids) and set(order)==set(ids),'CIDEr ID')
        value,values=original(self,gts,res)
        saved.append((order,[float(x) for x in values],float(value)))
        return value,values
    with patch.object(Cider,'compute_score',capture):
        result=numbers({k:float(v) for k,v in score_generation(str(reference),str(pred)).items()})
    check(len(saved)==1,'CIDEr invocation')
    return dict(metrics=result,cider=bind_cider(*saved[0],result['CIDEr']),
                scorer=identity,prediction_sha256=sha(pred),reference_sha256=sha(reference))

@torch.no_grad()
def evaluate(models,batches,words,step,device,*,diagnostics=False,trace=False,limit=None):
    det,sp=models[:2]
    det.eval();sp.eval()
    f=det.semantic_cross_fusion
    f.lsce_diagnostics=diagnostics
    start=rng()

    consumption=[];lengths=[]
    outputs=[];diag={};logits=[];traces=[];sizes=[];times=[];read_times=[]
    def logit(_,args,y):
        finite(y)
        logits.append(tensor_sha(y) if trace else None)
    handle=sp.logit.register_forward_hook(logit)
    periods=[]
    start_read=time.monotonic()
    try:
        for raw,draws in batches:
            x=unpack(raw,det.lsce_dataset,draws,device)
            ids=list(x['image_id']);sizes.append(len(ids))
            if device=='cuda':torch.cuda.synchronize()
            tic=time.monotonic()
            z,_,_=forward(det,x,step)
            tokens,_=sp.sample(z,sample_max=1)
            finite(tokens)
            captions=decode_sequence_transformer(words,tokens[:,1:].cpu())
            if device=='cuda':torch.cuda.synchronize()
            times.append(time.monotonic()-tic)
            stop_read=time.monotonic()
            read_times.append(stop_read-start_read)
            periods.append([int(start_read*1e9),int(stop_read*1e9)])
            outputs.extend(dict(image_id=k,caption=v) for k,v in zip(ids,captions))
            consumption.append(dict(ids=ids,draws=common_draws(draws),tensors=digest([r['sample_sha'] for r,_,_ in draws])))
            lengths.append([int(tokens.size(1)),[len(c.split()) for c in captions],len(logits)])
            if diagnostics:diag.update(diagnostic_rows(f,ids))
            if trace:
                traces.append(dict(ids=ids,features=tensor_sha(z),gate=tensor_sha(f.last_reliability_gate),
                                   tokens=tensor_sha(tokens),logits=list(logits)))
            logits.clear()
            if limit and len(sizes)>=limit:break
            if len(sizes)==5 and device=='cuda':warm=torch.cuda.memory_allocated()
            start_read=time.monotonic()
    finally:
        handle.remove();f.lsce_diagnostics=False
    check(sizes,'eval BN')
    return outputs,diag,dict(**({'periods':periods} if getattr(det,'hp_clock',False) else {}),warm_allocated=locals().get("warm"),consumption=consumption,lengths=lengths,trace=traces,sizes=sizes,times=times,read_times=read_times,
          rng_before=start,rng_after=rng(),temp=[v.item() for v in det.lsce_temp],
          loss_ind_applicable=det.loss_ind_applicable)

def batches_forever(data):
    while True:
        yield from data


