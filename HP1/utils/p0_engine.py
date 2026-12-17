"""Common training, probe and evaluation operations. Inputs are authorized by run_a0_p0."""
import copy,hashlib,io,math,os,random,shutil,subprocess,time
from pathlib import Path
import numpy as np
import torch
from utils.a0_p0_protocol import (ROOT, CODE, check, commit, digest, path_ok, read, sha, numbers, plain)
from utils.seed import capture_rng_state,restore_rng_state,seed_everything
from utils.utils import build_optimizer,build_lr_scheduler,build_transfer_parameter_groups,decode_sequence_transformer
from utils.p0_init import (check_optimizer,verify_live,bn_counts,bn_state,update_probe,
                           strict_load,named,digest as tensor_sha)
from utils.p0_data import loader,unpack
from models.CARD import CARD
from models.transformer_decoder import DynamicSpeaker
from utils.semantic_controls import build_control_models
from utils.a0_grid_protocol import diagnostic_rows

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
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,temperature.gpu,utilization.gpu',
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
    verify_live(detector,speaker,detector.p0_initial)
    return detector,speaker,opt,sch,groups

def finite(*tensors):
    flags=[torch.isfinite(t).all() for t in tensors if torch.is_tensor(t)]
    check(not flags or bool(torch.stack(flags).all()),'nonfinite')

def forward(det,batch,step):
    det.set_global_step(step)
    output=det(batch['feature_before'],batch['feature_after'],
        **{k:batch[k] for k in ('semantic_before','semantic_after','semantic_diff','semantic_confidence','grid_counts','semantic_pixels')})
    f=det.semantic_cross_fusion
    finite(*output[:5],f.p0_q,f.p0_z,f.p0_summary,f.last_reliability_gate,*det.p0_temp)
    check(det.loss_ind_applicable==(len(batch['image_id'])>1),'HSIC policy')
    return output[:3]

def state_hash(models):
    return digest([{k:tensor_sha(t) for k,t in m.state_dict().items()} for m in models])

def train_step(models,batch,draws,u,probe=False,trace=False):
    det,sp,opt,sch=models[:4]
    before=bn_counts(det)
    ids=list(batch['image_id'])
    lr=opt.param_groups[0]['lr']
    expected=2e-4*(u/500 if u<=500 else .05+.95*(.5*(1+math.cos(math.pi*((u-501)/9499)))))
    check(lr==expected and len(ids)>=2 and len(draws)==len(ids),('LR or batch',u,lr,expected))
    common=dict(step=u,ids=ids,draws=draws,tokens=tensor_sha(batch['caption_tokens']),rng=rng(),lr=lr)
    opt.zero_grad()
    z,con,ind=forward(det,batch,u-1)
    loss,_,_=sp._forward(z,batch['caption_tokens'].squeeze(1),batch['caption_mask'].squeeze(1).float(),
                         labels_with_ignore=batch['labels_with_ignore'].squeeze(1))
    total=loss+.001*con+.001*ind
    finite(total,loss,con,ind)
    total.backward()
    params=named(det,sp)
    finite(*(p.grad for p in params.values()))
    report=dict(common=common,loss=[x.item() for x in (total,loss,con,ind)],temp=[x.item() for x in det.p0_temp])
    if trace:
        report['gradients']={k:tensor_sha(p.grad) for k,p in params.items() if p.grad is not None}
    if probe:post=update_probe(det,sp,opt)
    opt.step()
    sch.step()
    if trace:report['state']=state_hash([det,sp])
    if probe:report['probe']=post()
    after=bn_counts(det)
    check(after=={k:v+(2 if det.p0_dataset=='second_cc' else 1) for k,v in before.items()},'BN update')
    finite(*params.values(),*det.buffers())
    common['rng_after']=rng()
    report['bn']=digest(after)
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

def reload_model(models,info,cfg,binding):
    p=path_ok(info['path'])
    check(read(p.with_suffix('.metadata.json'))==info and sha(p)==info['sha256'] and
          info['binding']==binding and digest(cfg)==info['config_digest'],'snapshot identity')
    x=torch.load(p,map_location='cpu')
    check(x['binding']==binding and x['global_step']==info['step'] and x['model_cfg']==cfg,'embedded identity')
    strict_load(*models[:2],x['change_detector_state'],x['speaker_state'])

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
    f.p0_diagnostics=diagnostics
    start=rng()
    before=bn_state(det)
    outputs=[];diag={};logits=[];traces=[];sizes=[];times=[];read_times=[]
    def logit(_,args,y):
        finite(y)
        if trace:logits.append(tensor_sha(y))
    handle=sp.logit.register_forward_hook(logit)
    start_read=time.monotonic()
    try:
        for raw,_ in batches:
            x=unpack(raw,det.p0_dataset,det.p0_arm.startswith('rn101'),device)
            ids=list(x['image_id']);sizes.append(len(ids))
            if device=='cuda':torch.cuda.synchronize()
            tic=time.monotonic()
            z,_,_=forward(det,x,step)
            tokens,_=sp.sample(z,sample_max=1)
            finite(tokens)
            captions=decode_sequence_transformer(words,tokens[:,1:].cpu())
            if device=='cuda':torch.cuda.synchronize()
            times.append(time.monotonic()-tic)
            read_times.append(time.monotonic()-start_read)
            outputs.extend(dict(image_id=k,caption=v) for k,v in zip(ids,captions))
            if diagnostics:diag.update(diagnostic_rows(f,ids))
            if trace:
                traces.append(dict(ids=ids,features=tensor_sha(z),gate=tensor_sha(f.last_reliability_gate),
                                   tokens=tensor_sha(tokens),logits=list(logits)))
                logits.clear()
            if limit and len(sizes)>=limit:break
            start_read=time.monotonic()
    finally:
        handle.remove();f.p0_diagnostics=False
    check(bn_state(det)==before and sizes,'eval BN')
    return outputs,diag,dict(trace=traces,sizes=sizes,times=times,read_times=read_times,
          rng_before=start,rng_after=rng(),temp=[v.item() for v in det.p0_temp],
          loss_ind_applicable=det.loss_ind_applicable)

def batches_forever(data):
    while True:
        yield from data

def restored_probe(models,batch,draws,step,validate,save_dir):
    det,sp,opt,sch=models[:4]
    rng_state=capture_rng_state()
    state=save_dir/'pre_val.pt'
    with state.open('xb') as f:
        torch.save(dict(det=det.state_dict(),sp=sp.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),
                        rng=rng_state,ids=batch['image_id'],draws=draws,batch=batch),f)
    def reset():
        obj=torch.load(state,map_location='cpu')
        strict_load(det,sp,obj['det'],obj['sp'])
        opt.load_state_dict(obj['opt']);sch.load_state_dict(obj['sch'])
        restore_rng_state(obj['rng']);det.train();sp.train()
    reset()
    first=train_step(models,batch,draws,step+1,trace=True)
    reset()
    validate()
    check(rng()==first['common']['rng'],'VAL RNG restore')
    second=train_step(models,batch,draws,step+1,trace=True)
    check(first==second,'post VAL divergence')
    return dict(before=sha(state),control=first,post_val=second)

