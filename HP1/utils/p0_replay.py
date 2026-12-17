"""Archived 11 against new G. Use verified historical implementations in process."""
import importlib.util, itertools, random
from utils.p0_engine import *
from utils.p0_history import BASE,check_scores
from utils.semantic_controls import parameter_summary
from utils.a0_p0_protocol import select
from utils.p0_data import FIELDS

def historical(name):
    file=BASE/'code'/(name+'.py')
    spec=importlib.util.spec_from_file_location('original_'+name.split('/')[-1],str(file))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def old_models(cfg):
    seed_everything(cfg.train.seed)
    old=historical('utils/semantic_controls')
    det,sp=old.build_control_models(cfg,historical('models/CARD').CARD,
                                   historical('models/transformer_decoder').DynamicSpeaker)
    det.cuda();sp.cuda()
    util=historical('utils/utils')
    params,_=util.build_transfer_parameter_groups(det,sp,cfg,None)
    opt=util.build_optimizer(params,cfg)
    sch,_=util.build_lr_scheduler(opt,cfg)
    return det,sp,opt,sch

def old_batches(cfg,split):
    from utils.seed import seed_worker
    original=historical('datasets/rcc_dataset_transformer_levir')
    class Tracked(original.RCCDataset):
        def __getitem__(self,i):
            draws=[]
            fn=random.randint
            def tracked(a,b):
                value=fn(a,b);draws.append(value)
                return value
            random.randint=tracked
            try:row=super().__getitem__(i)
            finally:random.randint=fn
            check(len(draws)==1 or split=='val','old draw')
            return row,(draws[-1] if draws else None,torch.initial_seed(),i)
    dataset=Tracked(cfg,split)
    gen=torch.Generator().manual_seed(cfg.train.seed+(101 if split=='train' else 202))
    data=torch.utils.data.DataLoader(dataset,batch_size=dataset.batch_size,shuffle=split=='train',
          num_workers=8,worker_init_fn=seed_worker,pin_memory=True,generator=gen,
          collate_fn=lambda group:(original.rcc_collate([x[0] for x in group]),[x[1] for x in group]))
    return dataset,data

def legacy_forward(det,x,u):
    det.set_global_step(u)
    return det(x['feature_before'],x['feature_after'],semantic_before=x['semantic_before'],
        semantic_after=x['semantic_after'],semantic_diff=x['semantic_diff'],
        semantic_confidence=None,grid_counts=x['grid_counts'])[:3]

def legacy_step(models,x,draws,u):
    det,sp,opt,sch=models
    common=dict(step=u,ids=list(x['image_id']),draws=draws,tokens=tensor_sha(x['caption_tokens']),
                lr=opt.param_groups[0]['lr'],rng=rng())
    opt.zero_grad()
    before=det.temp.item()
    z,con,ind=legacy_forward(det,x,u-1)
    loss,_,_=sp._forward(z,x['caption_tokens'].squeeze(1),x['caption_mask'].squeeze(1).float(),
                         labels_with_ignore=x['labels_with_ignore'].squeeze(1))
    total=loss+.001*con+.001*ind
    total.backward()
    report=dict(common=common,loss=[x.item() for x in (total,loss,con,ind)],temp=[before,det.temp.item()],
                gradients={k:tensor_sha(p.grad) for k,p in named(det,sp).items() if p.grad is not None},bn=digest({}))
    opt.step();sch.step()
    report['state']=state_hash([det,sp]);common['rng_after']=rng()
    return report

def replay_one(old,cfg,record,manifest,out,scorer):
    out.mkdir(exist_ok=False)
    backend(False)
    ds=record['dataset']
    cfg=plain(record['config']) if old else cfg
    models=old_models(cfg) if old else build(cfg,'cuda')
    det,sp=models[:2]
    initial=read(record['initial'])
    check(parameter_summary(det)==initial['change_detector'] and parameter_summary(sp)==initial['speaker'],'historical initialization')
    if not old:commit(out/'initial.json',det.p0_initial)
    def data(split):
        return old_batches(cfg,split) if old else loader(cfg,split,manifest,['train','val'])
    def to_batch(batch):
        if not old:return unpack(batch,ds,False,'cuda')
        check(len(batch)==18,'legacy schema')
        return {k:v.cuda() if torch.is_tensor(v) else v for k,v in zip(FIELDS[:18],batch)}
    dataset,train=data('train')
    batches=batches_forever(train)
    det.train();sp.train()
    steps=[]
    for u in range(1,21):
        raw,draws=next(batches)
        steps.append((legacy_step if old else train_step)(models,to_batch(raw),draws,u,**({} if old else {'trace':True})))
    commit(out/'steps.json',steps)
    boundaries=[]
    for u in range(21,1002):
        raw,draws=next(batches)
        if u%len(train) in (0,1) or u>=999:
            boundaries.append(dict(step=u,ids=raw[15],draws=draws,tokens=tensor_sha(raw[2]),rng=rng()))
    commit(out/'loader.json',boundaries)
    del batches,train
    check(sha(record['checkpoint'])==record['checkpoint_sha256'],'historical snapshot')
    state=torch.load(record['checkpoint'],map_location='cpu')
    check(state['global_step']==record['step'] and state['model_cfg']==record['config'],'historical model cfg')
    strict_load(det,sp,state['change_detector_state'],state['speaker_state'])
    det.eval();sp.eval()
    logits=[]
    hook=sp.logit.register_forward_hook(lambda m,a,v:logits.append(tensor_sha(v)))
    for split in ('train','val'):
        backend(split=='train')
        dsobj,batches=data(split)
        predictions=[];trace=[];diag={}
        if not old:det.semantic_cross_fusion.p0_diagnostics=True
        with torch.no_grad():
            for raw,_ in (itertools.islice(batches,1) if split=='train' else batches):
                x=to_batch(raw)
                z,_,_=(legacy_forward if old else forward)(det,x,record['step'])
                tokens,_=sp.sample(z,sample_max=1)
                f=det.semantic_cross_fusion
                ids=list(raw[15])
                trace.append(dict(ids=ids,features=tensor_sha(z),gate=tensor_sha(f.last_reliability_gate),
                                  tokens=tensor_sha(tokens),logits=list(logits)))
                if not old:diag.update(diagnostic_rows(f,ids))
                logits.clear()
                captions=decode_sequence_transformer(dsobj.get_idx_to_word(),tokens[:,1:].cpu())
                predictions.extend(dict(image_id=k,caption=v) for k,v in zip(ids,captions))
        commit(out/(split+'.trace.json'),trace)
        p=out/(split+'.pred.json')
        commit(p,predictions)
        if split=='val':
            ids=[r['sample_id'] for r in manifest if r['split']=='val']
            if not old:commit(out/'diagnostics.json',diag)
            check(prediction(predictions,ids)==prediction(read(record['validation_prediction']),ids),'archived prediction mismatch')
            result=score(record['reference'],p,ids,scorer)
            commit(out/'score.json',result)
            check(result['metrics']==record['validation_metrics'],'archived score mismatch')
    hook.remove()
    backend(False)

def compare(case,record):
    hashes={}
    for name in ('steps.json','loader.json','val.trace.json','train.trace.json','val.pred.json','train.pred.json'):
        hashes[name]=sha(case/'original'/name)
        check(hashes[name]==sha(case/'new'/name),name+' mismatch')
    check(len(read(case/'new/steps.json'))==20,'step count')
    return hashes

