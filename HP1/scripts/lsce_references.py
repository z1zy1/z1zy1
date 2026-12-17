"""Independent a03 audit. Byte reads only, no checkpoint deserialization, generation or scoring."""
import argparse
import sys
import json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.lsce_report import (DATA, SEEDS, ARMS, METRICS, HISTORY, PROJECT, STRATA, analysis,
    sha, digest, read, check, publish, bound_scores, utility, dec, mean, median, ROUND_HALF_UP, csv)

P0=Path('/root/autodl-tmp/CARD-a0-p0-rn101-pos-20261215')
OLD=P0.parent/'CARD-a0-semantic-grid-dev-20261214/future'
EXEC='f1e12b9e9186416393665a722e9911e1b75031271402b7c7b5d1b6dbaf0ef252'
FREEZE='77ed6fb48059a8258f0110d885fac00d796e571bbb4a39e94a052c16eaf6dd56'
TEST='d4fd135c21d1d8b0c40d086f268acdcb76e4915926ee9e02501d0b71fba52986'
SUMMARY='e90c74f58d6ae6ed6b0c81838987ae0f058e71b7e1c23fda1c70740d903d5bfa'
LAT='89e9b4a62304adaecbed378b7c1035f915bf2466b79b208cc9ef69c708127241'

def canonical(scorer):
    packages={}
    for path,files in scorer['packages'].items():
        key=Path(path).name
        check(key not in packages,'duplicate scoring package')
        packages[key]={k:v for k,v in files.items() if (k,v)!=('tokenizer/tmp9llbj3qv','240801242b6ee819101bccb5aa0ad1a2189dfc7eddead2f512c985440a539917')}
    return dict(scorer,packages=packages)

def ranking(frozen):
    out={}
    values={}
    for ds in list(DATA)+['combined']:
        rank={}
        for arm in HISTORY:
            nums=[]
            for m in ['CIDEr','SPICE']:
                if ds=='combined':
                    v=mean(values[d,arm,m] for d in DATA)
                else:
                    v=sum(dec(frozen['entries']['runs/%s/p0_%s_%s_seed%d'%(arm,arm,ds,s)]['best']['metrics'][m])
                          for s in SEEDS)/3
                values[ds,arm,m]=v
                nums.append(v)
            raw,spice=nums
            rank[arm]=(raw.quantize(dec('.001'),rounding=ROUND_HALF_UP),spice)
        order=sorted(rank,key=lambda a:tuple(-v for v in rank[a]))
        check(order==[x['arm'] for x in frozen['ranking'][ds]],'historical ranking')
        for x in frozen['ranking'][ds]:
            check(dec(x['rounded'])==rank[x['arm']][0] and
                  abs(dec(x['spice'])-rank[x['arm']][1])<dec('1e-25') and
                  abs(dec(x['raw'])-values[ds,x['arm'],'CIDEr'])<dec('1e-25'),'historical rank value')
        out[ds]=order
    return out

def audit(out,local=None):
    out=Path(out).resolve() if local else Path(out).absolute()
    check(out==out.resolve() and not out.is_symlink(),'audit target')
    if not local:
        check(PROJECT.parent.name=='code' and out==PROJECT.parents[1]/'audit'/PROJECT.name
              and PROJECT.parents[1]==Path('/root/autodl-tmp/CARD-a0-lsce-20261216-v21-2226'),'production audit identity')
    if local:
        check(P0 not in out.parents and Path(local).resolve() not in out.parents and out!=Path(local).resolve(),'local audit output')
    out.mkdir(parents=True,exist_ok=True)
    if local:
        local=Path(local).resolve()
        root=local/'recovered/a03'
        old=local.parents[1]/'20261212_A0外部语义图消融/开发交付-20261214/正式实验-20261215/核验'
        latency=local/'recovered'/('latency-'+LAT)/'operations/data'
        def table(path):
            with path.open(encoding='utf-8-sig') as f:
                return list(csv.DictReader(f))
        csv_points=table(root/'validation-recomputed.csv')
        csv_selected=table(local/'selected.csv')
        csv_time=table(local/'cost.csv')
        csv_latency=table(local/'latency.csv')
        check(len(csv_points)==240 and len(csv_selected)==24,'historical tables')
    else:
        latency=P0/'operations'/('latency-'+LAT)/'data'
    def phase(name):
        return root/name if local else P0/name/'a03'
    f,e,a=map(phase,['formal','evidence','audit'])
    def original(p):
        path=Path(p)
        if not local:
            return path
        if P0 in path.parents:
            n,attempt,*parts=path.relative_to(P0).parts
            check(attempt=='a03','historical path')
            return root/n/Path(*parts)
        raise ValueError(str(p))
    check(sha(f/'frozen.json')==FREEZE and sha(f/'test.lock.json')==TEST and
          sha(e/'summary_receipt.json')==SUMMARY,'a03 lock digest')
    frozen=read(f/'frozen.json')
    tl=read(f/'test.lock.json')
    locks=read(f/'runs.lock.json')
    summary=read(e/'summary_receipt.json')
    check(frozen==dict(read(f/'selection.json'),hashes=tl['hashes']) and tl['freeze']==FREEZE and not tl['fixture']
          and sha(f/'runs.lock.json')==tl['hashes']['locks'] and sha(e/'preregistration.json')==tl['hashes']['blind']
          and sha(e/'rows.json')==summary['rows'] and sha(e/'p0_report.json')==summary['report'],'a03 summary')
    for name,h in read(e/'p0_report.json')['files'].items():
        check(sha(e/name)==h,name)
    check(sha(local/'summary_r1.py' if local else P0/'operations'/('summary-'+summary['adapter']+'.py'))==summary['adapter'],'adapter')
    execution=read(a/'execution.json')
    check(EXEC==digest(execution['files'])==execution['version']==tl['hashes']['execution'],'code')
    check(all(sha((local/'code' if local else P0/'code'/EXEC[:16])/k)==h or
              (local and hashlib.sha256((local/'code'/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h)
              for k,h in execution['files'].items()),'deployed P0 bytes')
    check(len(frozen['entries'])==24 and frozen['points']==240 and len(tl['keys'])==18 and
          set(tl['keys'])==set(locks['runs']),'historical keyset')
    ranks=ranking(frozen)
    env=read(a/'environment.json')
    check(digest(env)==tl['hashes']['environment'],'environment')
    scorer=digest(env['scorer'])
    current={}
    if not local:
        current=read(out/'environment.json')
        check(canonical(current['scorer'])==canonical(env['scorer']),'shared scorer mismatch')
    check(sha(PROJECT/'configs/a0_grid_validation_groups.json')==STRATA,'strata')
    lat_ok=latency.joinpath('done.json').exists()
    if lat_ok:
        done=read(latency/'done.json')
        session=read(latency/'session.json')
        check(sha(latency/'session.json')==done['session.json'] and session['script']==LAT and
              session['freeze']==FREEZE and session['backend']==env['test'],'latency')
    rows=[]
    evidence={}
    thresholds={}
    for ds in DATA:
        m=read(phase('cpu')/(ds+'.json'))
        m_sha=digest(m); check(m_sha==tl['hashes']['inputs'][ds],'shared inputs')
        ref=m['artifacts']['eval_anno_path']['sha256']
        ids={split:[v['sample_id'] for v in m['samples'] if v['split']==split] for split in ('val','test')}
        small=[v['sample_id'] for v in m['samples'] if v['split']=='val' and 0<v['D']*100<v['V']]
        check(len(small)==(38 if ds=='second_cc' else 56),'small stratum')
        if not local:
            n=read(out.parents[1]/'cpu'/out.name/(ds+'.json'))
            check(all(n['artifacts'][k]['sha256']==v['sha256'] for k,v in m['artifacts'].items()),'shared artifacts')
            def signature(x):
                return [(r['split'],r['sample_id'],[z['sha256'] for k in ['rgb','semantic','visual'] for z in r[k]])
                        for r in x['samples']]
            check(signature(m)==signature(n),'shared sample versions')
        decision=read(phase('replay')/(ds+'.json'))
        check(decision['reuse']==locks['reuse'][ds]==True and len(decision['evidence'])==3,'reuse')
        for seed in SEEDS:
            initial=read(a/('initial-%s-%s.json'%(ds,seed)))
            if not local:
                new=read(out/('initial-%s-%s.json'%(ds,seed)))
                check(set(new)==set(ARMS),'new initial keys')
            for arm,label in HISTORY.items():
                key='runs/%s/p0_%s_%s_seed%d'%(arm,arm,ds,seed)
                entry=frozen['entries'][key]
                try:
                    lock=read(phase('replay')/ds/str(seed)/'lock.json') if label=='G' else locks['runs'][key]
                    best=entry['best']
                    reuse=label=='G'
                    check(entry['reuse']==reuse and entry['strict_load'] and entry['logical_key']==key and
                          (key in tl['keys'])!=reuse and entry['config']==(dict(lock['config'],exp_dir=entry['config']['exp_dir'],train=dict(lock['config']['train'],p0_stage='formal')) if reuse else lock['config']) and
                          entry['config_digest']==digest(entry['config']) and lock['config_digest']==digest(lock['config']) and
                          entry['initial_sha']==lock['initial_sha'] and lock['input_sha']==m_sha and lock['initial_sha']==digest(initial[arm]) and
                          lock['scorer']==scorer and lock['execution']==EXEC and lock['environment_sha']==digest(env),key)
                    ev=dict(arm=label,dataset=ds,seed=seed,missing=[],points=[],common_sha=digest(initial[arm]['common']),
                            common='missing' if local else 'yes' if all(new[t]['common']==initial[arm]['common'] for t in ARMS) else 'no',
                            full_consumption_rng='missing',reason='20 replay steps only' if reuse else 'different trace schema',
                            cost={k:'missing' for k in ['training','model_ms','read_ms','memory']},
                            cost_reason='No GPU UUID or host in original device and latency receipts')
                    evidence[key]=ev
                    def verify(p,h,size=None):
                        p=Path(p)
                        if not p.is_file():
                            ev['missing'].append(str(p))
                            return False
                        check(sha(p)==h and (size is None or p.stat().st_size==size),str(p))
                        return True
                    r=dict(dataset=ds,arm=label,seed=seed,step=best['iter'],small=small,latency=[])
                    if reuse:
                        case=phase('replay')/ds/str(seed)
                        audit0=read(case/'audit.json')
                        replay=read(case/'result.json')
                        it,=[x for x in decision['evidence'] if x['seed']==seed]
                        check(all(art['sha256']==m['artifacts'][k]['sha256'] for k,art in audit0['artifacts'].items()),'G artifact identities')
                        check(digest(replay)==entry['evidence_sha256']==it['sha256'] and replay['passed']
                              and replay['supplement']['exact'] and replay['supplement']['count']==10 and
                              canonical(audit0['scorer'])==canonical(env['scorer']) and audit0['step']==best['iter'],'G replay')
                        for filename,h in replay['evidence'].items():
                            verify(case/filename,h)
                        for filename in ('steps','loader','train.pred','train.trace','val.pred','val.trace'):
                            check(sha(case/'new'/(filename+'.json'))==sha(case/'original'/(filename+'.json')),'G replay '+filename)
                        check(len(read(case/'new/steps.json'))==20 and read(case/'new/initial.json')==initial[arm],'G replay initial')
                        for z,h in [('original','train_freeze_sha'),('evaluation-r3','eval_freeze_sha')]:
                            folder=old/z if local else (OLD/'a0-semantic-grid' if z=='original' else OLD/z/'a0-semantic-grid')
                            fp=folder/'frozen.json'
                            if verify(fp,audit0[h]):
                                hist=read(fp)['runs'][audit0['history_key']]
                                check(hist['step']==best['iter'] and hist['checkpoint_sha256']==best['checkpoint_sha256'],'G selection')
                        if not local:
                            for pt in audit0['points']:
                                check(audit0['files'][pt['checkpoint']]==pt['checkpoint_sha256'],'G snapshot')
                            for path,h in audit0['files'].items():
                                verify(path,h)
                        test=audit0['test']
                        check(test['identity']['checkpoint_sha256']==best['checkpoint_sha256'] and
                              test['identity']['frozen_sha256']==audit0['eval_freeze_sha'],'G test')
                        ev.update(original_scorer_sha=digest(audit0['scorer']),replay_sha=digest(replay),trees=audit0['trees'],train_freeze=audit0['train_freeze_sha'],
                                  evaluation_freeze=audit0['eval_freeze_sha'])
                    else:
                        run=f/key
                        complete=read(run/'complete.json')
                        check(read(run/'initial.json')==initial[arm] and digest(complete)==entry['evidence_sha256'] and complete['points']==entry['points']
                              and read(run/'lock.json')==lock and complete['steps']==10000 and
                              sha(run/'trajectory.jsonl')==complete['trajectory'] and sha(run/'boundaries.json')==complete['boundaries'],'training')
                        test=read(original(entry['evaluation_path'])/'complete.json')
                        check(test['binding']==digest([tl,key,best['checkpoint']]),'test weight')
                        r['elapsed']=complete['elapsed']
                        r['max_allocated']=max(reading['allocated'] for reading in map(json.loads,(run/'resources.jsonl').read_bytes().splitlines()))
                        r['total']=sum(t['size'] for t in read(run/'updates-10000.json').values())
                        ev['rolling']=complete['rolling']
                        if local:
                            row,=[x for x in csv_time if (x['phase'],x['dataset'],x['arm'],int(x['seed']))==('formal',ds,label,seed)]
                            check(float(row['elapsed'])==r['elapsed'] and int(row['max_allocated'])==r['max_allocated'],'cost CSV')
                    check([p['iter'] for p in entry['points']]==list(range(1000,10001,1000)),'steps')
                    winner=max(entry['points'],key=lambda p:(utility(p['metrics']),-p['iter']))
                    check(dict(winner,score=utility(winner['metrics']))==best,'selection '+key)
                    ev.update(selected=best['iter'],utility=best['score'])

                    val_missing=None
                    r.update(val_metrics=best['metrics'],metrics=test['metrics'])
                    for q in entry['points']+[test]:
                        step=q.get('iter','test')
                        split='test' if step=='test' else 'val'
                        if split=='test':
                            val_missing=bool(ev['missing'])
                        check(q['reference_sha256']==ref,'historical reference')
                        utility(q['metrics'])
                        if reuse:
                            pred=root/'historical_predictions'/('%s-%s-%s.json'%(ds,seed,step)) if local else Path(q['prediction'])
                            if split=='val':
                                oldpoint,=[z for z in audit0['points'] if z['step']==step]
                                check(dict(oldpoint,iter=step,supplement=q['supplement'])==q,'G source point')
                                path=original(q['supplement'])
                                info=dict(path=q['checkpoint'],size=q['checkpoint_size'],sha256=q['checkpoint_sha256'])
                                if not local and verify(q['score_file'],q['score_file_sha256']):
                                    raw=read(q['score_file'])
                                    check(all(raw.get('metrics',raw).get(k)==v for k,v in q['metrics'].items()),'G VAL metrics')
                            else:
                                path=old/'evaluation-r3'/audit0['history_key']/'test_score.json' if local else Path(q['score'])
                                verify(path,q['score_sha256'])
                        else:
                            pred=original(q['prediction'])
                            path=original(q['score'])
                            verify(path,q['score_sha256'])
                            check(q['scorer']==scorer and read(path.parent/'prediction.identity.json')==
                                  {k:q[k] for k in ('binding','prediction_sha256','reference_sha256','scorer')},'prediction identity')
                            check(read(path.parent/'binding.json')==dict(binding=q['binding'],ids=digest(ids[split]),
                                  reference_sha256=ref,scorer=scorer),'score request')
                            if split=='val':
                                info=q['checkpoint']
                                check(read(path.parent/'point.json')==q and read(path.parent/'model.metadata.json')==info and
                                      info['binding']==digest([digest(lock),step]) and info['step']==step and
                                      info['config_digest']==lock['config_digest'] and q['binding']==digest(info)
                                      and sha(path.parent/'diagnostics.json')==q['diagnostics'],'point binding')
                        if split=='val':
                            if not local and not reuse:
                                verify(info['path'],info['sha256'],info['size'])
                            ev['points'].append(dict(step=step,weight=info,utility=utility(q['metrics']),metrics=q['metrics'],
                                                     score_path=q['score_file'] if reuse else q['score'],
                                                     score_sha256=q['score_file_sha256'] if reuse else q['score_sha256'],
                                                     prediction_sha256=q['prediction_sha256']))
                            if local:
                                row,=[x for x in csv_points if (x['dataset'],x['arm'],int(x['seed']),int(x['step']))==(ds,arm,seed,step)]
                                check(row['weight']==info['sha256'] and float(row['utility'])==utility(q['metrics']) and
                                      all(float(row[k])==v for k,v in q['metrics'].items()),'VAL CSV')
                        if not verify(pred,q['prediction_sha256']) or not path.exists():
                            if not path.exists():ev['missing'].append(str(path))
                            continue
                        generated=read(pred)
                        check([v['image_id'] for v in generated]==ids[split] and all(isinstance(v['caption'],str) for v in generated),'prediction IDs')
                        score=read(path)
                        check(score['metrics']==q['metrics'],'score metrics')
                        if reuse and split=='test':
                            check(score['identity']==test['identity'] and score['scorer']==audit0['scorer'] and score['split']=='test','G test score')
                        if split=='val':
                            ev['points'][-1].update(cider_source_sha=sha(path),cider_binding=score['cider']['binding_sha256'])
                        if not reuse or split=='val':
                            check(score['scorer']==scorer and score['prediction_sha256']==q['prediction_sha256']
                                  and score['reference_sha256']==ref and (reuse or score['binding']==q['binding']),'score header')
                            bound_scores(score['cider'],q['metrics']['CIDEr'],ids[split])
                        if step==best['iter'] or split=='test':
                            r['val_metrics' if split=='val' else 'metrics']=q['metrics']
                            r[split+'_cider']=score.get('cider')
                            r[split+'_prediction_sha']=q['prediction_sha256']
                            r[split+'_score_sha']=sha(path)
                    r['points']=ev['points']
                    ev['test']=dict(score_sha256=test['score_sha256'],prediction_sha256=test['prediction_sha256'],metrics=test['metrics'])
                    if local:
                        row,=[x for x in csv_selected if (x['dataset'],x['arm'],int(x['seed']))==(ds,label,seed)]
                        check(int(row['step'])==best['iter'] and float(row['utility'])==best['score'] and
                              row['weight']==(best['checkpoint_sha256'] if reuse else best['checkpoint']['sha256']) and
                              all(float(row[k])==v for k,v in test['metrics'].items()),'selected CSV')
                    fname='%s-%s-%d.json'%(ds,arm,seed)
                    if lat_ok and (latency/fname).exists():
                        check(done[fname]==sha(latency/fname),'latency SHA')
                        lt=read(latency/fname)
                        rec=lt['record']
                        check(lt['ids'][:5]==ids['val'][:5] and len(set(lt['ids']))==69 and set(lt['ids'])<=set(ids['val']),'latency order')
                        check(lt['key']==key and lt['step']==best['iter'] and rec['sizes']==[1]*69,'latency identity')
                        r['latency']=[dict(sample=i,model_ms=x*1000,read_ms=y*1000) for i,x,y in
                                      zip(lt['ids'][5:],rec['times'][5:],rec['read_times'][5:])]
                        check(len(r['latency'])==64,'latency count')
                        if local:
                            previous=[v for v in csv_latency if (v['dataset'],v['arm'],int(v['seed']))==(ds,label,seed)]
                            check(r['latency']==[dict(sample=x['sample'],model_ms=float(x['model_ms']),read_ms=float(x['read_ms'])) for x in previous],'latency CSV')
                    missing_by_split=dict(val=val_missing,test=bool(ev['missing']))
                    ev['paired']={split:dict(whole='missing' if local or missing_by_split[split] else 'yes',
                                            image='missing' if local or missing_by_split[split] or not r.get(split+'_cider') else 'yes')
                                  for split in ('val','test')}
                    r['paired']=ev['paired']
                    r['cost']=ev['cost']
                except FileNotFoundError as exc:
                    if local:
                        raise
                    paired={z:dict(whole='missing',image='missing') for z in ('val','test')}
                    cost={k:'missing' for k in ['training','model_ms','read_ms','memory']}
                    evidence[key]=dict(arm=label,dataset=ds,seed=seed,missing=[str(exc)],paired=paired,
                                       common='missing',full_consumption_rng='missing',cost=cost)
                    r=dict(dataset=ds,arm=label,seed=seed,small=small,paired=paired,cost=cost,latency=[],
                           val_metrics=entry['best']['metrics'])
                    ev=evidence[key]
                rows.append(r)
                print('Checked',key,ev['missing'],flush=True)
        def by(arm):
            return [r for r in rows if r['dataset']==ds and r['arm']==arm]
        gc,rp=[[dec(r['val_metrics']['CIDEr']) for r in by(a) if r.get('val_metrics')] for a in ('G','RP')]
        timing=[dec(x['model_ms']) for r in by('P') for x in r['latency']]
        thresholds[ds]=dict(training_seconds=str(mean(dec(r['elapsed']) for r in by('P'))*dec('1.5')) if all('elapsed' in r for r in by('P')) else None,
                            model_ms=str(median(timing)*dec('1.3')) if len(timing)==192 else None,
                            quality=str((sum(gc)+4*sum(rp))/15) if len(gc)==len(rp)==3 else None)
    historical=publish(out/'historical.json',rows)
    analysis_sha=publish(out/'analysis.lock.json',dict(analysis(),historical=historical,thresholds=thresholds))
    result=dict(mode='local_metadata_only' if local else 'mark_originals',freeze=FREEZE,test_lock=TEST,
                summary=SUMMARY,execution=EXEC,scorer=scorer,inputs=tl['hashes']['inputs'],analysis=analysis_sha,
                historical=historical,ranking=ranks,entries=evidence,script=sha(__file__),
                local_csv={str(p.relative_to(local)):sha(p) for p in (local/'cost.csv',local/'latency.csv',
                            local/'selected.csv',root/'validation-recomputed.csv')} if local else None,
                current_environment=digest(current) if current else None,current_host=current.get('hostname'),current_gpu=current.get('gpu_uuid'),
                current_scorer=digest(current['scorer']) if current else None,
                canonical_scorer=digest(canonical(env['scorer'])),latency_session=sha(latency/'session.json') if lat_ok else None)
    print('References',publish(out/'references.lock.json',result),thresholds)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--local',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    audit(args.out,args.local)
