"""Exploratory cross-batch comparisons. No mutation of round one."""
from collections import defaultdict
from statistics import mean,median
from pathlib import Path
from utils.lsce_report import (quality,dec,direction,series,fixed_slices,grouped,budget,SEEDS,DATA,METRICS,bound_scores)
from utils.hp_store import need,identity,filehash,parse
PAIRS='hp-h hp-l3 h-l2 hp-RP hp-P hp-G l3-l2 P-G RP-R h-l1 h-RP'.split()
BLIND=dict(source='LSCE v2.1 §9.3 N/E/J',status='pending',directions=['hp-h','hp-l3','hp-RP'])

def contrasts(values):
    out=dict(values)
    for pair in PAIRS:
        a,b=pair.split('-')
        if a in values and b in values:out[pair]=values[a]-values[b]
    if all(x in values for x in ['hp','h','l3','l2']):
        out['I']=out['hp-h']-out['l3-l2']
        need(out['I']==out['hp-l3']-out['h-l2'],'interaction')
    if 'hp-RP' in out and 'h' in values:need(out['hp-RP']==out['hp-h']+out['h-RP'],'RP')
    return out

def summarize(rows):
    idx={(r['dataset'],int(r['seed']),r['arm']):r for r in rows}
    need(len(idx)==len(rows) and all(d in DATA and s in SEEDS and a in ('hp','h','l1','l2','l3','P','G','RP','R') for d,s,a in idx),'duplicate/unknown')
    result=dict(blind=BLIND,exploratory=True)
    for ds in DATA:
        sets=defaultdict(dict);triples={};slices=[]
        for seed in SEEDS:
            group={a:r for (d,s,a),r in idx.items() if d==ds and s==seed}
            for split in ['val','test']+list(range(1000,10001,1000)):
                metrics={};scores={}
                phase='test' if split=='test' else 'val'
                for a,r in group.items():
                    qual=r.get('paired',{}).get(phase,dict(whole='yes',image='yes'))
                    if qual['whole']!='yes':continue
                    if isinstance(split,int):
                        if not r.get('points'):continue
                        need([p.get('iter',p.get('step')) for p in r['points']]==list(range(1000,10001,1000)),'curve')
                        m=r['points'][split//1000-1]['metrics']
                    else:
                        m=r.get('metrics' if split=='test' else 'val_metrics')
                        v=r.get(split+'_cider')
                        if v and m and qual['image']=='yes':
                            scores[a]=bound_scores(v,m['CIDEr'],v['ids'])
                    if m:
                        need(set(m)==set(METRICS) and all(dec(v)>=0 for v in m.values()),'score')
                        metrics[a]=m
                if split=='val' and all(a in metrics for a in ('hp','RP','G')):
                    triples[seed]=[metrics[a]['CIDEr'] for a in ('hp','RP','G')]
                for metric in METRICS:
                    v=contrasts({a:dec(m[metric]) for a,m in metrics.items()})
                    for k in PAIRS+['I']+list(group):
                        tgt=sets[str(split)+'/'+metric+'/'+k]
                        if k in v:tgt[seed]=v[k]
                if 'hp' in scores and 'P' in group:
                    ids=set(scores['hp'])
                    groups,parent,partition=fixed_slices(ds,split,ids,group['P']['small'])
                    for pair in PAIRS:
                        a,b=pair.split('-')
                        if a not in scores or b not in scores:continue
                        need(set(scores[a])==ids==set(scores[b]),'slice IDs')
                        vals={k:scores[a][k]-scores[b][k] for k in ids}
                        g=grouped(vals,groups,parent)
                        parts={k:g[k][0]*g[k][1]/len(ids) for k in partition}
                        if parts:need(abs(sum(parts.values())-g['full'][1])<=1e-7,'contributions')
                        slices.append(dict(split=split,seed=seed,pair=pair,groups=g,contributions=parts))
        comparisons={}
        for k,x in sets.items():
            rec=series(x);rec['leave_one_out']=direction(x)
            if k.split('/')[-1] in ('hp-h','hp-l3','I'):rec['zero_shift']=rec['mean']
            comparisons[k]=rec
        result[ds]=dict(quality=quality(triples),comparisons=comparisons,slices=slices,
                        primary=comparisons['val/CIDEr/hp-h'])
    return result

def baseline(old,ds,locked):
    if not locked or not locked['qualified']:return None
    values=[]
    for seed in SEEDS:
        from utils.hp_history import folder
        p=folder(old,'evidence')/'latency'/('%s-P-%s.json'%(ds,seed))
        if not p.is_file() or filehash(p)!=locked['files'].get(p.name):return None
        r=parse(p.read_bytes())
        if len(r['latency'])!=64 or [x['sample'] for x in r['latency']]!=locked['ids'] or r['ids'][5:]!=locked['ids']:return None
        values.extend(dec(x['model_ms']) for x in r['latency'])
    need(len(values)==192 and min(values)>0,'P source')
    return median(values)

def costs(ds,items,latency,p,hist):
    peaks=[x['peak'] for x in items]
    added,total=(115968,17450255) if ds=='second_cc' else (107520,17363759)
    wall=mean(dec(x['elapsed']) for x in items) if len(items)==3 else None
    result=budget(added,total,peaks,wall,None,latency,p)
    result.update(p_limit=str(p*dec('1.3')) if p else None,training_qualification='pending',upstream='pending',savings={})
    for a in ['h','RP']:
        for k,v in dict(added=added,total=total,model_ms=latency,elapsed=wall,allocated=max(peaks) if len(peaks)==3 else None).items():
            ref=hist.get(a,{}).get(k)
            result['savings'][a+'/'+k]=None if v is None or ref is None else dict(
                difference=str(dec(v)-dec(ref)),fraction=str(1-dec(v)/dec(ref)) if dec(ref) else None)
    return result

def recover(root,expected):
    from utils.hp_store import safe
    result=[]
    for name,meta in expected.items():
        f=safe(root,name)
        status='index-only'
        if f.is_file():
            need(f.stat().st_size==meta['size'] and filehash(f)==meta['sha256'],name)
            status='verified-local'
        result.append(dict(meta,local=str(f),status=status))
    return result
