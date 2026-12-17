"""LSCE v2.1 analysis only. No model loading, selection, scoring or manual inference."""
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, stdev, median

PROJECT = Path(__file__).resolve().parents[1]
DATA = {'second_cc':'SECOND-CC-AUG','levir_mci':'LEVIR-MCI'}
SEEDS = (1111,2222,3333)
ARMS = ('h','l1','l2','l3')
METRICS = ('Bleu_4','METEOR','ROUGE_L','CIDEr','SPICE')
HISTORY = dict(grid='G',grid_pos='P',rn101='R',rn101_pos='RP')
PAIRS = ('l3-RP','l2-R','l2-l1','l2-h','l3-l2','l1-G','h-l1','l2-G','l3-P','l3-G')
BLIND = PAIRS[:5]+('h-l1','l3-P')
STRATA='6500f38e32fefa7343fba1eccd1babab921c7ce6ffaa64d41299e30509eb0212'
REFERENCES=(.4375,.3377,.6942,1.2299,.2607)
def check(x,message):
    if not x:
        raise ValueError(message)

def encoded(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()

def digest(x):
    return hashlib.sha256(encoded(x)).hexdigest()

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def publish(p,obj):
    data=obj if isinstance(obj,bytes) else encoded(obj)
    if not p.exists():
        with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as t:
            t.write(data)
            t.flush()
            os.fsync(t.fileno())
        try:
            os.link(t.name,p)
        finally:
            os.unlink(t.name)
    check(not p.is_symlink() and p.read_bytes()==data,'Conflicting file '+str(p))
    return sha(p)

def dec(x):
    z=Decimal(str(x))
    check(z.is_finite(),'nonfinite metric')
    return z

def utility(m):
    check(set(m)==set(METRICS) and all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in m.values()),'metrics')
    return sum(math.log(max(m[k],1e-12)/r) for k,r in zip(METRICS,REFERENCES))/5

def bound_scores(x,expected,ids):
    a,b,c=x['ids'],x['values'],x['corpus']
    check(len(a)==len(set(a))==len(ids)==len(b) and set(ids)==set(a),'CIDEr IDs')
    check(all(math.isfinite(v) and v>=0 for v in b+[c]) and
          max(abs(mean(b)-expected),abs(c-expected))<=1e-7,'CIDEr values')
    check(x['cider_id_order_sha']==digest(a) and x['binding_sha256']==digest([a,b,c]),'CIDEr binding')
    return dict(zip(a,b))

def quality(triples):
    """Values are seed -> (L3, RP, G). Compare signed sums before division."""
    def judge(seeds):
        if any(triples.get(i) is None for i in seeds):
            return dict(state='pending')
        v=[tuple(map(dec,triples[i])) for i in seeds]
        delta=sum(p-g for x,p,g in v)
        d=[5*x-4*p-g for x,p,g in v]
        n=len(v)
        return dict(state='na' if delta<=0 else 'pass' if sum(d)>=0 else 'fail',
                    delta=str(delta/n),D80=str(sum(d)/(5*n)),d_i=[str(z/5) for z in d],
                    threshold=str(sum(4*p+g for x,p,g in v)/(5*n)),
                    retention=str(sum(x-g for x,p,g in v)/delta) if delta>0 else None)
    full=judge(SEEDS)
    loo={str(k):judge([i for i in SEEDS if i!=k]) for k in SEEDS}
    flags=[]
    for r in loo.values():
        valid=all(x['state'] in ('pass','fail') for x in (full,r))
        r['flip']=(r['state']!=full['state']) if valid else None
        flags.append(r['flip'])
    return dict(full=full,leave_out=loo,sensitivity='flip' if any(flags) else 'incomplete' if None in flags else 'unchanged')

def direction(values):
    def sign(v):
        return int(v>0)-int(v<0)
    result={}
    for k in (None,)+SEEDS:
        vals=[values.get(i) for i in SEEDS if i!=k]
        x=None if None in vals else mean(map(dec,vals))
        if k is None:
            full=x
        state=('pending' if full is None or x is None else 'same' if sign(full)==sign(x)
               else 'zero_transition' if not x or not full else 'flip')
        result[str(k or 'full')]=dict(mean=None if x is None else str(x),state=state)
    return result

def budget(added=None,total=None,peaks=(),elapsed=None,base=None,latency=None,baseline=None):
    def under(x,y):
        if x is None or y is None:
            return None
        check(dec(x)>=0 and dec(y)>0,'budget domain')
        return dec(x)<=dec(y)
    peak=[under(x,3*2**30) for x in peaks]
    tests=dict(added=under(added,500000),total=under(total,18000000),
               allocated=False if False in peak else True if len(peak)==3 and all(peak) else None,
               elapsed=under(elapsed,dec(base)*dec('1.5') if base is not None else None),
               model_ms=under(latency,dec(baseline)*dec('1.3') if baseline is not None else None))
    return dict(state='fail' if False in tests.values() else 'pending' if None in tests.values() else 'pass',
                tests=tests,per_seed_peak=peak)

def saving(new,old):
    if new is None or old is None or dec(old)<=0:
        return dict(state='pending')
    a,b=dec(new),dec(old)
    return dict(state='decreased' if a<b else 'increased' if a>b else 'same',
                difference=str(a-b),fraction=str((b-a)/b))

def blind_plan(include_h=True):
    pairs=[p for p in BLIND if include_h or 'h' not in p.split('-')]
    return dict(status='pending',pairs=pairs,objects=2523*3*len(set(a for p in pairs for a in p.split('-'))),
                unit='dataset/pair/seed/type/group/image_id',types=['road','building','appearance','disappearance',
                'vertical','horizontal','center','relative','false_alarm_template_only'],
                order='candidate-reference; reverse legacy Y,X',denominators=['J/N','J/E','outcomes/J'])

def blind_counts(records):
    """Only for explicitly supplied records. Columns ID, reference, candidate, comparator."""
    keys=('pending_ref','excluded','pending_pair','only_x_unknown','only_y_unknown','both_unknown',
          'corrected','new_error','still_wrong','still_correct')
    c=Counter(dict.fromkeys(keys,0))
    seen=set()
    for sample,ref,x,y in records:
        check(sample not in seen,'duplicate judgment')
        seen.add(sample)
        check(ref in ('pending','excluded','eligible'),'reference state')
        if ref!='eligible':
            c['pending_ref' if ref=='pending' else 'excluded']+=1
            continue
        check(all(a in ('correct','wrong','unknown','pending',None) for a in (x,y)),'judgment')
        if None in (x,y) or 'pending' in (x,y):
            k='pending_pair'
        elif 'unknown' in (x,y):
            k='both_unknown' if x==y else 'only_x_unknown' if x=='unknown' else 'only_y_unknown'
        elif x==y:
            k='still_correct' if x=='correct' else 'still_wrong'
        else:
            k='corrected' if x=='correct' else 'new_error'
        c[k]+=1
    n=len(seen)
    e=n-c['pending_ref']-c['excluded']
    j=sum(c[k] for k in keys[-4:])
    check(sum(c.values())==n and j+sum(c[k] for k in keys[2:6])==e,'denominator')
    def rate(a,b):
        return [a,b,a/b if b else None]
    return dict(N=n,E=e,J=j,counts=dict(c),coverage=rate(j,n),conditional=rate(j,e),
                rates={k:rate(c[k],j) for k in keys[-4:]})

def analysis():
    return dict(protocol='a0_lsce_20261216_v2_1',matrix='H123',candidate='l3',arms=ARMS,
                seeds=SEEDS,pairs=PAIRS,metrics=METRICS,reference=REFERENCES,
                splits=['full VAL','full TEST'],strata=STRATA,blind=blind_plan(),
                precision='Decimal(str(value)); sample sd n-1; paired same seed; per-dataset then equal weight',
                selection='max mean log(max(metric,1e-12)/reference), exact tie earliest',
                ranking='CIDEr .001 HALF_UP descending, SPICE raw descending, h l1 l2 l3',
                quality='VAL CIDEr sum(5*L3-4*RP-G)>=0 if sum(RP-G)>0; missing pending; else NA',
                sensitivity='leave one matched seed out; eligibility, threshold flips and five sign/zero transitions',
                limits=dict(added=500000,total=18000000,allocated=3*2**30,training_vs_P=1.5,model_vs_P=1.3),
                groups=dict(val=['raw_empty','all_missed','some_missed','all_types_sampled','template','small'],
                            secondary=['parent_equal','no_augment','excluded_parents','excluded_overlap'],
                            parent_index=sha(PROJECT/'configs/a0_grid_second_val_index.json'),
                            small_change='0<D/V<0.01',contribution='n*delta/N',tolerance=1e-7),
                interactions=['(l3-l2)-(P-G)','(RP-R)-(P-G)','(l3-RP)-(l2-R)'],
                diagnostics='TRAIN block support, gradients and updates; VAL forward only; no geometry gradient allocation',
                scopes='per seed, selected VAL and TEST plus ten matched validation steps; no test selection',
                resources='allocated per key, elapsed per dataset mean, 192 pooled model and inclusive VAL latencies, linear p95',
                template=['full_quality','sensitivity','P_budget','RP_cost_change','TEST_disagreement'],
                cost='any known excess fails, all five comparable required to pass; RP reductions by item',
                attribution='system contrasts only; no independent neighborhood, significance, omission or orientation claim',
                script=sha(__file__),external=sha(PROJECT/'configs/p0_external.json'))

def fixed_slices(ds,split,ids,small):
    src=PROJECT/'configs/a0_grid_validation_groups.json'
    check(sha(src)==STRATA,'strata')
    g=read(src)['datasets'][DATA[ds]]
    o=g['overlap']
    full=set(ids)
    slices=dict(full=full)
    parent={}
    if split=='test':
        if ds=='second_cc':
            h=o['reversed_input_matches']
            removed=set(h['train_to_test'])|set(h['val_to_test'])
        else:
            removed=set(o['train_to_test_rgb'])
        slices['excluded_overlap']=full-removed
        check(removed<=full and len(full-removed)==(950 if ds=='second_cc' else 1924),'test overlaps')
    else:
        slices.update({k:set(v) for k,v in g['validation_strata'].items()})
        check(sum(len(slices[k]) for k in g['validation_strata'])==len(full) and
              set.union(*(slices[k] for k in g['validation_strata']))==full,'strata partition')
        slices.update(template=set(g['template_match_ids']),small=set(small))
        if ds=='second_cc':
            index=PROJECT/'configs/a0_grid_second_val_index.json'
            check(sha(index)==g['inputs_sha256']['val_index.json'],'parent index')
            parent={r['id']:r['original_id'] for r in read(index)}
            excluded=set(o['validation_excluded_parent_ids'])
            slices['no_augment']={i for i in full if 'augment' not in i}
            slices['excluded_parents']={i for i in full if parent[i] not in excluded}
            check(set(parent)==full and len(set(parent.values()))==596 and len(slices['no_augment'])==595
                  and len(slices['excluded_parents'])==966 and len(excluded)==112,'parents')
    check(all(v and v<=full for v in slices.values()),'invalid slice')
    return slices,parent,set(g['validation_strata']) if split=='val' else set()

def grouped(scores,groups,parent):
    out={k:(len(v),mean(scores[i] for i in sorted(v))) for k,v in groups.items()}
    if parent:
        vals=defaultdict(list)
        for i,p in parent.items():
            vals[p].append(scores[i])
        out['parent_equal']=(len(vals),mean(mean(v) for v in vals.values()))
    return out

def p95(values):
    ordered=sorted(map(dec,values))
    x=dec('.95')*(len(ordered)-1)
    n=int(x)
    return ordered[n]+(ordered[min(n+1,len(ordered)-1)]-ordered[n])*(x-n)

def cost_summary(ds,rows,hist):
    arms=ARMS+('P','RP')
    lookup={(r['arm'],int(r['seed'])):r for r in rows if r['dataset']==ds}
    check(len(lookup)==sum(r['dataset']==ds for r in rows),'duplicate costs')
    old={(v['arm'],v['seed']):v for v in hist if v['dataset']==ds}
    aggregates={}
    paired=[]
    by_id={}
    for arm in arms:
        times,peaks=[],[]
        totals,added=set(),set()
        by_id[arm]={}
        for seed in SEEDS:
            item=lookup.get((arm,seed),{})
            prior=old.get((arm,seed),{})
            if arm in ('P','RP'):
                # No training equivalence without independent device evidence.
                item=dict(latency=item.get('latency',[]),total=prior.get('total'))
            times.append(item.get('elapsed'))
            peaks.append(item.get('max_allocated'))
            totals.add(item.get('total'))
            added.add(item.get('added'))
            vals=item.get('latency',[])
            if vals:
                check(len(vals)==len(set(x['sample'] for x in vals))==64,'latency count')
                if prior.get('latency'):
                    check([x['sample'] for x in vals]==[x['sample'] for x in prior['latency']],'latency IDs')
                for x in vals:
                    by_id[arm][seed,x['sample']]=(dec(x['model_ms']),dec(x['read_ms']))
        check(len(totals-{None})<=1 and len(added-{None})<=1,'parameter inconsistency')
        y=dict(total=next(iter(totals)) if len(totals)==1 else None,added=next(iter(added)) if len(added)==1 else None,
               elapsed=mean(map(dec,times)) if None not in times else None,
               peak=max(peaks) if None not in peaks else None,peaks=peaks)
        for j,k in enumerate(['model_ms','read_ms']):
            v=[t[j] for t in by_id[arm].values()]
            y[k]=median(v) if len(v)==192 else None
            y[k+'_p95']=p95(v) if len(v)==192 else None
        aggregates[arm]=y
    p=aggregates['P']
    rp=aggregates['RP']
    for arm in ARMS:
        z=aggregates[arm]
        z['P_budget']=budget(z['added'],z['total'],z['peaks'],z['elapsed'],p['elapsed'],z['model_ms'],p['model_ms'])
        z['RP_change']={k:saving(z[k],rp[k]) for k in rp if k not in ('added','peaks')}
        z['RP_change']['per_seed_peak']=[saving(a,b) for a,b in zip(z['peaks'],rp['peaks'])]
        for baseline in ('P','RP'):
            if by_id[baseline] and by_id[arm]:
                check(set(by_id[baseline])==set(by_id[arm]),'paired latency sample mismatch')
                for (s,i),v in sorted(by_id[arm].items()):
                    b=by_id[baseline][s,i]
                    paired.append(dict(dataset=ds,comparison=arm+'-'+baseline,seed=s,sample=i,
                                       model_ms=str(v[0]-b[0]),read_ms=str(v[1]-b[1])))
    return json.loads(json.dumps(aggregates,default=str)),paired

def series(data):
    vals={str(s):str(data[s]) if s in data else None for s in SEEDS}
    check(set(data)<=set(SEEDS),'seed')
    complete=len(data)==3
    v=list(data.values())
    return dict(vals,n=len(v),mean=str(mean(v)) if complete else None,sd=str(stdev(v)) if complete else None,
                positive=sum(a>0 for a in v),zero=sum(a==0 for a in v),negative=sum(a<0 for a in v))

def compare(values):
    out=dict(values)
    for pair in dict.fromkeys(PAIRS+('RP-G','P-G','RP-R')+tuple(a+'-'+b for a in ARMS for b in ('00','G','MModalCC'))):
        x,y=pair.split('-')
        if x in values and y in values:
            out[pair]=values[x]-values[y]
    check(out['l2-l1']==out['l2-h']+out['h-l1'],'L2 identity')
    if 'G' in out:
        check(out['l3-G']==out['l1-G']+out['l2-l1']+out['l3-l2']==out['h-G']+out['l2-h']+out['l3-l2'],'G identity')
    if 'P-G' in out:
        check(out['l3-G']==out['P-G']+out['l3-P'],'P identity')
        out['I_L']=out['l3-l2']-out['P-G']
        if 'RP-R' in out:
            out['I_R']=out['RP-R']-out['P-G']
    if 'RP-R' in out:
        out['I_L-I_R']=out['l3-l2']-out['RP-R']
        check(out['I_L-I_R']==out['l3-RP']-out['l2-R'],'interaction identity')
        if 'I_R' in out:
            check(out['I_L-I_R']==out['I_L']-out['I_R'],'interaction components')
    return out

def verdict(quality_state,budget_state):
    return 'fail' if 'fail' in (quality_state,budget_state) else 'pass' if quality_state==budget_state=='pass' else 'unresolved'

def summary(directory,rows,historical,costs=None):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    h=Path(historical)
    lock=read(h.with_name('references.lock.json'))
    plan=h.with_name('analysis.lock.json')
    check(sha(h)==lock['historical'] and sha(plan)==lock['analysis'] and
          all(read(plan)[k]==v for k,v in json.loads(encoded(analysis())).items()),'analysis identity')
    hist=read(h)
    ext=read(PROJECT/'configs/p0_external.json')['rows']
    def index(items,arms):
        idx={(r['dataset'],r['arm'],int(r['seed'])):r for r in items}
        check(len(idx)==len(items) and set(idx)=={(d,a,s) for d in DATA for a in arms for s in SEEDS},'key set')
        return idx
    idx=index(rows,ARMS)
    idx.update(index(hist,HISTORY.values()))
    idx.update(index([v for v in ext if v['arm'] in ('00','MModalCC')],('00','MModalCC')))
    tables=defaultdict(list)
    result=dict(blind=blind_plan(),references=sha(h),datasets={},files={})
    check(all(r.get('points') for r in rows) or not any(r.get('points') for r in rows),'partial curves')
    result['curves']='provided' if all(r.get('points') for r in rows) else 'not_supplied'
    for ds in DATA:
        record={}
        if result['curves']=='provided':
            curve_series=defaultdict(dict)
            for seed in SEEDS:
                curves={}
                for arm in ARMS+tuple(HISTORY.values()):
                    row=idx[ds,arm,seed]
                    if arm in HISTORY.values() and row['paired']['val']['whole']!='yes':
                        continue
                    points=row['points']
                    check([p.get('iter',p.get('step')) for p in points]==list(range(1000,10001,1000)),'validation curve steps')
                    best=max(points,key=lambda p:(utility(p['metrics']),-p.get('iter',p.get('step'))))
                    check(best['metrics']==row['val_metrics'],'curve selected point')
                    curves[arm]=points
                for t in range(10):
                    for m in METRICS:
                        vals=compare({a:dec(v[t]['metrics'][m]) for a,v in curves.items()})
                        for key,value in vals.items():
                            curve_series[(t+1)*1000,m,key][seed]=value
            for (step,m,key),v in curve_series.items():
                tables['curves'].append(dict(dataset=ds,step=step,metric=m,comparison=key,**series(v)))
        result['datasets'][ds]=record
        cost,lat=cost_summary(ds,costs or [],hist)
        record['cost']=cost
        tables['latency_delta'].extend(lat)
        triples={}
        directions=defaultdict(dict)
        for split in ('val','test'):
            metric_key='val_metrics' if split=='val' else 'metrics'
            scores=defaultdict(dict)
            grouped_series=defaultdict(dict)
            expected=idx[ds,'P',1111].get(split+'_cider')
            if not expected:
                expected=idx[ds,'l3',1111][split+'_cider']
            ids=expected['ids']
            groups,parent,partition=fixed_slices(ds,split,ids,idx[ds,'P',1111]['small'])
            if split=='val':
                for pair in BLIND:
                    for seed in SEEDS:
                        for g,subset in groups.items():
                            for kind in result['blind']['types']:
                                if (kind=='false_alarm_template_only' and g!='template'):
                                    continue
                                tables['blind_pending'].append(dict(dataset=ds,comparison=pair,seed=seed,group=g,
                                    evaluation=kind,N=len(subset),status='pending',E=None,J=None,correction_rate=None))
            for seed in SEEDS:
                items={}
                sliced={}
                for arm in ARMS+tuple(HISTORY.values())+(('00','MModalCC') if split=='test' else ()):
                    row=idx[ds,arm,seed]
                    if arm in HISTORY.values() and row['paired'][split]['whole']!='yes':
                        continue
                    m=row[metric_key]
                    utility(m)
                    items[arm]=m
                    tables['runs'].append(dict(dataset=ds,split=split,arm=arm,seed=seed,**m))
                    if arm in ('00','MModalCC') or (arm in HISTORY.values() and row['paired'][split]['image']!='yes'):
                        continue
                    vals=bound_scores(row[split+'_cider'],m['CIDEr'],ids)
                    sliced[arm]=grouped(vals,groups,parent)
                    for group,(n,avg) in sliced[arm].items():
                        tables['slices'].append(dict(dataset=ds,split=split,arm=arm,seed=seed,group=group,n=n,CIDEr=avg))
                if split=='val' and all(a in items for a in ('l3','RP','G')):
                    triples[seed]=tuple(items[a]['CIDEr'] for a in ('l3','RP','G'))
                for k in METRICS:
                    vals=compare({a:dec(v[k]) for a,v in items.items()})
                    if 'l3-RP' in vals:
                        directions[split,k][seed]=vals['l3-RP']
                    for key,v in vals.items():
                        scores[k,key][seed]=v
                for pair in PAIRS:
                    a,b=pair.split('-')
                    if a not in sliced or b not in sliced:
                        continue
                    total=0
                    for g,(n,x) in sliced[a].items():
                        diff=x-sliced[b][g][1]
                        part=diff*n/len(ids) if g in partition else None
                        if part is not None:
                            total+=part
                            grouped_series[pair,g,'contribution'][seed]=dec(part)
                        grouped_series[pair,g,'difference'][seed]=dec(diff)
                        tables['slice_pairs'].append(dict(dataset=ds,split=split,comparison=pair,seed=seed,group=g,n=n,difference=diff,contribution=part))
                    if partition:
                        error=abs(total-(items[a]['CIDEr']-items[b]['CIDEr']))
                        check(error<=1e-7,'partition reconstruction')
                        tables['reconstruction'].append(dict(dataset=ds,comparison=pair,seed=seed,error=error))
            for (m,key),v in scores.items():
                tables['paired'].append(dict(dataset=ds,split=split,metric=m,comparison=key,**series(v)))
            for (key,g,kind),v in grouped_series.items():
                tables['slice_stats'].append(dict(dataset=ds,split=split,comparison=key,group=g,quantity=kind,**series(v)))
        record['quality']=quality(triples)
        record['state']=verdict(record['quality']['full']['state'],cost['l3']['P_budget']['state'])
        record['directions']={s:{m:direction(directions[s,m]) for m in METRICS} for s in ('val','test')}
        record['TEST_disagreement']={}
        for k in METRICS:
            a,b=(record['directions'][s][k]['full']['mean'] for s in ('val','test'))
            record['TEST_disagreement'][k]=None if a is None or b is None else dec(a)*dec(b)<0
    for name,table in sorted(tables.items()):
        if not table:
            continue
        stream=io.StringIO(newline='')
        writer=csv.DictWriter(stream,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
        result['files'][name+'.csv']=publish(directory/(name+'.csv'),stream.getvalue().encode('utf-8-sig'))
    publish(directory/'lsce_report.json',result)
    return result
