"""I01: post-freeze descriptive analyses with immutable full-corpus IDF."""
from collections import defaultdict
import math
import re
import statistics

from .design import ALL, FORMAL, HISTORY, Key, POINTS, SEEDS, SIZES, digest, number, require
from .evaluation import METRICS


def _summary(diff):
    mean = statistics.mean(diff)
    sd = statistics.stdev(diff)
    left = [statistics.mean(diff[:i]+diff[i+1:]) for i in range(3)]
    # Independent arithmetic including the three-pair identity for sample SD.
    a,b,c = diff
    other = [math.fsum(diff)/3,math.hypot(a-b,a-c,b-c)/math.sqrt(6),
             (b+c)/2,(a+c)/2,(a+b)/2]
    require(all(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12)
                for x,y in zip([mean,sd]+left,other)), 'summary disagreement')
    return dict(paired=diff,mean=mean,sd=sd,leave_one_out=left,
                positive=sum(x>0 for x in diff),zero=diff.count(0),
                negative=sum(x<0 for x in diff))


def comparisons(ds,rows):
    """rows[arm][str(seed)] is one selected point's complete metrics."""
    require(ds in SIZES and set(rows)<={'NN','P','Pool','Full'} |
            ({'H','G'} if ds!='C' else set()), 'arm set')
    pairs = [('Full','P'),('Full','Pool'),('Pool','P'),('Full','NN')]
    if ds!='C':
        pairs += [('Full','H'),('P','G'),('H','G')]
    result = {}
    for arm,values in rows.items():
        require(set(values)<={str(s) for s in SEEDS},'seed')
        for item in values.values():
            require(set(item)==set(METRICS) and all(map(number,item.values())), 'metrics')
    for left,right in pairs:
        name = left+'-'+right
        if any(len(rows.get(arm,{}))!=3 for arm in (left,right)):
            result[name] = None
            continue
        result[name] = {}
        for metric in METRICS:
            diff = [rows[left][str(s)][metric]-rows[right][str(s)][metric] for s in SEEDS]
            independent = {s:math.fsum([values[str(s)][metric]*(1 if arm==left else -1)
                                        for arm,values in rows.items() if arm in (left,right)])
                           for s in reversed(SEEDS)}
            require(diff==[independent[s] for s in SEEDS], 'paired drift')
            result[name][metric] = _summary(diff)
    if ds!='C':
        result['interaction'] = {} if all(result[k] for k in ('Full-P','H-G','Full-H','P-G')) else None
    for metric in METRICS:
        def values(k):
            return result[k][metric]['paired']
        if all(result[k] for k in ('Full-P','Full-Pool','Pool-P')):
            require(all(abs(a-b-c)<=1.e-12 for a,b,c in zip(values('Full-P'),
                    values('Full-Pool'),values('Pool-P'))), 'decomposition')
        if result.get('interaction') is not None:
            direct = [a-b for a,b in zip(values('Full-P'),values('H-G'))]
            dual = [a-b for a,b in zip(values('Full-H'),values('P-G'))]
            require(all(abs(a-b)<=1.e-12 for a,b in zip(direct,dual)), 'interaction')
            result['interaction'][metric] = _summary(direct)
    return result


def partition(ids, values, excluded, full):
    if values is None or excluded is None or set(ids)!=set(values) or len(ids)!=len(set(ids)):
        return None
    require(number(full) and all(map(number,values.values())), 'CIDEr')
    excluded = set(excluded)
    require(excluded<=set(ids), 'foreign ID')
    parts = []
    for removed in (False,True):
        subset = [i for i in ids if (i in excluded)==removed]
        mean = statistics.mean(values[i] for i in subset) if subset else None
        parts.append(dict(count=len(subset),ids=digest(subset),mean=mean))
    combined = math.fsum(p['count']*(p['mean'] or 0) for p in parts)/len(ids)
    require(abs(combined-full)<=1.e-7, 'full mean')
    return dict(kept=parts[0],removed=parts[1],combined=combined)


def sensitivity(ds,ids,values,full,overlap):
    """S/M supplied historical membership, C independently matched ordered RGB hashes."""
    if values is None or overlap is None:
        return None
    require(len(ids)==SIZES[ds][2] and ds==overlap['ds'], 'condition')
    result = {}
    if ds=='S':
        train,val = set(overlap['reverse_train']),set(overlap['reverse_val'])
        excluded = train|val
        require((len(train),len(val),len(excluded))==(246,31,277),'reverse pairs')
    elif ds=='M':
        excluded = set(overlap['rgb'])
        require(len(excluded)==5,'M overlap')
    else:
        if not all(overlap.get(k) for k in ('test','train','val')):
            return None
        require(set(overlap['test'])==set(ids) and
                all(len(overlap[s])==n for s,n in zip(('train','val','test'),SIZES['C'])) and
                all(isinstance(row,list) and len(row)==3 and all(map(_sha,row))
                    for s in ('train','val','test') for row in overlap[s].values()),'C ordered RGB')
        base = {tuple(hashes) for split in ('train','val') for hashes in overlap[split].values()}
        require(all(len(t)==3 for t in base) and
                all(len(t)==3 for t in overlap['test'].values()), 'RGB A/B and binary map')
        rgb = {t[:2] for t in base}
        excluded = {i for i in ids if tuple(overlap['test'][i][:2]) in rgb}
        with_map = {i for i in ids if tuple(overlap['test'][i]) in base}
        result['including_map'] = partition(ids,values,with_map,full)
    result['primary'] = partition(ids,values,excluded,full)
    return result


def parent_analysis(ids,values,parents,matched):
    if any(x is None for x in (values,parents,matched)):
        return None
    if set(ids)!=set(values) or set(ids)!=set(parents):
        return None
    require(len(set(ids))==len(ids)==1190 and len(matched)==117 and set(matched)<=set(ids),'S VAL')
    groups = defaultdict(list)
    for i in ids:
        groups[parents[i]].append(values[i])
    rejected = {parents[i] for i in matched}
    keep = [i for i in ids if parents[i] not in rejected]
    require((len(groups),len(rejected),len(keep))==(596,112,966), 'S parents')
    return dict(equal=statistics.mean(statistics.mean(v) for v in groups.values()),
                excluded_parents=len(rejected), kept=digest(keep),n=len(keep),
                retained=statistics.mean(values[i] for i in keep))


def diagnose(ds, original, sampled, coverage):
    require(sampled<=original and 0<=coverage<=1 and bool(original)==bool(coverage), 'map')
    if ds=='C':
        require(original<={1},'C binary')
    status = ('empty' if not original else 'miss' if not sampled else
              'partial' if sampled!=original else 'all')
    return status,0<coverage<.01


def _sha(x):
    return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) is not None


def _basis_row(ds,row):
    if (not isinstance(row,dict) or row.get('seed')!=1111 or row.get('split')!='val' or
            not all(_sha(row.get(k)) for k in ('grouping','ids'))):
        return None
    result = {k:row[k] for k in ('seed','split','grouping','ids')}
    for arm in ('Full','Pool'):
        endpoint = row.get(arm)
        key = Key(ds,arm,1111)
        if (not isinstance(endpoint,dict) or endpoint.get('uid')!=key.uid or
                type(endpoint.get('step')) is not int or endpoint['step'] not in POINTS or
                key.old_step is not None and endpoint['step']!=key.old_step or
                not all(_sha(endpoint.get(k)) for k in ('weight','prediction','vector'))):
            return None
        result[arm] = {k:endpoint[k] for k in ('uid','step','weight','prediction','vector')}
    return result


def basis(ds,old,current):
    """Prepare for external approval from D03 and the selected G02 VAL records."""
    require(ds in SIZES,'dataset')
    a = _basis_row(ds,old) if ds=='M' else None
    b = _basis_row(ds,current)
    if b is None or ds=='M' and a is None:
        return None
    return dict(ds=ds,previous=a,current=b,comparison=digest([ds,a,b,'VAL-1111-Full-Pool']))


def cases(ds,old,current,vectors,nonempty,*,authority=None):
    """An unverified change is missing evidence, never a reselection trigger."""
    source = basis(ds,old,current)
    if (not source or not authority or digest(source)!=digest(authority) or
            not isinstance(vectors,dict) or not isinstance(nonempty,dict)):
        return None
    ids = vectors.get('ids')
    if (not isinstance(ids,list) or len(ids)!=SIZES[ds][1] or
            not all(type(i) is str and i for i in ids) or len(set(ids))!=len(ids) or
            set(nonempty)!=set(ids) or digest(ids)!=current['ids'] or
            digest(nonempty)!=current['grouping']):
        return None
    require(all(type(nonempty[i])==bool for i in ids),'case grouping')
    for arm in ('Full','Pool'):
        scores = vectors.get(arm)
        if (not isinstance(scores,dict) or set(scores)!=set(ids) or
                not all(number(scores[i]) for i in ids) or
                digest(dict(ids=ids,values=[scores[i] for i in ids]))!=current[arm]['vector']):
            return None
    same = ds=='M' and source['previous']==source['current']
    diffs = {i:float(vectors['Full'][i])-float(vectors['Pool'][i]) for i in ids}
    return dict(action='retain' if same else 'select',source=source,
                candidates=choose(diffs,nonempty))

def choose(diffs,nonempty):
    if set(diffs)!=set(nonempty):
        return None
    result = {}
    for group in ('positive','negative','empty'):
        items = [(i,float(x)) for i,x in diffs.items()
                 if (not nonempty[i] if group=='empty' else
                     nonempty[i] and (x>0 if group=='positive' else x<0))]
        if not items:
            result[group] = None
            continue
        values = sorted(x for _,x in items)
        require(all(map(math.isfinite,values)),'case scores')
        mid = len(items)//2
        center = values[mid] if len(items)%2 else (values[mid-1]+values[mid])/2.
        if group=='empty':
            center = 0.
        rank = sorted(items,key=lambda t:(abs(t[1]-center),t[0].encode('utf8')))
        result[group] = dict(selected=rank[0][0],center=center,ranking=rank)
    return result

def corpus(ds,split,ids,reference):
    """IDF identity names the complete reference corpus in the scorer's order."""
    return digest([ds,split,ids,reference,'CIDEr.FullCorpus'])


def score_source(score):
    """Independent archive reader: materialize once from each original selected receipt.

    Historical exports retain the original receipt hash and use the audited
    projection's canonical IDs/reference. No vector is invented for a summary.
    """
    item = {k:score[k] for k in ('uid','step','weight','ds','split','ids','prediction','reference',
                                  'metrics')}
    if score['uid'] in {key.uid for key in HISTORY}:
        item['score_file'] = score['score_file']
        item['prediction_file'] = score['prediction_file']
    else:
        item['e02'] = score['e02']
    item['receipt'] = digest(score)
    item['vector'] = digest(score['cider']) if score.get('cider') else None
    item['idf'] = corpus(item['ds'],item['split'],item['ids'],item['reference'])
    return item


def _verify_row(key,split,row,source,selected):
    require(row is not source and (row['uid'],row['ds'],row['split'])==(key.uid,key.ds,split)
            and type(row['step']) is int and row['step'] in POINTS, 'analysis identity')
    require(selected['uid']==key.uid and type(selected['step']) is int and
            (row['step'],row['weight'])==(selected['step'],selected['weight']) and
            (key.old_step is None or key.old_step==row['step']), 'selection mismatch')
    hashes = ('weight','ids','prediction','reference','receipt')
    require(all(_sha(row[k]) for k in hashes) and
            row['idf']==corpus(key.ds,split,row['ids'],row['reference']), 'full IDF')
    require(digest({k:v for k,v in row.items() if k!='cider'})==digest(source),
            'independent score source')
    require(set(row['metrics'])==set(METRICS) and all(map(number,row['metrics'].values())),
            'raw metrics')
    cv = row.get('cider')
    if cv is None:
        return None
    ids = cv['ids']
    require(digest(cv)==row['vector'] and digest(ids)==row['ids'] and
            len(ids)==len(set(ids))==len(cv['values'])==SIZES[key.ds][1 if split=='val' else 2] and
            all(type(i) is str and i for i in ids) and all(map(number,cv['values'])) and
            abs(math.fsum(cv['values'])/len(ids)-row['metrics']['CIDEr'])<=1.e-7,
            'selected full vector')
    return ids,dict(zip(ids,cv['values']))


def _crosscheck(ds,result,archive):
    """Rejoin the independent receipt projection by UID; no ledger indices or arithmetic."""
    for name,row in result.items():
        # Count signs using the primary order. The alternate decomposition
        # is checked separately with the interaction tolerance in comparisons.
        arms = ('Full','P','H','G') if name=='interaction' else tuple(name.split('-'))
        items = [[archive.get(Key(ds,a,s).uid) for a in arms] for s in SEEDS]
        if not all(all(v) for v in items):
            require(row is None,'incomplete comparison')
            continue
        for metric in METRICS:
            values = []
            for group in items:
                v = [q['metrics'][metric] for q in group]
                values.append((v[0]-v[1])-(v[2]-v[3]) if len(v)==4 else v[0]-v[1])
            a,b,c = values
            expected = [a,b,c,math.fsum(values)/3,math.hypot(a-b,a-c,b-c)/math.sqrt(6),
                        (b+c)/2,(a+c)/2,(a+b)/2]
            got = row[metric]
            actual = got['paired']+[got['mean'],got['sd']]+got['leave_one_out']
            require(all(abs(x-y)<=1.e-12 for x,y in zip(expected,actual)) and
                    [got[k] for k in ('positive','zero','negative')]==[
                        sum(x>0 for x in values),values.count(0),sum(x<0 for x in values)],
                    'second summary')


def _strata(ds,ids,data):
    require(set(data)==set(ids),'VAL diagnostic identities')
    labels = ['empty','miss','all','nonempty','low']
    if ds!='C':
        labels.append('partial')
    groups = {k:[] for k in labels}
    for i in ids:
        a,b,rho = data[i]
        legal = {7*x+y for x in range(1,7) for y in range(1,7)} if ds=='S' else {1,2}
        require(a==sorted(set(a)) and b==sorted(set(b)) and all(type(x) is int for x in a+b)
                and set(a)<=legal and number(rho),'native support')
        name,low = diagnose(ds,set(a),set(b),rho)
        groups[name].append(i)
        if a:
            groups['nonempty'].append(i)
        if low:
            groups['low'].append(i)
    sizes = dict(S=[326,13,368,483],M=[689,27,12,605])
    if ds in sizes:
        require([len(groups[k]) for k in ('empty','miss','partial','all')]==sizes[ds],
                'diagnostic counts')
    else:
        require(len(groups['empty'])==754,'C empty')
    return groups


def _paired(ds,groups,vectors):
    report = {}
    for name,ids in groups.items():
        sums = {}
        if ids:
            for uid,(order,values) in vectors.items():
                require(set(ids)<=set(order),'foreign grouping')
                sums[uid] = statistics.mean(values[i] for i in ids)
        report[name] = dict(count=len(ids),ids=digest(ids),means=sums,paired=_cid_pairs(ds,sums))
    return report


def _cid_pairs(ds,means):
    pairs = {}
    for name in comparisons(ds,{}):
        arms = ('Full','P','H','G') if name=='interaction' else tuple(name.split('-'))
        diff = []
        for seed in SEEDS:
            vals = [means.get(Key(ds,a,seed).uid) for a in arms]
            if None not in vals:
                diff.append((vals[0]-vals[1])-(vals[2]-vals[3]) if len(vals)==4 else vals[0]-vals[1])
        pairs[name] = _summary(diff) if len(diff)==3 else None
    return pairs


def _slices(ds,controls,p,vectors,rows,missing):
    val,test = vectors['val'],vectors['test']
    result = {}
    for name in ('sensitivity','parents','diagnostics'):
        data = p[name]
        if name=='parents' and ds!='S':
            require(not data,'S parents only')
            continue
        relevant = test if name=='sensitivity' else val
        if not data or not controls.get(name) or not relevant:
            result[name] = None
            missing.append(name)
            continue
        require(isinstance(data,dict) and controls[name]==digest(data),'group membership '+name)
        ids = next(iter(relevant.values()))[0]
        if name=='diagnostics':
            groups = _strata(ds,ids,data)
            result[name] = _paired(ds,groups,val)
            missing.extend(name+'/'+g for g,v in groups.items() if not v)
        elif name=='parents':
            result[name] = {}
            for uid,(_,values) in val.items():
                item = parent_analysis(ids,values,data.get('parents'),data.get('matched'))
                if item is None:
                    missing.append('parents/'+uid)
                result[name][uid] = item
            for field in ('equal','retained'):
                result[name][field] = _cid_pairs(ds,{u:result[name][u][field] for u in val
                                                      if result[name][u] is not None})
            plain = data.get('unaugmented')
            if not plain:
                missing.append('parents/unaugmented')
            else:
                require(len(plain)==len(set(plain))==595 and set(plain)<=set(ids),'S unaugmented')
                result[name].update(_paired(ds,dict(unaugmented=[i for i in ids if i in set(plain)]),val))
        else:
            result[name] = {}
            for uid,(_,values) in test.items():
                full = rows['test'][uid]['metrics']['CIDEr']
                item = sensitivity(ds,ids,values,full,data)
                if item is None:
                    missing.append(name+'/'+uid)
                result[name][uid] = item
            for rule in (('primary','including_map') if ds=='C' else ('primary',)):
                for part in ('kept','removed'):
                    means = {u:result[name][u][rule][part]['mean'] for u in test if result[name][u]}
                    result[name][rule+'_'+part] = _cid_pairs(ds,means)
    return result


def _approved_cases(ds,p,source,rows,vectors):
    data = p['cases']
    decision = source.get('cases')
    if (not data or not decision or not p['diagnostics'] or
            source['controls'].get('diagnostics')!=digest(p['diagnostics'])):
        return None
    current = data.get('current')
    archive = source['scores']['val']
    nonempty = {i:bool(row[0]) for i,row in p['diagnostics'].items()}
    mapped = {}
    for arm in ('Full','Pool'):
        uid = Key(ds,arm,1111).uid
        if uid not in vectors or uid not in rows or uid not in archive:
            return None
        item = archive[uid]
        endpoint = {k:item[k] for k in ('uid','step','weight','prediction','vector')}
        if not current or current.get(arm)!=endpoint:
            return None
        ids,mapped[arm] = vectors[uid]
    mapped['ids'] = ids
    if ds=='M':
        old = decision.get('previous')
        if not old:
            return None
        for arm in ('Full','Pool'):
            uid = Key(ds,arm,1111).uid
            previous = source.get('legacy',{}).get(uid)
            if not previous or previous!=old.get(arm):
                return None
    return cases(ds,data.get('old'),current,mapped,nonempty,authority=decision)


def _frozen(ds,source,evidence):
    frozen = source['frozen']
    require(digest(frozen)==evidence['G02'] and set(frozen['items'])=={k.uid for k in FORMAL}
            and set(frozen['history'])=={k.uid for k in HISTORY},'G02 inventory')
    if ds=='M':
        require(digest({k.uid:frozen['history'][k.uid] for k in HISTORY if k.ds=='M'})
                ==evidence['D03'],'historical M approval')
    for key in ALL:
        if key.ds!=ds or not source['selected'].get(key.uid):
            continue
        selected = source['selected'][key.uid]
        if key in HISTORY:
            require(digest({k:v for k,v in selected.items() if k!='decision'})==
                    selected['decision']==frozen['history'][key.uid], 'G02 historical decision')
            for split,prefix in (('val','val_'),('test','')):
                item = source['scores'][split].get(key.uid)
                if item:
                    require(_sha(item['prediction_file']) and _sha(item['score_file']) and
                            item['prediction_file']==selected[prefix+'prediction'] and
                            item['score_file']==selected[prefix+'score'], 'historical receipt origin')
        else:
            lock = frozen['items'][key.uid]
            require(selected==dict(uid=key.uid,step=lock['step'],weight=lock['weight']),
                    'G02 selected endpoint')
            val = source['scores']['val'].get(key.uid)
            test = source['scores']['test'].get(key.uid)
            if val:
                require((val['prediction'],val['vector'],val['receipt'])==
                        (lock['val_prediction'],lock['val_vector'],lock['val_scoring']),
                        'G02 VAL receipt')
            if test:
                require(test['ids']==lock['ids'],'G02 TEST order')
            for item in (val,test):
                if item:
                    require(item['e02']==frozen['scorers'][ds], 'G02 scoring version')


def report(ds,p,evidence):
    """Post-H02 only. Consume separately approved source and ledger views.

    sources binds G02 selection, D03 original M endpoints, approved VAL case
    comparison, B04 map summary and overlap/parent memberships. scores is the
    UID-keyed archive projection from score_source for each split. H02 pins
    its TEST part. rows is an independent ledger read with ordered vectors
    where available. The broker must not derive one view from the other.
    """
    source = p['sources']
    require(source['ds']==ds and digest(source)==evidence['I01.sources'] and
            digest(source['scores']['test'])==evidence['H02'],'I01 sources')
    _frozen(ds,source,evidence)
    keys = {k.uid:k for k in ALL if k.ds==ds}
    rows = p['rows']
    require(set(rows)==set(source['scores'])=={'val','test'} and
            set(source['selected'])<=set(keys),'ledger splits')
    missing = []
    vectors = {'val':{},'test':{}}
    primary = defaultdict(dict)
    receipts = set()
    for split in ('val','test'):
        archive = source['scores'][split]
        require(set(rows[split])<=set(keys) and set(archive)<=set(keys),'source dataset')
        common = set()
        for uid,key in keys.items():
            row = rows[split].get(uid)
            item = archive.get(uid)
            selected = source['selected'].get(uid)
            if not row or not item or not selected:
                missing.append(split+'/source/'+uid)
                continue
            pair = _verify_row(key,split,row,item,selected)
            require(row['receipt'] not in receipts,'reused score receipt')
            receipts.add(row['receipt'])
            common.add((row['ids'],row['reference'],row['idf']))
            if pair is None:
                missing.append(split+'/vector/'+uid)
            else:
                vectors[split][uid] = pair
            if split=='test':
                primary[key.arm][str(key.seed)] = row['metrics']
        require(len(common)<=1,'different full corpora')
    result = comparisons(ds,primary)
    tested = {uid:item for uid,item in source['scores']['test'].items()
              if item and item.get('receipt') in receipts and rows['test'].get(uid)
              and source['selected'].get(uid)}
    _crosscheck(ds,result,tested)
    missing.extend('comparison/'+name for name,value in result.items() if value is None)
    slices = _slices(ds,source['controls'],p,vectors,rows,missing)
    chosen = _approved_cases(ds,p,source,rows['val'],vectors['val'])
    if chosen is None:
        missing.append('cases')
    else:
        missing.extend('cases/'+k for k,v in chosen['candidates'].items() if v is None)
    return dict(slices,comparisons=result,cases=chosen,missing=sorted(missing),
                complete=not missing,source=evidence['I01.sources'],seeds=list(SEEDS))
