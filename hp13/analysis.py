"""I01: post-freeze descriptive analyses with immutable full-corpus IDF."""
from collections import defaultdict
import math
import re
import statistics

from .design import POINTS, SEEDS, SIZES, digest, number, require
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
        require(set(overlap['test'])==set(ids),'C ordered RGB')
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
    require(len(set(ids))==len(ids)==1190 and len(matched)==117,'S VAL')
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


def cases(ds,old,current,vectors,nonempty):
    """Validate ordered endpoints before classifying retained or replaced examples.

    vectors holds an explicit ids array and Full/Pool ID-to-score maps. The
    endpoint vector commitment is digest({ids,values}) in the scorer's order,
    never JSON object iteration order. The enclosing signed projection binds
    each selected step to its model, prediction, and vector digests.
    """
    if not current or not vectors or nonempty is None:
        return None
    require(ds in SIZES and current.get('seed')==1111 and current.get('split')=='val','VAL/1111')
    ids = vectors.get('ids')
    if (not isinstance(ids,list) or len(ids)!=SIZES[ds][1] or
            not all(type(i) is str and i for i in ids) or len(set(ids))!=len(ids) or
            set(nonempty)!=set(ids) or digest(ids)!=current.get('ids') or
            digest(nonempty)!=current.get('grouping')):
        return None
    require(all(type(nonempty[i])==bool for i in ids),'case grouping')
    for arm in ('Full','Pool'):
        endpoint = current.get(arm)
        scores = vectors.get(arm)
        if (not isinstance(endpoint,dict) or not isinstance(scores,dict) or
                set(scores)!=set(ids) or endpoint.get('uid')!='U1-%s-%s-1111'%(ds,arm) or
                type(endpoint.get('step')) is not int or endpoint['step'] not in POINTS or
                any(not isinstance(endpoint.get(k),str) or not re.fullmatch('[0-9a-f]{64}',endpoint[k])
                    for k in ('weight','prediction','vector'))):
            return None
        if not all(number(scores[i]) for i in ids):
            return None
        if digest(dict(ids=ids,values=[scores[i] for i in ids]))!=endpoint['vector']:
            return None
    criteria = ('Full','Pool','grouping','ids','seed','split')
    source = {k:current[k] for k in criteria}
    same = ds=='M' and old and all(old.get(k)==current[k] for k in criteria)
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
