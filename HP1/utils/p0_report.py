"""Fixed P0 comparisons. No model loading, scoring, selection or automated judgments."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev

from utils.a0_grid_protocol import DATASETS, OFFICIAL, STRATA_SHA256, validation_groups
from utils.a0_grid_report import aggregate_cider, overlap_slices, load_parent_map
from utils.checkpoint_integrity import sha256_file
from utils.semantic_controls import SEEDS, METRICS
from utils.semantic_control_audit import read

PROJECT = Path(__file__).resolve().parents[1]
ARMS = ('grid','grid_pos','rn101','rn101_pos')
G,P,R,RP = ARMS
PAIRS = [(G,R),(R,RP),(G,P),(P,RP),(G,RP)]
HISTORY = ('00','01','10','11','MModalCC')
ERRORS = ('omission','wrong_class','wrong_direction','wrong_location','false_alarm','other_error')
UNKNOWN = ('pending','ambiguous','unjudgeable','conflict')
TYPES = ('road','building','appearance','disappearance','vertical','horizontal','center','relative')
RULES = {
    'unit':'VAL image and type. Both predictions must be judgeable for the same type, image and seed.',
    'eligibility':'Require at least one explicit supporting reference and none contradicting. '
                  'Record conflicts, ambiguous references, location-only mentions and absent types separately.',
    'spatial':'Require identical object, time and checkable orientation. Flag inconsistent transforms separately.',
    'false_alarm':'For five-reference no-change templates mark explicit claims of change as false alarms.',
    'blind':'Read independent randomized codes only. Record verbatim support and rationale for each decision.',
    'errors':list(ERRORS), 'unresolved':list(UNKNOWN), 'pair_spec':[list(p) for p in PAIRS],
    'reference_states':['eligible','absent','location_only','orientation_conflict']+list(UNKNOWN)
}


def _bytes(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')


def _hash(obj):
    return hashlib.sha256(_bytes(obj)).hexdigest()


def _write(path,obj):
    data = _bytes(obj)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Conflicting existing artifact: '+str(path))
    else:
        with path.open('xb') as stream:
            stream.write(data)
    return hashlib.sha256(data).hexdigest()


def bind_cider(ids, values, corpus, expected):
    """Call at scorer boundary with its actual traversal order. Preserve that order in arrays."""
    ids = list(map(str,ids))
    scores = list(map(float,values))
    if not ids or len(ids)!=len(set(ids)) or len(scores)!=len(ids):
        raise ValueError('Duplicate, missing or excess CIDEr items')
    if any(not math.isfinite(x) or x<0 for x in scores+[float(corpus),float(expected)]):
        raise ValueError('Bad CIDEr value')
    if any(abs(v-float(expected))>1e-7 for v in (float(corpus),mean(scores))):
        raise ValueError('CIDEr corpus or image average differs from frozen score')
    return dict(ids=ids,values=scores,corpus=float(corpus),cider_id_order_sha=_hash(ids),
                binding_sha256=_hash([ids,scores,float(corpus)]))


def checked_values(bound,expected,ids):
    regenerated = bind_cider(bound['ids'],bound['values'],bound['corpus'],expected)
    if regenerated!=bound or set(ids)!=set(bound['ids']) or len(ids)!=len(bound['ids']):
        raise ValueError('CIDEr ID/value binding or coverage mismatch')
    return {sample:bound['values'][i] for i,sample in enumerate(bound['ids'])}


def preregister(directory,references):
    groups=validation_groups(PROJECT)
    directory=Path(directory)
    units={}
    source={}
    keys=[]
    if set(references)!=set(DATASETS):
        raise ValueError('Both VAL reference sources required')
    for ds in DATASETS:
        source[ds]=sha256_file(references[ds])
        group=groups[ds]
        captions=defaultdict(list)
        for row in read(references[ds])['annotations']:
            sample=str(row['image_id'])
            if sample in group['ids']:
                captions[sample].append(row['caption'])
        if set(captions)!=set(group['ids']):
            raise ValueError('Incomplete VAL reference collection: '+ds)
        template=set(group['template_match_ids'])
        units[ds]={}
        for sample,stratum in sorted(group['ids'].items()):
            states={k:'pending' for k in TYPES}
            if sample in template:
                if len(captions[sample])!=5:
                    raise ValueError('Expected five template references')
                states['false_alarm']='eligible'
            units[ds][sample]=dict(references=captions[sample],stratum=stratum,
                missed_candidate=stratum in ('all_missed','some_missed'),states=states)
            keys.extend([[ds,sample,seed,arm] for seed in SEEDS for arm in ARMS])
    directory.mkdir(parents=True,exist_ok=True)
    blind_path=directory/'private_blind_map.json'
    if blind_path.exists():
        blind=read(blind_path)
        if sorted(blind.values())!=sorted(keys):
            raise ValueError('Conflicting blinding assignment')
    else:
        rng=random.SystemRandom()
        rng.shuffle(keys)
        blind={'V%06d'%i:k for i,k in enumerate(keys)}
    result=dict(reference_sha256=source,strata_sha256=STRATA_SHA256,
                reference_eligibility_sha=_write(directory/'reference_eligibility.json',units),
                blind_map_sha=_write(blind_path,blind),rules=RULES)
    _write(directory/'preregistration.json',result)
    return result


def registered(directory):
    directory=Path(directory)
    p=read(directory/'preregistration.json')
    units=read(directory/'reference_eligibility.json')
    blind=read(directory/'private_blind_map.json')
    if (p['rules']!=RULES or p['strata_sha256']!=STRATA_SHA256
            or _hash(units)!=p['reference_eligibility_sha'] or _hash(blind)!=p['blind_map_sha']):
        raise ValueError('Pre-registration mismatch')
    return units,blind


def judgments(directory,reference_reviews=None,prediction_reviews=None):
    """Sparse manual returns, keyed by dataset/sample/type and by blind code/type.

    Each submitted decision is {status, evidence, reviewer}. No model-derived labels.
    """
    units,blind=registered(directory)
    reverse={tuple(key):code for code,key in blind.items()}
    def ingest(row,options):
        if (row.get('status') not in options or not row.get('evidence') or not row.get('reviewer')):
            raise ValueError('Missing human judgment or supporting evidence')
        return row['status']
    for ds,samples in (reference_reviews or {}).items():
        for sample,decisions in samples.items():
            for kind,row in decisions.items():
                if kind not in TYPES:
                    raise ValueError('Unknown reference type')
                units[ds][sample]['states'][kind]=ingest(row,RULES['reference_states'])
    outcomes={}
    for code,decisions in (prediction_reviews or {}).items():
        ds,sample,seed,arm=blind[code]
        for kind,row in decisions.items():
            if kind not in units[ds][sample]['states']:
                raise ValueError('Outside pre-registered population')
            outcomes[code,kind]=ingest(row,('correct',)+ERRORS+UNKNOWN)
    totals=defaultdict(Counter)
    for ds,samples in units.items():
        for sample,unit in samples.items():
            for kind,state in unit['states'].items():
                for seed in SEEDS:
                    for old,new in PAIRS:
                        key='/'.join([ds,str(seed),old+'->'+new,kind,unit['stratum']])
                        counts=totals[key]
                        counts['population']+=1
                        counts['reference_'+state]+=1
                        if state!='eligible':
                            continue
                        a,b=[outcomes.get((reverse[ds,sample,seed,g],kind),'pending') for g in (old,new)]
                        counts[a+'->'+b]+=1
                        if a in UNKNOWN or b in UNKNOWN:
                            counts['unresolved']+=1
                            continue
                        counts['denominator']+=1
                        label=('persistent_correct' if b=='correct' else 'new_error') if a=='correct' else (
                            'corrected' if b=='correct' else 'persistent_error')
                        counts[label]+=1
    for row in totals.values():
        for k in ('corrected','new_error','persistent_correct','persistent_error','denominator'):
            row.setdefault(k,0)
        row['coverage']=row['denominator']/row['population']
    return dict(totals)


def _index(rows,arms):
    index={(r['dataset'],r['arm'],r['seed']):r for r in rows}
    if len(index)!=len(rows) or set(index)!={(d,a,s) for d in DATASETS for a in arms for s in SEEDS}:
        raise ValueError('Unexpected or duplicate logical keys')
    return index


def statistics(rows):
    ext=read(PROJECT/'configs/p0_external.json')['rows']
    lookup=_index(rows,ARMS)
    lookup.update(_index(ext,HISTORY))
    out=[]
    for d in DATASETS:
        for metric in METRICS:
            series=defaultdict(list)
            for seed in SEEDS:
                vals={arm:Decimal(str(lookup[d,arm,seed]['metrics'][metric])) for arm in ARMS+HISTORY}
                if any(not x.is_finite() or x<0 for x in vals.values()):
                    raise ValueError('Bad score')
                g,p,r,rp=[vals[a] for a in ARMS]
                if (rp-g!=(r-g)+(rp-r) or rp-g!=(p-g)+(rp-p) or
                        (rp-r)-(p-g)!=(rp-p)-(r-g)):
                    raise ArithmeticError('Paired identity failed')
                for key,v in vals.items():
                    series[key].append(v)
                for a,b in PAIRS:
                    series[b+'-'+a].append(vals[b]-vals[a])
                for arm in ARMS:
                    for base in ('00','11','MModalCC'):
                        series[arm+'-'+base].append(vals[arm]-vals[base])
                series['content_average'].append(((r-g)+(rp-p))/2)
                series['position_average'].append(((p-g)+(rp-r))/2)
                series['interaction'].append((rp-r)-(p-g))
            for key,v in series.items():
                out.append(dict(dataset=d,metric=metric,comparison=key,
                    **{str(seed):str(v[i]) for i,seed in enumerate(SEEDS)},
                    mean=str(mean(v)),sample_sd=str(stdev(v)),positive=sum(x>0 for x in v),
                    zero=sum(x==0 for x in v),negative=sum(x<0 for x in v)))
    return out


def _means(data):
    summary={'n':len(data)}
    if not data:
        return summary
    for field in ('valid_pixels','changed_pixels','raw_coverage','nearest_coverage','gate',
                  'summary_norm','gamma','residual_ratio','global_delta_norm','missed_cell_change_pixels',
                  'cnn_area_global_delta','valid_cells','content_norm','global_norm','position_norm',
                  'offset_norm','position_ratio','centered_ratio','delta_k_norm','delta_v_norm',
                  'local_mass','global_mass','fallback_mass','mha_maxerr'):
        vals=[r[field] for r in data if field in r and
              (field not in ('position_ratio','centered_ratio') or r.get('ratio_defined'))]
        if vals:
            if isinstance(vals[0],list):
                if any(len(v)!=8 for v in vals):
                    raise ValueError('Expected eight attention heads')
                summary[field]=[mean(v[i] for v in vals) for i in range(8)]
            else:
                summary[field]=mean(vals)
    summary.update(nonfinite=sum(not x['finite'] for x in data),
                   no_valid_cells=sum(x.get('valid_cells')==0 for x in data),
                   ratio_undefined=sum('ratio_defined' in x and not x['ratio_defined'] for x in data))
    return summary


def _slices(ds,split,ids,group,diagnostics,bound,score):
    parent=None
    if split=='val':
        if set(ids)!=set(group['ids']):
            raise ValueError('VAL ID set mismatch')
        if ds=='second_cc':
            parent=load_parent_map(PROJECT/'configs/a0_grid_second_val_index.json',group)
    slices=overlap_slices(ds,split,ids,group,parent)
    if split=='val':
        slices.update({k:set(v) for k,v in group['validation_strata'].items()})
        slices['template']=set(group['template_match_ids'])
        if diagnostics is not None:
            if set(diagnostics)!=set(ids):
                raise ValueError('VAL diagnostics incomplete')
            slices['raw_change_under_1pct']={k for k,v in diagnostics.items() if 0<v['raw_coverage']<.01}
    sizes={k:len(v) for k,v in slices.items()}
    if split=='test' and sizes['excluded_overlap']!={'second_cc':950,'levir_mci':1924}[ds]:
        raise ValueError('TEST exclusion count changed')
    if parent and (sizes['filename_no_augment']!=595 or sizes['excluded_overlap_parents']!=966
                   or len(set(parent.values()))!=596):
        raise ValueError('VAL overlap changed')
    result={'counts':sizes,'CIDEr':'pending_missing_original_scores'}
    if bound is not None:
        values=checked_values(bound,score,ids)
        result.update(cider_id_order_sha=bound['cider_id_order_sha'], binding_sha256=bound['binding_sha256'],
                      CIDEr=aggregate_cider(values,{k:v for k,v in slices.items() if v},parent))
    if diagnostics is not None:
        result['mechanism']={k:_means([diagnostics[x] for x in sorted(v)]) for k,v in slices.items()}
    return result


def _table(path,rows):
    import io
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data=buf.getvalue().encode('utf-8-sig')
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError('Conflicting CSV: '+str(path))
    else:
        with path.open('xb') as stream:
            stream.write(data)
    return sha256_file(path)


def summary(directory,rows):
    from utils.a0_p0_protocol import rank
    directory=Path(directory)
    units,blind=registered(directory)
    groups=validation_groups(PROJECT)
    paired=statistics(rows)
    val_rank=rank([dict(r,metrics=r['val_metrics']) for r in rows])
    lookup=_index(rows,ARMS)
    slices={}
    full={}
    captions={}
    runs=[]
    receipts={}
    for (ds,arm,seed),row in sorted(lookup.items()):
        key='/'.join([ds,arm,str(seed)])
        slices[key]={}
        receipts[key]={}
        for split in ('val','test'):
            path=row[split+'_prediction']
            predictions=read(path)
            pred={str(x['image_id']):x['caption'] for x in predictions}
            if (len(pred)!=len(predictions) or len(pred)!=OFFICIAL[ds][1 if split=='val' else 2]
                    or set(pred)!=full.setdefault((ds,split),set(pred))):
                raise ValueError('Prediction ID coverage: '+key)
            diagnostics=None
            if split=='val':
                diagnostics=row.get('val_diagnostics')
                if diagnostics is not None and not isinstance(diagnostics,dict):
                    diagnostics=read(diagnostics)
                captions[ds,seed,arm]=pred
            metrics=row['val_metrics' if split=='val' else 'metrics']
            receipts[key][split]=sha256_file(path)
            runs.append(dict(dataset=ds,arm=arm,seed=seed,split=split,
                validation_winner=val_rank[ds][0]['arm']==arm,overall_winner=val_rank['combined'][0]['arm']==arm,
                **{k:metrics[k] for k in METRICS}))
            slices[key][split]=_slices(ds,split,list(pred),groups[ds],diagnostics,
                                        row.get(split+'_cider'),metrics['CIDEr'])
    packet=[dict(code=code,dataset=d,sample=x,caption=captions[d,s,a][x],
                 references=units[d][x]['references'],types=list(units[d][x]['states']))
            for code,(d,x,s,a) in sorted(blind.items())]
    files={'p0_runs.csv':_table(directory/'p0_runs.csv',runs),
           'p0_paired.csv':_table(directory/'p0_paired.csv',paired)}
    for name,obj in [('p0_slices.json',slices),('blind_packet.json',packet),
                     ('judgments_pending.json',judgments(directory)),('prediction_sources.json',receipts)]:
        files[name]=_write(directory/name,obj)
    report=dict(files=files,validation_ranking=val_rank,manual='pending',
                historical_test_known=True,external_sha256=sha256_file(PROJECT/'configs/p0_external.json'),
                preregistration_sha256=sha256_file(directory/'preregistration.json'))
    _write(directory/'p0_report.json',report)
    return report

