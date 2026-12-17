"""Verification independent of training code. Commit prediction and scoring separately."""
from utils.a0_p0_protocol import *
def valid_prediction(path,ids):
    rows=read(path)
    check(len(rows)==len(ids)==len(set(ids)) and {r['image_id'] for r in rows}==set(ids) and
          all(isinstance(v['caption'],str) for v in rows),'prediction coverage')
    return sha(path)

def bundle(folder,binding,ids,reference,refhash,scorer,generate,grade):
    path_ok(folder)
    check(sha(reference)==refhash,'reference')
    prediction=path_ok(folder/'prediction.json')
    scoring=path_ok(folder/'score.json')
    envelope=path_ok(folder/'binding.json')
    expected=dict(binding=binding,reference_sha256=refhash,scorer=scorer,ids=digest(ids))
    if envelope.exists():check(read(envelope)==expected,'wrong prediction request')
    else:
        check(not prediction.exists() and not scoring.exists(),'unbound prediction')
        commit(envelope,expected)
    if not prediction.exists():
        check(not scoring.exists(),'orphan score')
        rows=generate()
        check(len(rows)==len(ids)==len(set(ids)) and {r['image_id'] for r in rows}==set(ids),'generated IDs')
        commit(prediction,rows)
    predhash=valid_prediction(prediction,ids)
    header=dict(binding=binding,prediction_sha256=predhash,reference_sha256=refhash,scorer=scorer)
    identity=path_ok(folder/'prediction.identity.json')
    if not identity.exists():commit(identity,header)
    check(read(identity)==header,'prediction identity')
    if not scoring.exists():
        result=grade(reference,prediction,ids,scorer)
        check(all(result[k]==header[k] for k in ('prediction_sha256','reference_sha256','scorer')),'score inputs')
        numbers(result['metrics'])
        commit(scoring,dict(result,binding=binding))
    score=read(scoring)
    check(all(score[k]==v for k,v in header.items()),'score identity')
    return dict(prediction=str(prediction),score=str(scoring),score_sha256=sha(scoring),
                metrics=numbers(score['metrics']),**header)

def verify_bundle(point,folder,binding,ids,reference,refhash,scorer):
    check(point['prediction']==str(folder/'prediction.json') and point['score']==str(folder/'score.json')
          and sha(point['score'])==point['score_sha256'],'score path or hash')
    def failure(*a):raise ValueError('incomplete artifacts')
    check(bundle(folder,binding,ids,reference,refhash,scorer,failure,failure)==
          {k:v for k,v in point.items() if k not in ('iter','checkpoint','diagnostics','timing')},'point identity')

def freeze_rows(entries,reuse):
    planned=matrix('formal')
    check(len(entries)==24 and set(entries)=={r['logical_key'] for r in planned},'24 keys')
    ranking=[]
    for row in planned:
        key=row['logical_key']
        record=entries[key]
        check(record['logical_key']==key and record['plan_row_sha256']==row['plan_row_sha256'] and
              record['reuse']==(row['arm']=='grid' and reuse[row['dataset']]) and record['strict_load'] is True,key)
        best=select(record['points'])
        check(best==record['best'] and record['accepted_attempt'] and record['evidence_sha256'],key)
        ranking.append(dict(dataset=row['dataset'],seed=int(row['seed']),arm=row['arm'],metrics=best['metrics']))
    return dict(entries=entries,ranking=rank(ranking),reuse=reuse,points=240)

def admit_test(lock,root,r,attempt,fixture=False):
    ident=resolve(root,r,'test',attempt,fixture=fixture)
    base=Path(ident['protocol_root'])
    frozen=path_ok(base/'frozen.json')
    admission=path_ok(base/'test.lock.json')
    check(sha(frozen)==lock['freeze'] and read(admission)==lock and lock['fixture']==fixture,'test lock')
    data=read(frozen)
    entry=data['entries'][r['logical_key']]
    check(data['points']==240 and len(data['entries'])==24 and not entry['reuse'] and
          entry['accepted_attempt']==attempt and entry['config_digest']==ident['config_digest'] and
          entry['evaluation_path']==ident['evaluation_path'] and entry['strict_load'],'test identity')
    return entry

