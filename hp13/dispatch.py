"""Single controlled entry. Import, --help and --list never open a view or create roots."""
import argparse
import json
import sys
import subprocess
from .design import (FORMAL, HISTORY,
                     digest, manifest, require, sha)
from .protocol import Run, WEIGHT, boundary, signoff, hex64
from . import lineage, storage

# Exact top-level schemas prevent an accidental full-dataset or mixed role view.
SCHEMA = {
    'initial':'historical_initial',
    'input':'metadata ids rows',
    'test_input':'metadata ids rows',
    'plan':'train tokens inventory positive registration',
    'compat':'binding proof schedule contract assets inventory historical_initial old_source first_nonempty actions',
    'formal':'binding proof schedule contract assets inventory historical_initial',
    'trial':'binding proof schedule contract assets inventory historical_initial',
    'reuse':'identity selected archive',
    'candidate':'history',
    'authorize':'history trials capacity',
    'resume_check':'main from650 from640 raw generation model',
    'anchor':'payload deps historical anchor_identity',
    'trialscore':'payload deps audit e02',
    'valscore':'payload deps audit e02',
    'testscore':'payload deps audit e02',
    'select':'ledger artifacts',
    'freeze':'winners reloads histories',
    'diagnose':'entries words',
    'analysis':'rows sensitivity parents cases diagnostics sources',
    'close':'attempts billing archive',
}


def payload(run):
    r,k = run.req,run.key
    raw = boundary(run.view,'payload.json').read_bytes()
    require(sha(raw)==r['payload'],'payload digest')
    p = json.loads(raw)
    op = r['op']
    if op in WEIGHT:
        names = {'rows','words','proof','binding','audit'}
        if op=='compatval':
            names.update(('serializer','original','contract','origin','identity'))
        if op in ('val','trialval'):
            names.add('segment')
        if op=='reload':
            names.update(('targets','generation','winner'))
    else:
        names = set(SCHEMA[op].split())
        if op=='initial' and k.ds=='C':
            names.add('n05')
        if op=='plan':
            names.update(('trajectory','anchors') if k.ds=='S' else ('n05',))
        if op=='reuse':
            names.update(('history',) if k.ds=='M' else ('plan','compat','validation','contract'))
        if op in ('trialscore','valscore'):
            names.add('generation')
        if op=='formal' and (r['start'] or k!=FORMAL[0]):
            names.add('previous')
        if op=='trial':
            from .design import TRIAL
            if r['start']:
                names.add('main')
            elif k!=TRIAL[0]:
                names.add('previous')
        if op in ('formal','trial'):
            if r['start']:
                names.add('restore')
            if r['attempt']>1:
                names.add('committed_prefix')
    require(set(p)==names,'role fields')
    e = r['evidence']
    if 'contract' in p:
        lineage.authorized_plan(k,p['contract'],e)
    if op in ('initial','compat','trial','formal','plan','reuse') and k.ds=='C':
        from .sampling import verified_n05
        report = p['n05'] if op in ('plan','initial') else p['plan' if op=='reuse' else 'proof']['n05']
        verified_n05(report,k.seed)
        require(digest(report)==r['evidence']['N05'],'N05')
    if op in ('formal','trial'):
        require(p['contract']==r['common'][lineage.slot(k)],'D04 common plan')
        lineage.predecessor(k,r,p)
        if r['start']:
            require(p['restore']['proof']==r['evidence']['restore'],'wrong predecessor')
        base = digest({k:v for k,v in p.items() if k!='committed_prefix'})
        require(base==r['segment_identity'],'changed training input')
        if r['attempt']>1:
            prefix = p['committed_prefix']
            require(digest(prefix)==r['evidence']['recovery'] and r['start']<=prefix['end']<r['step']
                    and set(prefix['hashes'])=={str(u) for u in range(r['start']+1,prefix['end']+1)},
                    'unproven replay boundary')
    if op in ('input','test_input') or op in WEIGHT:
        require(digest(p['rows'])==r['data'],'unapproved input manifest')
    if op=='test_input':
        require(digest(p['ids'])==r['ids'],'audit ID order')
    if 'audit' in p:
        lineage.verify_ticket(k,r,p['audit'])
    if op=='test':
        require(digest(p['binding'])==r['frozen']['items'][k.uid]['binding'],'TEST trained model')
    if op in ('val','trialval'):
        lineage.training_link(k,r,p)
    if op=='compatval':
        historical_link(k,r,p)
    if op=='reload':
        from .evaluation import reload_link
        reload_link(k,r,p)
    if op=='select':
        require(digest(p['ledger'])==e['ledger'] and digest(p['artifacts'])==e['originals'] and
                e['ledger']!=e['originals'],'selection sources')
    if op=='diagnose':
        require(digest(p['words'])==r['frozen']['items'][k.uid]['vocab'],'event vocabulary')
    if op in WEIGHT:
        require(digest(p['words'])==r['vocab'],'generation vocabulary')
        from .jobs import generation_rows
        require(digest(generation_rows(k,r['split'],p['rows']))==r['ids'] and
                p['proof'].get('sha',p['proof'].get('sha256'))==r['weight'] and
                p['proof']['step']==r['step'],'weight/step')
    if op in ('formal','trial','compat'):
        from .jobs import verify_assets
        verify_assets(k,p['assets'],p['inventory'],r['data'])
        from .sampling import validate_plan
        require(validate_plan(k,p['proof'])==e['C05.offline'] and
                p['contract']['plan']==p['proof']['plan'] and
                p['contract']['inventory']==r['data'],'C05')
    if op=='reuse' and k.ds!='M':
        from .sampling import validate_plan
        e = r['evidence']
        require(validate_plan(k,p['plan'])==e['C05.offline'] and digest(p['compat'])==e['two_routes']
                and digest(p['validation'])==e['compatval'],'historical receipt drift')
    if op=='compat':
        from .jobs import supplement_steps, actions
        require(digest(p['actions'])==e['actions'] and p['actions']==actions(k,p['proof'],r['supplements']),
                'route and batch permission')
        first = p['first_nonempty']
        require(digest([p['proof']['stream'],first])==r['evidence']['coverage'] and
                r['supplements']==supplement_steps(k.ds,first) and
                digest([k.uid,r['supplements'],p['proof']['stream']])==r['evidence']['supplement'],
                'unapproved supplemental forward')
        require(hex64(p['old_source']) and p['old_source']==r['source'],'compatibility version')
    if r['role']=='score':
        from .scoring import validate
        data = p['payload']
        require(data['ds']==k.ds and data['split']==r['split'] and
                digest(data['ids'])==r['ids'] and digest(data['prediction'])==r['prediction'] and
                digest(data['reference'])==r['reference'] and digest(p['deps'])==r['environment'],
                'sealed scoring inputs')
        validate(data)
        if op!='anchor':
            from .scoring import approved
            approved(k.ds,p['deps'],p['e02'],e['E02'])
            if op!='testscore':
                lineage.score_link(k,r,p['generation'])
        else:
            from .scoring import historical
            historical(k.ds,p['historical'])
            from .reuse import identity_check
            identity_check(k,p['anchor_identity'])
            require(p['historical']['source']==p['anchor_identity']['val_score'],'old VAL score origin')
            require(p['historical']['inputs']==digest(data) and
                    r['old_val']==digest(p['historical']),'original VAL text')
    return p


def historical_link(k,r,p):
    from .reuse import val_origin
    i = p['identity']
    ids = [row['id'] for row in p['rows']]
    require(digest(ids)==r['ids'] and digest([ids[i:i+64] for i in range(0,len(ids),64)])==
            p['original']['bounds'],'historical VAL projection')
    origin = val_origin(k,i,p['original'],p['contract'],p['binding'],p['serializer'],r['ids'])
    require(origin==p['origin'] and digest(origin)==r['evidence']['original'] and
            origin['step']==r['step'] and i['weight']==r['weight'] and i['vocab']==r['vocab']
            and digest(r['configuration'])==i['config'] and r['environment']==i['backend'],
            'historical VAL authority')


def input_check(run,p):
    from .inputs import audit_files, phase_digest
    from .pixels import audit_split
    key,split = run.key,run.req['split']
    receipt = audit_files(key,split,run.view,p['metadata'],p['ids'],proof=run.req['evidence']['projection'])
    require(phase_digest(p['rows'])==receipt['phases'],'source phases')
    pixels = audit_split(key,run.view,split,p['rows'],p['ids'],run.req['data'],expected=receipt['support'])
    result = dict(files=receipt,pixels=pixels)
    if split in ('val','test'):
        r = run.req
        if split=='test':
            item = r['frozen']['items'][key.uid]
            require(item['vocab']==receipt['generation_vocab'] and
                    item['ids']==receipt['ordered'],'audit vs frozen')
        result['approval'] = lineage.ticket(key,split,receipt,r['data'],r['evidence'].get('G02')
                                            if split=='test' else None)
    return result


def score(run,p):
    from . import scoring
    req = run.req
    data = p['payload']
    binding = dict(inputs=digest(data),dependencies=digest(p['deps']),
                   request=req['request'],attempt=req['attempt'])
    receipts = []
    anchor = req['op']=='anchor'
    if not anchor:
        binding['e02'] = p['e02']
        if 'generation' in p:
            binding['generation'] = digest(p['generation'])
    for layout in (('original','cold','warm') if anchor else ('shared',)):
        run.guard()
        if layout in run.recovered:
            receipts.append(run.recovered[layout])
            continue
        storage.score_intent(run,layout)
        work = run.work/layout
        work.mkdir()
        if layout=='warm':
            binding['cold'] = dict(cache=str(run.layout_paths['cold']/'cache'),sha256=receipts[-1]['cache_output'],
                                   request=req['request'],inputs=binding['inputs'])
        try:
            receipt = scoring.score(work,p['deps'],data,dict(binding,layout=layout),run=run)
        except subprocess.CalledProcessError as exc:
            storage.score_failed(run,layout,exc)
            raise
        if not anchor:
            summary = None
            if 'generation' in p:
                summary = lineage.score_summary(run.key,p['generation'],receipt)
            receipt = dict(raw=receipt,summary=summary)
            if req['op']=='valscore':
                receipt['completion'] = lineage.completion(summary)
        storage.finish_score(run,layout,receipt)
        receipts.append(receipt)
    if anchor:
        return dict(proof=scoring.compatibility(p['historical'],*receipts),physical=3-len(run.recovered),
                    inherited=sorted(run.recovered),logical=3)
    return receipts[0]


def decisions(history):
    from .reuse import m_links
    require(set(history)=={k.uid for k in HISTORY},'history must be complete')
    for k in HISTORY:
        d = history[k.uid]
        require(d['uid']==k.uid and d['step']==k.old_step and
                d['decision']==digest({n:x for n,x in d.items() if n!='decision'}),'decision identity')
    m_links([history[k.uid] for k in HISTORY if k.ds=='M'])
    return {uid:d['decision'] for uid,d in history.items()}


def history_match(r,items):
    historical = decisions(items)
    require(historical==r['history'] and lineage.common_map(items)==r['common'],'signed history drift')
    return historical


def review(run,p):
    r,op = run.req,run.req['op']
    evidence = r['evidence']
    if op=='candidate':
        historical = decisions(p['history'])
        for ds,g in [('S','D01'),('C','D02'),('M','D03')]:
            require(digest({k.uid:historical[k.uid] for k in HISTORY if k.ds==ds})==evidence[g],g)
        return signoff(op,historical,common=lineage.common_map(p['history']))
    if op=='authorize':
        from .resources import formal_capacity
        require(p['capacity']['trial_index']=={uid:digest(v) for uid,v in p['trials'].items()}
                and digest(p['capacity']['trial_index'])==evidence['resume_index'],
                'E04 technical source')
        formal_capacity(p['capacity'],r['limits'])
        trials = p['trials']
        require(evidence['E03']==digest(trials) and evidence['E04']==digest(p['capacity']),'technical gate')
        historical = history_match(r,p['history'])
        require(digest(trials)==evidence['E03'] and
                all(v['package']==r['package'] and v['batch']==r['batch'] for v in trials.values()),
                'E03 batch')
        return signoff(op,historical,evidence['D04.candidate'],trials,evidence['E04'],common=r['common'])
    if op=='freeze':
        from .evaluation import freeze
        history_match(r,p['histories'])
        require(digest(p['winners'])==evidence['G01'] and digest(p['reloads'])==evidence['reload'],
                'batch coverage')
        scope = dict(scope=r['scope'],data=r['data'],environment=r['environment'],package=r['package'],
                     authorized=evidence['D04.formal'],ids=r['ids'],vocab=r['vocab'],requests=r['requests'])
        require(set(scope['requests'])=={k.uid for k in FORMAL} and
                len(set(scope['requests'].values()))==len(FORMAL),'unique requests')
        proof = freeze(p['winners'],p['reloads'],p['histories'],digest(scope))
        items,scorers = {},{}
        for k in FORMAL:
            row = p['winners'][k.uid]
            item = r['deployment'][k.uid]
            require(set(item)=={'ids','vocab','environment','data'} and all(map(hex64,item.values())),
                    'deployment identity')
            g = row['generation']
            require(g['vocab']==item['vocab'] and g['package']==r['package'] and
                    g['batch']==r['batch'] and g['contract']==digest(r['common'][lineage.slot(k)])
                    and scorers.setdefault(k.ds,row['e02'])==row['e02'] and
                    all(d['e02']==row['e02'] for uid,d in r['trials'].items()
                        if uid.startswith('U1-'+k.ds+'-')),'deployment drift')
            items[k.uid] = dict(item,request=r['requests'][k.uid],package=r['package'],
                                weight=row['weight'],step=row['step'],binding=g['binding'],
                                val_prediction=row['prediction'],val_vector=row['vector'],
                                val_scoring=row['scoring'])
        frozen = dict(items=items,proof=proof,scope=r['scope'],history=r['history'],scorers=scorers)
        return dict(lock=digest(frozen),frozen=frozen)
    require(op=='close','unknown review')
    from .resources import closeout
    return closeout(p['attempts'],p['billing'],p['archive'])


def diagnose_one(item,words):
    from .evaluation import audit_event
    try:
        require(item.get('missing') is (item.get('event') is None),'event missing marker')
        info = audit_event(item['buffer'],item['text'],words,item.get('event'))
        require(info['slots']==item['length'],'return length')
        return info
    except (ValueError,TypeError,IndexError,KeyError):
        return dict(unverified=True)


def audit_events(run,p):
    from .design import SIZES
    items = p['entries']
    seal = run.req['seal']
    require(digest(seal)==run.req['evidence']['H01'] and
            len(items)==SIZES[run.key.ds][2] and digest([r['id'] for r in items])==seal['ids'] and
            digest([dict(image_id=r['id'],caption=r['text']) for r in items])==seal['prediction'],
            'unproven text')
    words = {int(k):v for k,v in p['words'].items()}
    result = []
    prev = seal['binding']
    for i,item in enumerate(items):
        require(item['index']==i and item['binding']==seal['binding'] and item['parent']==prev,'event prefix')
        prev = digest(item)
        result.append(diagnose_one(item,words))
    require(prev==seal['head'],'event seal')
    return result


def handle(run,p):
    run.guard()
    op,key = run.req['op'],run.key
    if op in ('input','test_input'):
        return input_check(run,p)
    if op in ('initial','compat','formal','trial','plan') or op in WEIGHT:
        from . import jobs
        return dict(initial=jobs.initial,compat=jobs.compatibility,plan=jobs.plan,formal=jobs.segment,
                    trial=jobs.segment).get(op,jobs.generate)(run,p)
    if run.req['role']=='score':
        return score(run,p)
    if run.req['role']=='review':
        return review(run,p)
    if op=='diagnose':
        return audit_events(run,p)
    if op=='reuse':
        from .reuse import adjudicate
        return adjudicate(key,p,run.req['evidence']['archive'])
    if op=='resume_check':
        return lineage.technical(key,run.req,p)
    if op=='select':
        from .evaluation import select
        winner = select(key,p['ledger'],p['artifacts'])
        g = winner['generation']
        require(g['package']==run.req['package'] and g['batch']==run.req['batch'] and
                g['contract']==digest(run.req['common'][lineage.slot(key)]),'selected provenance')
        return winner
    if op=='analysis':
        from . import analysis
        return analysis.report(key.ds,p,run.req['evidence'])
    raise ValueError('no handler')


def open_request(grant):
    require(grant and not sys.flags.optimize,'missing approval')
    return Run(grant)


def execute(grant):
    """Verify before acquiring an attempt. There is no automatic retry."""
    run = open_request(grant)
    with storage.attempt(run):
        if run.adopted is not None:
            return storage.finish(run,run.adopted)
        run.guard()
        data = payload(run)
        storage.check_prefix(run,data)
        obj = handle(run,data)
        return storage.finish(run,obj)


def main():
    parser = argparse.ArgumentParser(description='HP13 v1.2 single authorized request')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list',action='store_true')
    mode.add_argument('--grant')
    args = parser.parse_args()
    if args.list:
        print(json.dumps(manifest(),indent=2))
    else:
        try:
            print(execute(args.grant))
        except Exception as exc:
            print('request refused or quarantined:',type(exc).__name__,str(exc),file=sys.stderr)
            raise SystemExit(1)


if __name__=='__main__':
    main()
