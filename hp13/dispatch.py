"""Single controlled entry. Import, --help and --list never open a view or create roots."""
import argparse
import json
import sys
from .design import (FORMAL, HISTORY,
                     digest, manifest, require, sha)
from .protocol import Run, WEIGHT, boundary, signoff, hex64
from .storage import attempt, record

# Exact top-level schemas prevent an accidental full-dataset or mixed role view.
SCHEMA = {
    'initial':'historical_initial',
    'input':'metadata ids rows',
    'test_input':'metadata ids rows',
    'plan':'train tokens inventory positive',
    'compat':'binding proof segment assets inventory historical_initial old_source first_nonempty',
    'formal':'binding proof segment assets inventory historical_initial',
    'trial':'binding proof segment assets inventory historical_initial',
    'reuse':'identity selected',
    'candidate':'history',
    'authorize':'history trials capacity',
    'resume_check':'main from650 from640',
    'anchor':'payload deps historical',
    'trialscore':'payload deps',
    'valscore':'payload deps',
    'testscore':'payload deps',
    'select':'ledger artifacts',
    'freeze':'winners reloads histories',
    'diagnose':'entries words',
    'analysis':'rows sensitivity parents cases diagnostics',
    'close':'attempts billing archive',
}


def payload(run):
    r,k = run.req,run.key
    raw = boundary(run.view,'payload.json').read_bytes()
    require(sha(raw)==r['payload'],'payload digest')
    p = json.loads(raw)
    op = r['op']
    if op in WEIGHT:
        names = {'rows','words','proof','binding'}
        if op=='compatval':
            names.update(('serializer','original'))
        if op=='reload':
            names.add('targets')
    else:
        names = set(SCHEMA[op].split())
        if op=='initial' and k.ds=='C':
            names.add('n05')
        if op=='plan':
            names.update(('trajectory','anchors') if k.ds=='S' else ('n05',))
        if op=='reuse':
            names.update(('history',) if k.ds=='M' else ('plan','compat','validation'))
        if op in ('formal','trial'):
            if r['start']:
                names.add('restore')
            if r['attempt']>1:
                names.add('committed_prefix')
    require(set(p)==names,'role fields')
    if op in ('initial','compat','trial','formal','plan','reuse') and k.ds=='C':
        from .sampling import verified_n05
        report = p['n05'] if op in ('plan','initial') else p['plan' if op=='reuse' else 'proof']['n05']
        verified_n05(report,k.seed)
        require(digest(report)==r['evidence']['N05'],'N05')
    if op in ('formal','trial'):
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
    if op=='test':
        require(digest([k.uid,r['ids'],r['data'],r['evidence']['G02'],'B04'])==
                r['evidence']['B04.test'],'input approval')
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
        require(validate_plan(k,p['proof'])==r['evidence']['C05.offline'],'C05')
    if op=='reuse' and k.ds!='M':
        from .sampling import validate_plan
        e = r['evidence']
        require(validate_plan(k,p['plan'])==e['C05.offline'] and digest(p['compat'])==e['two_routes']
                and digest(p['validation'])==e['compatval'],'historical receipt drift')
    if op=='compat':
        from .jobs import supplement_steps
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
        if op=='anchor':
            require(p['historical']['inputs']==digest(data) and
                    r['old_val']==digest(p['historical']),'original VAL text')
    return p


def input_check(run,p):
    from .inputs import audit_files, phase_digest
    from .pixels import audit_split
    key,split = run.key,run.req['split']
    receipt = audit_files(key,split,run.view,p['metadata'],p['ids'])
    require(phase_digest(p['rows'])==receipt['phases'],'source phases')
    pixels = audit_split(key,run.view,split,p['rows'],p['ids'],run.req['data'])
    result = dict(files=receipt,pixels=pixels)
    if split=='test':
        result['approval'] = digest([key.uid,receipt['ordered'],pixels['identity'],
                                     run.req['evidence']['G02'],'B04'])
    return result


def score(run,p):
    from . import scoring
    req = run.req
    data = p['payload']
    binding = dict(inputs=digest(data),dependencies=digest(p['deps']),
                   request=req['request'],attempt=req['attempt'])
    receipts = []
    anchor = req['op']=='anchor'
    for layout in (('original','cold','warm') if anchor else ('shared',)):
        run.guard()
        work = run.work/layout
        work.mkdir()
        if layout=='warm':
            binding['cold'] = dict(cache=str(run.work/'cold'/'cache'),sha256=receipts[-1]['cache_output'],
                                   request=req['request'],inputs=binding['inputs'])
        receipt = scoring.score(work,p['deps'],data,dict(binding,layout=layout),run=run)
        record(run.work/(layout+'.json'),receipt,run.guard)
        receipts.append(receipt)
    if anchor:
        return dict(proof=scoring.compatibility(p['historical'],*receipts),physical=3)
    if req['op']!='valscore':
        return receipts[0]
    result = receipts[0]
    candidate = {n:req[n] for n in ('uid','step','weight','ids','initial','plan','environment',
                                     'data','prediction','reference')}
    candidate.update(metrics=result['metrics'],vector=digest(result['cider']),
                     scoring=digest(result),split='val')
    candidate['receipt'] = digest(candidate)
    return candidate


def decisions(history):
    from .reuse import m_links
    require(set(history)=={k.uid for k in HISTORY},'history must be complete')
    for k in HISTORY:
        d = history[k.uid]
        require(d['uid']==k.uid and d['step']==k.old_step and
                d['decision']==digest({n:x for n,x in d.items() if n!='decision'}),'decision identity')
    m_links([history[k.uid] for k in HISTORY if k.ds=='M'])
    return {uid:d['decision'] for uid,d in history.items()}


def review(run,p):
    r,op = run.req,run.req['op']
    evidence = r['evidence']
    if op=='candidate':
        historical = decisions(p['history'])
        for ds,g in [('S','D01'),('C','D02'),('M','D03')]:
            require(digest({k.uid:historical[k.uid] for k in HISTORY if k.ds==ds})==evidence[g],g)
        return signoff(op,historical)
    if op=='authorize':
        from .resources import formal_capacity
        formal_capacity(p['capacity'],r['limits'])
        trials = p['trials']
        require(evidence['E03']==digest(trials) and evidence['E04']==digest(p['capacity']),'technical gate')
        return signoff(op,decisions(p['history']),evidence['D04.candidate'],trials,evidence['E04'])
    if op=='freeze':
        from .evaluation import freeze
        decisions(p['histories'])
        require(digest(p['winners'])==evidence['G01'] and digest(p['reloads'])==evidence['reload'],
                'batch coverage')
        scope = dict(scope=r['scope'],data=r['data'],environment=r['environment'],package=r['package'],
                     authorized=evidence['D04.formal'],ids=r['ids'],vocab=r['vocab'],requests=r['requests'])
        require(set(scope['requests'])=={k.uid for k in FORMAL} and
                len(set(scope['requests'].values()))==len(FORMAL),'unique requests')
        proof = freeze(p['winners'],p['reloads'],p['histories'],digest(scope))
        items = {}
        for k in FORMAL:
            row = p['winners'][k.uid]
            item = r['deployment'][k.uid]
            require(set(item)=={'ids','vocab','environment','data'} and all(map(hex64,item.values())),
                    'deployment identity')
            items[k.uid] = dict(item,request=r['requests'][k.uid],package=r['package'],
                                weight=row['weight'],step=row['step'])
        frozen = dict(items=items,proof=proof,scope=r['scope'])
        return dict(lock=digest(frozen),frozen=frozen)
    require(op=='close','unknown review')
    from .resources import closeout
    return closeout(p['attempts'],p['billing'],p['archive'])


def audit_events(run,p):
    from .evaluation import audit_event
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
        try:
            info = audit_event(item['buffer'],item['text'],words,item.get('event'))
            require(info['slots']==item['length'],'return length')
        except (ValueError,TypeError,IndexError,KeyError):
            info = dict(unverified=True)
        result.append(info)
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
        return adjudicate(key,p)
    if op=='resume_check':
        from .training import compare_trial
        traces = [{int(i):v for i,v in p[n].items()} for n in ('main','from650','from640')]
        return dict(uid=key.uid,proof=compare_trial(*traces))
    if op=='select':
        from .evaluation import select
        winner = select(key,p['ledger'],p['artifacts'])
        return winner
    if op=='analysis':
        from . import analysis
        return dict(comparisons=analysis.comparisons(key.ds,p['rows']),
                    cases=analysis.cases(key.ds,**p['cases']),
                    sensitivity=[analysis.sensitivity(key.ds,**s) for s in p['sensitivity']],
                    parents=[analysis.parent_analysis(**s) for s in p['parents']] if key.ds=='S' else None,
                    diagnostics=[analysis.diagnose(key.ds,set(a),set(b),rho) for a,b,rho in p['diagnostics']])
    raise ValueError('no handler')


def execute(grant):
    """Verify before acquiring an attempt. There is no automatic retry."""
    require(grant and not sys.flags.optimize,'missing approval')
    run = Run(grant)
    data = payload(run)
    with attempt(run):
        obj = handle(run,data)
        return record(run.work/'result.json',obj,run.guard)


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
