"""Externally issued, immutable role grants. This package has no signer."""
import json
import os
from pathlib import Path
import re
import time

from .design import ALL, FORMAL, HISTORY, TRIAL, SWITCH, POINTS, Key, digest, manifest, require, sha
from .resources import reserve

# Operation -> role, split, prior approved evidence. Reviews are scoped by package and batch.
RULES = {
    'initial': ('audit','metadata','B04'),
    'input': ('audit','dynamic','A03 E01 F03'),
    'test_input': ('audit','test','G02 TEST'),
    'plan': ('sampling','train','A02 A03 E01 F03 B04 C04 B04.coverage B04.labels'),
    'compat': ('compat','train','A02 A03 C04 C05.offline F03 TECH'),
    'compatval': ('generate','val','C05.offline F03 TECH'),
    'reuse': ('audit','metadata','A02 C04 F03'),
    'candidate': ('review','metadata','D01 D02 D03'),
    'anchor': ('score','val','D04.candidate B01 B02'),
    'trial': ('train','train','E02 D04.candidate C05.offline F03'),
    'trialval': ('generate','val','D04.candidate E02 trial650'),
    'trialscore': ('score','val','D04.candidate E02 trialval'),
    'resume_check': ('audit','metadata','D04.candidate E02 trialscore'),
    'authorize': ('review','metadata','D04.candidate E03 E04'),
    'formal': ('train','train','D04.formal E04 C05.offline F03'),
    'val': ('generate','val','D04.formal F01.segment F02.segment F03'),
    'valscore': ('score','val','D04.formal val'),
    'select': ('audit','metadata','D04.formal F01 F02 F03'),
    'reload': ('generate','val','G01 D04.formal'),
    'freeze': ('review','metadata','D04.formal G01 reload'),
    'test': ('generate','test','G02 TEST B04.test'),
    'testscore': ('score','test','G02 TEST H01'),
    'diagnose': ('audit','test','G02 TEST H01'),
    'analysis': ('audit','metadata','H02'),
    'close': ('review','metadata','A01'),
}
TRAIN = ('compat','trial','formal')
BASIC = {'A01','A02','A03','E01','F03'}
WEIGHT = ('compatval','trialval','val','reload','test')


def hex64(s):
    return isinstance(s,str) and re.fullmatch('[a-f0-9]{64}',s) is not None


def safe_id(x):
    require(isinstance(x,str) and re.fullmatch('[A-Za-z0-9][a-zA-Z0-9_-]{0,95}',x), 'unsafe ID')
    return x


def package():
    root = Path(__file__).resolve().parents[1]
    files = list((root/'hp13').glob('*.py'))+[root/p for p in (
        'models/CARD.py','models/transformer_decoder.py','utils/seed.py',
        'utils/semantic_tags.py','utils/semantic_label.py','utils/__init__.py')]
    return digest({p.relative_to(root).as_posix():sha(p.read_bytes()) for p in files})


def signoff(phase, decisions, candidate=None, trials=None, capacity=None, *, common=None):
    """Calculate the document to submit for separate external approval, never sign."""
    require(set(decisions)=={k.uid for k in HISTORY} and all(hex64(v) for v in decisions.values()),
            'incomplete history')
    from .lineage import check_contract, slot, trial_document
    require(common and set(common)=={slot(k) for k in FORMAL},'six shared plans')
    for k in FORMAL:
        check_contract(k,common[slot(k)])
    first = dict(common=common,design='24-M0', positions=manifest(),history=decisions,
                 trials=[k.uid.replace('U1-', 'T11-') for k in TRIAL])
    if phase=='candidate':
        require(candidate is None and trials is None and capacity is None, 'candidate only')
        return first
    require(phase=='authorize' and candidate==digest(first) and hex64(capacity)
            and set(trials)=={k.uid for k in TRIAL},
            'E03/E04')
    seen,packages,scorers = set(),set(),{}
    for k in TRIAL:
        doc = trials[k.uid]
        trial_document(k,doc,candidate)
        require(doc['contract']==digest(common[slot(k)]) and
                scorers.setdefault(k.ds,doc['e02'])==doc['e02'],'trial contract or scorer')
        for token in doc['segments']+doc['parents']+[doc['generation'],doc['score']]:
            require(token not in seen,'duplicate technical evidence')
            seen.add(token)
        packages.add((doc['batch'],doc['package']))
    require(len(packages)==1,'mixed trial batch')
    return dict(candidate=candidate, tested=trials, capacity=capacity,
                formal=[k.uid for k in FORMAL])


def frozen_check(req,key):
    """Verify an opaque batch commitment without disclosing scores to workers."""
    table = req['frozen']
    require(set(table)=={'items','proof','scope','history','scorers'} and hex64(table['proof']) and
            table['scope']==req['scope'] and digest(table)==req['evidence']['G02'],'G02 lock')
    items = table['items']
    require(set(items)=={k.uid for k in FORMAL} and
            len({safe_id(v['request']) for v in items.values()})==len(FORMAL),'frozen inventory')
    item = items[key.uid]
    require([item['step'],item['weight']]==[req['step'],req['weight']] and
            item['ids']==req['ids'] and hex64(item['ids']) and item['package']==req['package'],
            'G02 identity')
    if req['op'] in ('test_input','test'):
        require(item['data']==req['data'],'frozen assets')
    if req['op']=='test':
        require(item['request']==req['request'] and item['environment']==req['environment'] and
                item['data']==req['data'] and item['vocab']==req['vocab'],'G02 projection')
    if req['op']=='testscore':
        require(req['evidence']['E02']==table['scorers'][key.ds],'TEST scoring identity')
    if req['op'] in ('diagnose','testscore'):
        seal = req['seal']
        require(digest(seal)==req['evidence']['H01'] and seal['ids']==req['ids']
                and seal['issued']==digest([key.uid,item,req['evidence']['G02'],req['evidence']['TEST']]),
                'wrong prediction identity')


def validate(req):
    require(req['op'] in RULES and req['protocol']=='HP13-v1.2-r2' and req['design']==digest(manifest()),
            'scope')
    op = req['op']
    role,split,deps = RULES[op]
    key = Key(*req['key']).check(req['switches'])
    require(req['uid']==key.uid and req['role']==role and
            (req['split']==split if split!='dynamic' else req['split'] in ('train','val')), 'role/split/key')
    require(type(req['attempt']) is int and req['attempt']>=1, 'attempt')
    for name in ('request','batch'):
        safe_id(req[name])
    require(all(hex64(req[k]) for k in ('package','payload','environment','data','scope')), 'binding')
    gates = req['evidence']
    needed = BASIC.union(deps.split())
    if op in ('initial','plan','compat','compatval','reuse','input'):
        if op!='input':
            needed.add(dict(S='B02',C='B01',M='B03')[key.ds])
        if key.ds=='C' and op!='input':
            needed.add('N05')
    if key.ds=='C' and op in ('initial','plan','compat','compatval','reuse','trial','formal'):
        from .sampling import N05_PINS
        require(gates.get('N05')==N05_PINS[key.seed],'N05 seed pin')
    if op in TRAIN+('compatval',) or op=='reuse' and key.ds!='M':
        needed.add('C05.contract')
    if op in ('valscore','trialscore','testscore'):
        needed.add('E02')
    if op in ('input','test_input'):
        needed.add('projection')
    if op in ('val','trialval','reload','compatval','valscore','trialscore'):
        needed.add('B04.val')
    if op=='testscore':
        needed.add('B04.test')
    needed.update(dict(reuse=['archive'],compatval=['original'],select=['ledger','originals'],
                       resume_check=['main','from650','from640','trialval'],
                       analysis=['G02','I01.sources']+(['D03'] if key.ds=='M' else [])
                       ).get(op,[]))
    if op=='trial' and req['start']:
        needed.add('main')
    if op in TRAIN:
        needed.add('C04')
        if key.ds=='C':
            needed.add('N05')
    if op=='compat':
        needed.update(('coverage','actions'))
    if op=='trial' and req['start']==0 and key!=TRIAL[0]:
        needed.add('previous_trial')
    if op in ('input','plan','initial'):
        require(key.ds in ('S','C') and req['start']==req['step']==0,'audit key')
    if op=='reuse' and key.ds!='M':
        needed.update(('C05.offline','two_routes','compatval'))
    require(all(hex64(gates.get(g)) for g in needed), 'missing stage evidence')
    require(not req['suspended'] and req['expires']>time.time(), 'expired or frozen')
    start,end = req['start'],req['step']
    require(type(start) is type(end) is int and 0<=start<=end<=10000, 'steps')
    if op in ('initial','plan'):
        require(key.ds in ('S','C') and start==end==0,'audit scope')
    if op in TRAIN+WEIGHT+('initial',):
        require(req['workers']==8 and type(req['workers']) is int, 'loader')
    if op in ('compat','compatval'):
        require(key.group in ('S-Full','C-NN') and req['attempt']==1, 'history scope')
        require((start,end)==(0,2 if op=='compat' else key.old_step),'technical range')
        if op=='compat':
            require(isinstance(req['supplements'],list) and len(req['supplements'])<=2 and
                    all(type(u) is int and 3<=u<=10000 for u in req['supplements']) and
                    hex64(gates.get('supplement')),'supplement permission')
    elif op=='reuse':
        require(key in HISTORY and start==0 and end==key.old_step, 'old step')
    elif op in ('trial','trialval','trialscore','resume_check'):
        require(key in TRIAL and req['technical']==key.uid.replace('U1-','T11-'), 'trial key')
        require((start,end) in ((0,650),(650,651),(640,651)) if op=='trial'
                else start==0 and end==650,'trial bounds')
    elif op=='anchor':
        require(key.group in ('S-Full','C-NN') and start==0 and end==key.old_step, 'anchor')
    elif op in ('formal','val','valscore','select','reload','test_input','test','testscore','diagnose'):
        require(key in FORMAL and end in POINTS, 'formal key')
        if op=='formal':
            require(end==start+1000 and req['order']==FORMAL.index(key)+1, 'formal order')
            if start:
                require(hex64(gates.get('previous_candidate')), 'uncommitted predecessor')
            elif key!=FORMAL[0]:
                require(hex64(gates.get('previous_key')), 'prior key incomplete')
        else:
            require(start==0,'unexpected start')
    if op in ('trial','formal') and start:
        require(hex64(gates.get('restore')),'restore receipt')
    if op=='select':
        require(end==10000,'all ten points')
    if op in ('anchor','valscore','trialscore','testscore'):
        require(all(hex64(req.get(x)) for x in ('reference','ids','prediction')),'score scope')
    if op in ('valscore','trialscore'):
        require(all(hex64(req.get(x)) for x in ('initial','plan','weight')), 'candidate lineage')
    if op in WEIGHT:
        require(hex64(req['weight']), 'missing model identity')
    if op in ('test','test_input','testscore','diagnose','reload'):
        require(req['selection']==[key.uid,end,req['weight']] and hex64(req['weight']), 'selection')
    if op in ('test','testscore','test_input','diagnose'):
        frozen_check(req,key)
    if op=='testscore':
        require(req['evidence']['H01']==digest(req['seal']) and
                req['seal']['prediction']==req['prediction'] and req['seal']['ids']==req['ids'],
                'H01 text seal')
    if req['attempt']>1:
        require(hex64(gates.get('recovery')) and req['previous']==req['attempt']-1, 'retry permission')
    return key


def verify_decisions(req):
    """Verify the relevant D04 packet before even registering a work attempt."""
    _,_,deps = RULES[req['op']]
    if not set(deps.split()) & {'D04.candidate','D04.formal'}:
        return
    evidence = req['evidence']
    first = signoff('candidate',req['history'],common=req['common'])
    require(digest(first)==evidence['D04.candidate'],'candidate packet')
    if 'D04.formal' in deps.split():
        final = signoff('authorize',req['history'],digest(first),req['trials'],evidence['E04'],common=req['common'])
        require(digest(final)==evidence['D04.formal'] and digest(req['trials'])==evidence['E03'],
                'formal packet')
        for k in TRIAL:
            doc = req['trials'][k.uid]
            require(doc['package']==req['package'] and doc['batch']==req['batch'],'trial release')
            if req['op']=='valscore' and k.ds==req['key'][0]:
                require(evidence['E02']==doc['e02'],'changed scorer')


def boundary(root, name, directory=False):
    path = root/name
    require(path.is_absolute() and not Path(name).is_absolute() and root in path.parents
            and path.resolve(strict=True)==path and
            (path.is_dir() if directory else path.is_file()), 'cross-root or symlink')
    return path


def trusted(path):
    """Dedicated unprivileged worker reads supervisor-owned non-writable authorization."""
    require(os.geteuid()!=0 and path.is_absolute() and path.resolve(strict=True)==path
            and path.is_file(), 'external supervisor required')
    for p in [path,*path.parents]:
        require(p.stat().st_uid==0 and p.stat().st_mode & 0o022==0, 'mutable grant')
    raw = path.read_bytes()
    obj = json.loads(raw)
    require(obj['worker']==os.geteuid() and obj['package']==package(), 'worker/code')
    return obj


def validate_tree(req):
    """Do not expose whole historical roots. Each worker receives a minimal view."""
    root = Path(req['root'])
    require(root.is_absolute() and root.resolve(strict=True)==root and root.is_dir()
            and root.name=='CARD-HPU1-'+req['batch'], 'new root')
    sub = Path(req['role'])/req['request']
    view = boundary(root,Path('views')/sub,True)
    out = boundary(root,Path('output')/sub,True)
    require(not os.access(view,os.W_OK) and os.access(out,os.W_OK), 'role mount')
    return view,out


class Permit:
    """One engine lease per route and window, no operator-selected extension."""
    def __init__(self, run, route, supplement=None):
        require(type(run) is Run and run.active, 'inactive')
        self.run,self.key,self.purpose = run,run.key,run.req['op']
        self.route,self.supplement = route,supplement
        self.next = 641 if getattr(run,'resume_commit',None) else run.req['start']+1
        self.observed = 0

    def check(self,key,purpose,u,op):
        self.run.guard()
        require(key==self.key and purpose==self.purpose and self.run.req['op']==purpose,
                'wrong lease')
        require(u==self.next and u<=self.run.req['step'] and
                (op=='step' if self.supplement is None else op=='forward' and u==1), 'update limit')
        self.next += 1

    def reference(self,key,step):
        self.run.guard()
        require(self.purpose=='compat' and self.route=='old' and key==self.key and
                self.observed==step==self.next-2 and step<2, 'old computation boundary')
        self.observed += 1


class Run:
    def __init__(self, grant):
        self.path = Path(grant)
        self.req = trusted(self.path)
        self.identity = digest(self.req)
        self.key = validate(self.req)
        verify_decisions(self.req)
        self.view,self.out = validate_tree(self.req)
        self.active = False
        self.issued = set()
        self.extra = set()

    def guard(self):
        require(self.active and self.req['expires']>time.time() and
                digest(trusted(self.path))==self.identity and
                digest(self.req)==self.identity,'revoked or expired')
        live = trusted(Path(self.req['meter_path']))
        require(live['request']==self.req['request'] and live['grant']==self.identity,
                'stale meter')
        reserve(self.out,self.req['limits'],self.req['role'] in ('compat','train','generate','score'),
                live=live['limits'],close=self.req['op']=='close')

    def issue(self,route='new',supplement=None):
        self.guard()
        op = self.req['op']
        require(op in TRAIN and route in (('old','new') if op=='compat' else ('new',)), 'route')
        if supplement is not None:
            require(op=='compat' and supplement in self.extra, 'supplement scope')
        t = route,supplement
        require(t not in self.issued, 'duplicate lease')
        self.issued.add(t)
        return Permit(self,route,supplement)
