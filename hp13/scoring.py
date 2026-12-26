"""Model-free score adapter. Call only from the authorized scoring role.

The controller checks sealed inputs, the runtime and a fresh physical attempt.
The descendant receives text and fixed evaluator dependencies only. It inherits
no project imports. The separately pinned access supervisor must be deployed
and requalified on site before this path may be opened.
"""
from collections import Counter
from itertools import combinations
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .design import SIZES, canonical, digest, number, require
from .evaluation import METRICS

EXCEPTION = '240801242b6ee819101bccb5aa0ad1a2189dfc7eddead2f512c985440a539917'
M_ENV = 'c5cb7dde5eb22a620b9945533a5ce02cc169645a4332364b990fc2da5cbe335e'


def _file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def _tree(root):
    require(root.is_dir() and root.resolve()==root, 'package path')
    out = {}
    for p in root.rglob('*'):
        require(not p.is_symlink() and (p.is_dir() or p.is_file()), 'package member')
        if p.is_file():
            require(p.stat().st_nlink==1, 'shared inode')
            out[p.relative_to(root).as_posix()] = _file(p)
    return out


def normalize(raw):
    pkgs = {}
    for path,members in raw['packages'].items():
        name = Path(path).name
        require(name not in pkgs and name in ('pycocoevalcap','pycocotools'), 'package')
        pkgs[name] = dict(members)
        if name=='pycocoevalcap' and pkgs[name].get('tokenizer/tmp9llbj3qv')==EXCEPTION:
            del pkgs[name]['tokenizer/tmp9llbj3qv']
    require(len(pkgs)==2, 'dependencies')
    return dict(raw,packages=pkgs)


def validate(payload):
    require(set(payload)=={'ids','prediction','reference','split','ds'}, 'score view')
    ids,pred,refs = (payload[k] for k in ('ids','prediction','reference'))
    ds,split = payload['ds'],payload['split']
    require(split in ('val','test') and ds in SIZES, 'scope')
    require(len(ids)==len(set(ids))==SIZES[ds][1 if split=='val' else 2], 'ID order')
    require(all(type(i) in (int,str) for i in ids) and len(set(map(type,ids)))==1, 'ID type')
    require([x['image_id'] for x in pred]==ids==[x['id'] for x in refs['images']], 'prediction order')
    require(all(set(x)=={'image_id','caption'} and type(x['caption']) is str for x in pred),
            'model-free predictions')
    require(set(refs)<={'images','annotations','info','licenses','type'} and
            all(set(x)<={'id','file_name','filename'} for x in refs['images']), 'references only')
    rows = refs['annotations']
    require(all(set(x)=={'image_id','caption','id'} and type(x['caption']) is str
                and x['caption'].strip() for x in rows), 'reference')
    require(len(set(x['id'] for x in rows))==len(rows), 'duplicate annotation ID')
    counts = Counter(x['image_id'] for x in rows)
    expected = {2:1,3:3,4:5,5:1218} if ds=='S' and split=='test' else {5:len(ids)}
    require(set(counts)==set(ids) and Counter(counts.values())==expected, 'reference counts')
    return counts


def vectors(ids,metrics,cider,spice):
    require(set(metrics)==set(METRICS) and all(map(number,metrics.values())), 'raw metrics')
    vals = cider['values']
    require(cider['ids']==ids and len(vals)==len(set(ids))==len(ids) and
            all(map(number,vals)) and abs(math.fsum(vals)/len(ids)-metrics['CIDEr'])<=1.e-7,
            'CIDEr order or mean')
    order = sorted(ids)
    require(spice['input']==order==spice['output']==sorted(spice['java']), 'SPICE order')
    raw = spice['values']
    require(len(raw)==len(spice['mapped'])==len(ids) and all(map(number,raw)), 'Java results')
    by_id = dict(zip(spice['java'],raw))
    require(spice['mapped']==[by_id[x] for x in order] and
            abs(math.fsum(raw)/len(ids)-metrics['SPICE'])<=1.e-7, 'SPICE mapping')
    return [by_id[x] for x in ids]


def compatibility(history,original,cold,warm):
    """E02 uses actual pre-registered VAL text. No historic vector is inferred."""
    current = [original,cold,warm]
    require([r['layout'] for r in current]==['original','cold','warm'] and
            all(r['split']=='val' and r['inputs']==history['inputs'] for r in current), 'old VAL')
    require(len({r['attempt_dir'] for r in current})==3 and
            len({r['tokens'] for r in current})==len({r['normalized'] for r in current})==1,
            'isolation or tokenizer')
    require(cold['request']==warm['request'] and warm['cache_input']==cold['cache_output'],
            'warm provenance')
    for left,right in combinations([history]+current,2):
        for k in METRICS:
            a,b = left['metrics'][k],right['metrics'][k]
            require(number(a) and number(b) and abs(a-b)<=1.e-7,'metric mismatch '+k)
        if left is history and 'cider' not in left:
            continue
        a,b = left['cider'],right['cider']
        require(a['ids']==b['ids'] and len(a['values'])==len(b['values'])==len(a['ids']) and
                all(number(x) and number(y) and abs(x-y)<=1.e-7
                    for x,y in zip(a['values'],b['values'])), 'vector drift')
    return digest([history]+current)


def _receiver():
    """Self-contained descendant source, loaded by the guarded interpreter only."""
    import hashlib
    import json
    import locale
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    from types import SimpleNamespace

    def check(ok):
        if not ok:
            raise ValueError('scoring provenance')

    def load(name):
        return json.loads(Path(name+'.json').read_bytes())

    check(sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize)
    params = load('spec')
    static = Path(params['static'])
    check(Path.cwd()==Path(params['cwd']) and static.resolve()==static)
    sys.path.insert(0,str(static))
    from pycocotools import coco
    from pycocoevalcap import eval as evaluator
    from pycocoevalcap.tokenizer import ptbtokenizer as ptb
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.spice import spice
    import eval_utils_spot as entry

    java = subprocess.run(['java','-version'],check=True,capture_output=True,text=True)
    check(java.stderr.strip().endswith(params['java_version'].strip()))
    if params['layout']!='original':
        # Retain the genuine PTB method and JAR. Only remap the temporary
        # filename and pass its absolute path to Java. No shared-root writes.
        def named(**kwargs):
            kwargs['dir'] = str(Path.cwd()/'tmp')
            return tempfile.NamedTemporaryFile(**kwargs)

        def launch(argv,**kwargs):
            check(argv[0]=='java' and Path(argv[-1]).name==argv[-1])
            return subprocess.Popen(argv[:-1]+[str(Path.cwd()/'tmp'/argv[-1])],**kwargs)

        ptb.tempfile = SimpleNamespace(NamedTemporaryFile=named)
        ptb.subprocess = SimpleNamespace(Popen=launch,PIPE=subprocess.PIPE)
        spice.TEMP_DIR = str(Path.cwd()/'tmp')
        spice.CACHE_DIR = str(Path.cwd()/'cache')

    ids = load('ids')
    refs = {i:[] for i in ids}
    for row in load('reference')['annotations']:
        refs[row['image_id']].append(row['caption'])
    expected = [refs,{r['image_id']:[r['caption']] for r in load('prediction')}]
    events,cc,ss,errors = [],[],[],[]
    pt,ci,sp = ptb.PTBTokenizer.tokenize.__code__,Cider.compute_score.__code__,spice.Spice.compute_score.__code__

    def trace(frame,event,result):
        if event!='return' or frame.f_code not in (pt,ci,sp):
            return
        v = frame.f_locals
        try:
            if frame.f_code is pt:
                raw = v['captions_for_image']
                slots,lines = v['image_id'],v['lines']
                check(list(raw)==ids==list(result))
                check({k:[u['caption'] for u in raw[k]] for k in ids}==expected[len(events)])
                check(slots==[k for k in ids for _ in raw[k]])
                check(len(lines)==len(slots) or len(lines)==len(slots)+1 and lines[-1]=='')
                check(all(len(result[k])==len(raw[k]) for k in ids))
                check(v['p_tokenizer'].returncode==0)
                events.append([slots,lines,[result[k] for k in ids]])
            elif frame.f_code is ci:
                cc.append(dict(ids=list(v['gts']),values=list(map(float,result[1]))))
            else:
                check(v['imgIds']==sorted(v['gts']) and list(v['gts'])==ids)
                ss.append(dict(input=[a['image_id'] for a in v['input_data']],output=v['imgIds'],
                               java=[a['image_id'] for a in v['results']],
                               values=[float(a['scores']['All']['f']) for a in v['results']],
                               mapped=[float(a['All']['f']) for a in result[1]]))
        except Exception as exc:
            errors.append(type(exc).__name__)

    sys.setprofile(trace)
    try:
        scores = entry.score_generation('reference.json','prediction.json')
    finally:
        sys.setprofile(None)
    check(not errors and len(events)==2 and len(cc)==len(ss)==1)
    modules = {n:str(Path(m.__file__).resolve()) for n,m in sys.modules.items()
               if n.startswith(('pycocoevalcap','pycocotools','eval_utils_spot')) and getattr(m,'__file__',None)}
    check(all(static in Path(x).parents for x in modules.values()))
    libs = sorted({x.split()[-1] for x in Path('/proc/self/maps').read_text().splitlines()
                   if '/' in x and '.so' in x})
    env = dict(python=sys.executable,version=sys.version,encoding=locale.getpreferredencoding(False),
               java=java.stderr,modules=modules,libraries=libs,cwd=str(Path.cwd()))
    result = dict(metrics={k:float(scores[k]) for k in params['metrics']},cider=cc[0],
                  spice=ss[0],environment=env,
                  tokens=hashlib.sha256(json.dumps(events,separators=(',',':')).encode()).hexdigest())
    with open('out/result.json','x') as stream:
        json.dump(result,stream,allow_nan=False)


def _safe(p):
    require(p.is_absolute() and p.resolve(strict=True)==p and '\n' not in str(p), 'dependency path')
    return p


def _put(p,obj):
    with p.open('xb') as out:
        out.write(canonical(obj))


def score(work, deps, payload, binding, *, run=None):
    """One physical attempt. The dispatcher owns unique request and retry state."""
    from .protocol import Run
    require(type(run) is Run and run.active, 'score authorization')
    run.guard()
    req = run.req
    require(req['op'] in ('anchor','valscore','trialscore','testscore') and
            req['role']=='score' and req['split']==payload['split'] and run.key.ds==payload['ds']
            and req['request']==binding['request'] and req['attempt']==binding['attempt'],
            'score grant')
    work = _safe(Path(work))
    require(not any(work.iterdir()) and binding['request'] and binding['attempt'], 'attempt')
    require(binding['inputs']==digest(payload) and binding['dependencies']==digest(deps), 'binding')
    validate(payload)
    layout = binding['layout']
    require(layout in (('original','cold','warm') if req['op']=='anchor' else ('shared',))
            and work==run.work/layout,'layout or cross-request write')
    package = normalize(deps['package'])
    require(deps['normalized']==digest(package) and
            (payload['ds']!='M' or digest(package)==M_ENV), 'wrong scorer')
    static = _safe(Path(deps['static']))
    require(static not in work.parents and work not in static.parents, 'static isolation')
    expected = {name+'/'+f:v for name,files in package['packages'].items() for f,v in files.items()}
    expected['eval_utils_spot.py'] = package['entry_sha256']
    require(_tree(static)==expected and not os.access(static,os.W_OK) and
            all(not os.access(f,os.W_OK) for f in static.rglob('*')), 'read-only package')
    require({'pycocoevalcap/spice/lib/stanford-corenlp-3.6.0.jar',
             'pycocoevalcap/spice/lib/stanford-corenlp-3.6.0-models.jar',
             'pycocoevalcap/spice/spice-1.0.jar',
             'pycocoevalcap/tokenizer/stanford-corenlp-3.4.1.jar'}<=set(expected),
            'offline dependencies')
    java = Path(shutil.which('java',path='/usr/bin:/bin')).resolve()
    guard,python = _safe(Path(deps['guard'])),_safe(Path(sys.executable).resolve())
    require(os.access(guard,os.X_OK) and not os.access(guard,os.W_OK), 'supervisor')
    require(java==Path(package['java']).resolve() and _file(java)==package['java_sha256'] and
            _file(guard)==deps['guard_sha256'] and _file(python)==deps['python_sha256'], 'runtime')
    roots = [_safe(Path(x)) for x in deps['runtime']]
    system = [Path(sys.prefix).resolve(),Path('/usr'),Path('/etc'),Path('/sys'),Path('/dev/urandom'),
              Path('/dev/random'),Path('/dev/zero'),Path('/dev/tty'),Path('/proc/cgroups'),Path('/proc/devices')]
    require(roots and all(any(p==x or x in p.parents for x in system) for p in roots),
            'system-only reads')
    src = None
    if layout=='warm':
        cold = binding['cold']
        src = _safe(Path(cold['cache']))
        require(cold['request']==binding['request'] and cold['inputs']==binding['inputs']
                and src==run.work/'cold/cache', 'wrong cold request')
        files = _tree(src)
        require(set(files)=={'data.mdb','lock.mdb'} and digest(files)==cold['sha256'], 'cold cache')
    run.guard()
    if layout=='original':
        # The replica is private, not a symlink/hard link to read-only dependencies.
        static = work/'replica'
        static.mkdir()
        for name in expected:
            target = static/name
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(Path(deps['static'])/name,target)
        require(_tree(static)==expected, 'replica')
    dynamic = static/'pycocoevalcap/spice' if layout=='original' else work
    writable = [work/'tmp',work/'out',dynamic/'cache']
    if layout=='original':
        writable.append(dynamic/'tmp')
    for path in writable:
        path.mkdir()
    if layout=='original':
        writable.append(static/'pycocoevalcap/tokenizer')
    if src:
        for name in files:
            shutil.copyfile(src/name,work/'cache'/name)
        require(_tree(work/'cache')==files,'cache copy')
    before = digest(_tree(dynamic/'cache'))
    spec = dict(layout=layout,cwd=str(work),static=str(static),metrics=METRICS,
                java_version=package['java_version'])
    for k in ('ids','reference','prediction','spec'):
        path = work/(k+'.json')
        _put(path,spec if k=='spec' else payload[k])
        roots.append(path)
    roots.append(static)
    policy = work/'access.allow'
    with policy.open('x') as stream:
        for flag,paths in [('R',roots),('W',writable)]:
            for p in paths:
                stream.write(flag+' '+str(p)+'\n')
    tmp = str(work/'tmp')
    env = dict(HOME=tmp,TMPDIR=tmp,LANG='C.UTF-8',LC_ALL='C.UTF-8',PATH='/usr/bin:/bin',
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               JAVA_TOOL_OPTIONS='-XX:-UsePerfData -Djava.io.tmpdir='+tmp+' -Duser.home='+tmp)
    run.guard()
    _put(work/'started.json',dict(binding=digest(binding),start=time.time(),cache=before))
    with (work/'process.log').open('xb') as log:
        subprocess.run([str(guard),str(policy),str(work/'opens'),str(python),'-I','-B',
                        '-c',inspect.getsource(_receiver)+'\n_receiver()'],check=True,
                       cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    run.guard()
    audit = (work/'opens').read_text()
    require('DENIED' not in audit and 'OPEN ' in audit and audit.rstrip().endswith('EXIT 0'),
            'write audit')
    for event in audit.splitlines():
        if event.startswith('OPEN '):
            _,_,op,path = event.split(' ',3)
            if op=='W' and not path.startswith('/proc/') and path!='/dev/null':
                require(any(root in Path(path).parents for root in writable),'unexpected write')
    current = _tree(static)
    if layout=='original':
        current = {k:v for k,v in current.items() if not k.startswith('pycocoevalcap/spice/cache/')}
    require(current==expected and _tree(Path(deps['static']))==expected, 'static write')
    out = json.loads((work/'out/result.json').read_bytes())
    out['spice']['original_order'] = vectors(payload['ids'],out['metrics'],out['cider'],out['spice'])
    for name in ('ids','reference','prediction'):
        require((work/(name+'.json')).read_bytes()==canonical(payload[name]), 'input drift')
    return dict(out,inputs=binding['inputs'],request=binding['request'],attempt=binding['attempt'],
                attempt_dir=str(work),split=payload['split'],layout=layout,cache_input=before,
                cache_output=digest(_tree(dynamic/'cache')),raw=digest(deps['package']),
                normalized=digest(package),access=_file(work/'opens'),dependencies=digest(deps))
