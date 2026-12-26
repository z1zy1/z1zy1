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
import re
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
    return reference_view(ds,split,ids,refs)


def reference_view(ds,split,ids,refs):
    require([x['id'] for x in refs['images']]==ids,'reference order')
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
    return _spice(ids,metrics,spice)


def _spice(ids,metrics,spice):
    order = sorted(ids)
    require(spice['input']==order==spice['output']==sorted(spice['java']), 'SPICE order')
    raw = spice['values']
    require(len(raw)==len(spice['mapped'])==len(ids) and all(map(number,raw)), 'Java results')
    by_id = dict(zip(spice['java'],raw))
    require(all(map(number,spice['mapped'])) and spice['mapped']==[by_id[x] for x in order] and
            abs(math.fsum(raw)/len(ids)-metrics['SPICE'])<=1.e-7, 'SPICE mapping')
    return [by_id[x] for x in ids]


def _hash(value):
    return isinstance(value,str) and len(value)==64 and all(x in '0123456789abcdef' for x in value)


def _actual(runtime):
    require(set(runtime)=={'python','version','encoding','java','modules','libraries'} and
            all(type(runtime[k]) is str and runtime[k] for k in ('python','version','encoding','java')),
            'runtime fields')
    for field in ('modules','libraries'):
        records = runtime[field]
        require(isinstance(records,dict) and records and
                all(type(path) is str and path and _hash(value) for path,value in records.items()),
                'actual '+field)
    return digest(runtime)


def approved(ds,deps,proof,lock):
    """Consume the *approved E02 proof*, separately from the generation environment."""
    require(isinstance(proof,dict) and proof.get('ds')==ds and digest(proof)==lock and
            proof.get('version')=='HP13-E02.2','E02 authorization')
    require(proof['dependencies']==digest(deps) and
            proof['normalized']==deps['normalized']==digest(normalize(deps['package'])) and
            proof['raw']==digest(deps['package']), 'E02 dependency substitution')
    require(all(_hash(proof.get(k)) for k in ('old','difference','original','cold','warm','opened')) and
            len({proof[k] for k in ('original','cold','warm')})==3 and
            _actual(proof['runtime'])==proof['observed'], 'E02 runtime evidence')
    return proof['runtime']


def historical(ds,history):
    """Reject incomplete E02 anchors before launching any layout."""
    require(ds in SIZES and history['ds']==ds and history['split']=='val' and history['environment'] and
            isinstance(history['environment'],dict) and history['environment'].get('modules') and
            _hash(history['source']) and _hash(history['inputs']), 'historical environment')
    require(set(history['metrics'])==set(METRICS) and all(map(number,history['metrics'].values())),
            'historical scores')


def compatibility(history,original,cold,warm):
    """Issue a review candidate. External E02 authorization covers differences as well."""
    current = [original,cold,warm]
    ds = original['ds']
    historical(ds,history)
    require([r['layout'] for r in current]==['original','cold','warm'] and
            all(r['ds']==ds and r['split']=='val' and r['inputs']==history['inputs']
                and r['request']==original['request']
                and r['environment']['cwd']==r['attempt_dir'] for r in current), 'old VAL')
    require(all(r['opened_binaries'] and digest(r['opened_binaries'])==r['opened']
                and all(map(_hash,r['opened_binaries'].values())) for r in current),
            'binary inventory')
    require(len({r['attempt_dir'] for r in current})==3 and
            all(_hash(original[k]) and len({r[k] for r in current})==1
                for k in ('tokens','normalized','raw','dependencies','opened')), 'isolation or tokenizer')
    require(original['cache_input']==cold['cache_input']==digest({}) and
            warm['cache_input']==cold['cache_output']!=digest({}), 'warm provenance')
    runtime = original['runtime']
    require(all(_actual(r['runtime'])==_actual(runtime) for r in current),'actual libraries drift')
    ids = original['cider']['ids']
    available = []
    for r in [history]+current:
        require(set(r['metrics'])==set(METRICS),'five scores')
        item = {}
        if 'cider' in r or r is not history:
            cv = r['cider']
            require(cv['ids']==ids and len(cv['values'])==len(ids) and all(map(number,cv['values']))
                    and abs(math.fsum(cv['values'])/len(ids)-r['metrics']['CIDEr'])<=1.e-7,
                    'CIDEr history')
            item['CIDEr'] = cv['values']
        if 'spice' in r or r is not history:
            result = _spice(ids,r['metrics'],r['spice'])
            require(r['spice'].get('original_order',result)==result,'SPICE ID mapping')
            item['SPICE'] = result
        available.append(item)
    for (left,lv),(right,rv) in combinations(zip([history]+current,available),2):
        for k in METRICS:
            a,b = left['metrics'][k],right['metrics'][k]
            require(number(a) and number(b) and abs(a-b)<=1.e-7,'metric mismatch '+k)
        for name in lv.keys() & rv.keys():
            require(all(abs(x-y)<=1.e-7 for x,y in zip(lv[name],rv[name])),name+' vector drift')
    old = history['environment']
    changes = {k:[old.get(k),runtime.get(k)] for k in set(old)|set(runtime)
               if k not in old or k not in runtime or old[k]!=runtime[k]}
    return dict(version='HP13-E02.2',ds=ds,raw=original['raw'],normalized=original['normalized'],
                dependencies=original['dependencies'],old=digest(history),difference=digest(changes),
                opened=original['opened'],
                runtime=runtime,observed=_actual(runtime),original=digest(original),
                cold=digest(cold),warm=digest(warm))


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
    version = java.stderr.strip().splitlines()
    if version and version[0].startswith('Picked up JAVA_TOOL_OPTIONS:'):
        version.pop(0)
    version = chr(10).join(version)
    check(version==params['java_version'].strip())

    def observe(final):
        # Normalize only the request-local replica root. Include Python source,
        # binary extensions and every file-backed shared library in this process.
        modules,libraries = {},{}
        files = {}
        def add(table,path):
            path = Path(path).resolve(strict=True)
            name = '@static/'+path.relative_to(static).as_posix() if static in path.parents else str(path)
            if name not in files:
                h = hashlib.sha256()
                with path.open('rb') as stream:
                    for data in iter(lambda:stream.read(1<<20),b''):
                        h.update(data)
                files[name] = h.hexdigest()
            table[name] = files[name]

        for name,m in list(sys.modules.items()):
            path = getattr(m,'__file__',None)
            if path and Path(path).is_absolute():
                if name.startswith(('pycocoevalcap','pycocotools','eval_utils_spot')):
                    check(static in Path(path).resolve().parents)
                add(modules,path)
        for line in Path('/proc/self/maps').read_text().splitlines():
            row = line.split(None,5)
            if len(row)==6 and row[5].startswith('/') and '.so' in row[5]:
                add(libraries,row[5])
        actual = dict(python=sys.executable,version=sys.version,encoding=locale.getpreferredencoding(False),
                      java=version,modules=modules,libraries=libraries)
        pinned = params['runtime']
        if pinned is not None:
            for k,v in actual.items():
                if not final and isinstance(v,dict):
                    check(v.items()<=pinned[k].items())
                else:
                    check(v==pinned[k])
        return actual

    observe(False)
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
                  spice=ss[0],environment=env,runtime=observe(True),
                  tokens=hashlib.sha256(json.dumps(events,separators=(',',':')).encode()).hexdigest())
    with open('out/result.json','x') as stream:
        json.dump(result,stream,allow_nan=False)


def _safe(p):
    require(p.is_absolute() and p.resolve(strict=True)==p and '\n' not in str(p), 'dependency path')
    return p


def _put(p,obj):
    with p.open('xb') as out:
        out.write(canonical(obj))


def authorization(run):
    from .protocol import Run
    require(type(run) is Run and run.active, 'score authorization')
    run.guard()


def score(work, deps, payload, binding, *, run=None):
    """One physical attempt. The dispatcher owns unique request and retry state."""
    authorization(run)
    req = run.req
    require(req['op'] in ('anchor','valscore','trialscore','testscore') and
            req['role']=='score' and req['split']==payload['split'] and run.key.ds==payload['ds']
            and req['request']==binding['request'] and req['attempt']==binding['attempt'],
            'score grant')
    pinned = None if req['op']=='anchor' else approved(
        run.key.ds,deps,binding['e02'],req['evidence']['E02'])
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
                and src==run.layout_paths['cold']/'cache', 'wrong cold request')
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
                java_version=package['java_version'],runtime=pinned)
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
    binaries = {}
    for event in audit.splitlines():
        if event.startswith('OPEN '):
            _,_,op,path = event.split(' ',3)
            if (op=='R' and re.search(r'[.](?:so(?:[.][0-9]+)*|jar)$',path)
                    and Path(path).is_file()):
                # A guard may also report failed optional probes. Only files
                # in read-only runtime roots count as opened binaries.
                f = Path(path).resolve(strict=True)
                require(f.is_file() and any(f==r or r in f.parents for r in roots),
                        'unexpected binary')
                name = '@static/'+f.relative_to(static).as_posix() if static in f.parents else str(f)
                if name not in binaries:
                    binaries[name] = _file(f)
            if op=='W' and not path.startswith('/proc/') and path!='/dev/null':
                require(any(root in Path(path).parents for root in writable),'unexpected write')
    require(binaries and (pinned is None or digest(binaries)==binding['e02']['opened']),
            'opened runtime differs from E02')
    current = _tree(static)
    if layout=='original':
        current = {k:v for k,v in current.items() if not k.startswith('pycocoevalcap/spice/cache/')}
    require(current==expected and _tree(Path(deps['static']))==expected, 'static write')
    out = json.loads((work/'out/result.json').read_bytes())
    require(out['environment']['cwd']==str(work) and
            (pinned is None or _actual(out['runtime'])==_actual(pinned)), 'actual E02 runtime')
    out['spice']['original_order'] = vectors(payload['ids'],out['metrics'],out['cider'],out['spice'])
    for name in ('ids','reference','prediction'):
        require((work/(name+'.json')).read_bytes()==canonical(payload[name]), 'input drift')
    return dict(out,ds=payload['ds'],inputs=binding['inputs'],request=binding['request'],
                opened=digest(binaries),opened_binaries=binaries,
                uid=req['uid'],step=req['step'],weight=req.get('weight'),ids=digest(payload['ids']),
                prediction=digest(payload['prediction']),reference=digest(payload['reference']),
                generation=binding.get('generation'),
                attempt=binding['attempt'],e02=req['evidence'].get('E02'),
                attempt_dir=str(work),split=payload['split'],layout=layout,cache_input=before,
                cache_output=digest(_tree(dynamic/'cache')),raw=digest(deps['package']),
                normalized=digest(package),access=_file(work/'opens'),dependencies=digest(deps))
