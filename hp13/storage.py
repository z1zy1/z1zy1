"""No I/O until admitted. Atomic files and an append-only per-request TEST journal."""
import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from .design import canonical, digest, require, sha
from .protocol import boundary, safe_id, hex64


def sync_dir(root):
    fd = os.open(str(root),os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, write, verify, guard):
    """Same-directory, no replace. Leave failed staging objects for inspection."""
    guard()
    require(path.parent.resolve(strict=True)==path.parent and not path.exists(), 'destination')
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,prefix='.pending-') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    tmp = Path(f.name)
    result = verify(tmp)
    guard()
    os.link(tmp,path)
    sync_dir(path.parent)
    tmp.unlink()  # private staging link only, final inode remains
    sync_dir(path.parent)
    return result


def record(path, obj, guard):
    data = canonical(obj)
    def verify(tmp):
        require(tmp.read_bytes()==data,'readback')
        return sha(data)
    return publish(path,lambda f:f.write(data),verify,guard)


def physical(req):
    return {k:req[k] for k in ('request','uid','op','attempt','batch','package','step','start','split')}


def logical(req):
    # TEST uniqueness spans revisions/batch names. The supervisor reserves one
    # stable registry per role for the entire study, not one per changed scope.
    op = req['op']
    if op in ('candidate','authorize','freeze'):
        return [op]
    if op in ('anchor','analysis'):
        return [op,req['key'][0]]
    if op in ('test','testscore','test_input','compat','compatval','reload','diagnose'):
        return [op,req['uid']]
    return [op,req['uid'],req['split'],req['start'],req['step']]


def invariant(req):
    keys = ('uid','protocol','package','batch','design','request','role','op','split',
            'start','step','scope','environment','data','weight','payload','layout','configuration')
    fields = {k:req.get(k) for k in keys}
    if req['op'] in ('formal','trial'):
        fields['payload'] = req['segment_identity']
    return fields


def database(path):
    require(path.resolve()==path and path.parent.is_dir() and
            (not path.exists() or path.stat().st_nlink==1), 'database path')
    db = sqlite3.connect(str(path),timeout=0,isolation_level='IMMEDIATE')
    db.execute('PRAGMA synchronous=FULL')
    return db


def _note(run,name,obj):
    """Independent durable witness. Registrations survive failed file publication."""
    # Keep raw results inside the request, never in the role-wide registry.
    witness = record(run.work/('witness-'+safe_id(name)+'.json'),obj,run.guard)
    with run.db:
        run.db.execute('INSERT INTO artifacts VALUES (?,?,?,?)',
                       (run.req['request'],run.req['attempt'],name,witness))


def _read(path):
    raw = boundary(path.parent,path.name).read_bytes()
    obj = json.loads(raw)
    require(raw==canonical(obj),'noncanonical recovery evidence')
    return obj


def _recover_part(run,obj,why):
    require(run.adopted is None or canonical(obj)==canonical(run.adopted),why)
    run.adopted = obj


def finish(run,obj):
    """Witness the final object before linking it, so even link failure is recoverable."""
    _note(run,'result',obj)
    return record(run.work/'result.json',obj,run.guard)


def test_binding(req):
    item = req['frozen']['items'][req['uid']]
    binding = dict(invariant(req),permit=req['evidence']['TEST'],freeze=req['evidence']['G02'],
                   ids=req['ids'],vocab=req['vocab'],audit=req['evidence']['B04.test'])
    binding['issued'] = digest([req['uid'],item,binding['freeze'],binding['permit']])
    return binding


def seal_context(run,obj):
    _note(run,'seal-context',obj)
    return record(run.work/'seal-context.json',obj,run.guard)


def _recover_test(run,history):
    r = run.req
    path = boundary(run.out,'predictions.sqlite')
    require(path.stat().st_nlink==1,'journal alias')
    binding = test_binding(r)
    with contextlib.closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=0)) as db:
        db.execute('BEGIN')
        sealed = db.execute('SELECT * FROM seal').fetchall()
        require(db.execute('SELECT * FROM identity').fetchall()==[(digest(binding),)],'journal identity')
        ids = [json.loads(raw)['id'] for raw, in db.execute('SELECT payload FROM entries ORDER BY i')]
        rows,head = _prefix(db,digest(binding),ids,r['attempt']-1,sealed=bool(sealed))
        if not sealed:
            require(run.adopted is None,'unsealed result')
            return
        require(len(set(ids))==len(ids) and digest(ids)==binding['ids'],'sealed ID order')
        seal,pred = _seal(rows,digest(binding),binding['issued'],ids,head)
        require(sealed==[(digest(seal),)],'changed TEST seal')
    contexts = []
    for folder,notes in history:
        if 'seal-context' in notes:
            data = _read(folder/'seal-context.json')
            require(data==notes['seal-context'],'changed TEST context')
            contexts.append(data)
        if (folder/'events.json').exists():
            require(_read(folder/'events.json')==rows,'changed TEST events')
    require(contexts,'unproven TEST context')
    _recover_part(run,dict(contexts[-1],seal=seal,prediction=pred),'different TEST result')
    run.recovered_events = rows


def generation_intent(run):
    require(run.req['op'] in ('val','trialval','reload','compatval'),'generation scope')
    _note(run,'generation',physical(run.req))


def score_failed(run,layout,exc):
    from subprocess import CalledProcessError
    work = run.work/layout
    require(isinstance(exc,CalledProcessError) and exc.returncode!=0 and
            exc.cmd[1:3]==[str(work/'access.allow'),str(work/'opens')] and
            layout in run.layout_paths and layout not in run.recovered and
            not (work/'out/result.json').exists(),'unconfirmed score failure')
    _note(run,'failed-'+layout,dict(code=exc.returncode,
          started=sha(boundary(work,'started.json').read_bytes())))


def score_intent(run,layout):
    require(layout in run.layout_paths and layout not in run.recovered,'completed score layout')
    _note(run,'intent-'+layout,physical(run.req))


def finish_score(run,layout,obj):
    require(layout in run.layout_paths and layout not in run.recovered,'completed score layout')
    _note(run,'layout-'+layout,obj)
    return record(run.work/(layout+'.json'),obj,run.guard)


def _recover_score(run,folder,notes,ident):
    for name in ('original','cold','warm','shared'):
        item = folder/(name+'.json')
        path = folder/name
        receipt = notes.get('layout-'+name)
        intent = notes.get('intent-'+name)
        failure = notes.get('failed-'+name)
        if failure is not None:
            require(intent==ident and receipt is None and failure['code']!=0 and
                    failure['started']==sha(boundary(path,'started.json').read_bytes()),
                    'conflicting layout status')
        if receipt is None:
            require(not item.exists() and not (path/'out/result.json').exists() and
                    (failure is not None or not (path/'started.json').exists()),
                    'recover existing scoring output before retry')
            if intent is not None:
                require(intent==ident,'wrong score attempt')
            continue
        require(intent==ident and name in run.layout_paths and name not in run.recovered
                and (not item.exists() or _read(item)==receipt),'recover existing scoring output')
        raw = receipt['raw'] if name=='shared' else receipt
        require(raw['request']==ident['request'] and raw['attempt']==ident['attempt'] and
                raw['layout']==name and str(path)==raw['attempt_dir'] and
                path.resolve(strict=True)==path and path.is_dir(),'wrong score receipt')
        run.recovered[name] = receipt
        run.layout_paths[name] = path


def _trajectory(folder,r):
    path = folder/'trajectory.jsonl.gz'
    if not path.exists():
        return []
    rows = []
    with gzip.open(boundary(folder,path.name),'rb') as src:
        for line in src:
            row = json.loads(line)
            require(line==canonical(row)+b'\n' and row['step']==r['start']+len(rows)+1<=r['step'],
                    'trajectory discontinuity')
            if rows:
                require(row['rolling']==digest([rows[-1]['rolling'],{k:v for k,v in row.items()
                                                                     if k!='rolling'}]),'trajectory chain')
            rows.append(row)
    return rows


def _commit(folder,r,step,parent,model):
    base = '%05d.'%step
    obj = _read(folder/(base+'committed'))
    require(obj['identity']==physical(r) and obj['step']==step and obj['uid']==r['uid']
            and obj['parent']==parent and ('model' in obj)==model,'committed identity')
    for key in (('state','model') if model else ('state',)):
        proof = _read(folder/(base+key+'.proof'))
        require(proof==obj[key] and proof['step']==step and hex64(proof['parts'])
                and proof['sha']==sha(boundary(folder,base+key+'.pt').read_bytes()),'committed bytes')
    return obj


def _segment(run,folder,r,obj):
    from .design import cursor
    rows = _trajectory(folder,r)
    require(len(rows)==r['step']-r['start'] and obj['start']==r['start'] and obj['end']==r['step']
            and obj['identity']==physical(r) and obj['rolling']==rows[-1]['rolling']
            and obj['cursor']==list(cursor(run.key.ds,r['step'])),'segment closure')
    restore = r['evidence']['restore'] if r['start'] else None
    require(obj['restore']==restore and obj['binding']['uid']==r['uid'],'segment binding')
    parent = restore
    commits = {}
    if r['op']=='trial' and not r['start']:
        commits['640'] = run.resume_commit or _commit(folder,r,640,None,False)
        parent = digest(commits['640'])
    if r['op']=='formal' or not r['start']:
        commits[str(r['step'])] = _commit(folder,r,r['step'],parent,True)
        parent = digest(commits[str(r['step'])])
    traces = {str(x['step']):x for x in rows if r['op']=='trial' and 641<=x['step']<=651}
    require(obj['parent']==parent and obj['commits']==commits and obj['traces']==traces,
            'segment commit or trace')
    return digest(rows)


def stage_segment(run,obj):
    """Record the engine's receipt before gzip close, never a completion claim."""
    require(obj['identity']==physical(run.req) and obj['end']==run.req['step'],'staged identity')
    _note(run,'stage',obj)


def finish_segment(run,obj,path):
    require(path==run.work/'trajectory.jsonl.gz','trajectory path')
    with boundary(run.work,path.name).open('rb') as src:
        os.fsync(src.fileno())
    chain = _segment(run,run.work,run.req,obj)
    staged = run.db.execute("SELECT h FROM artifacts WHERE request=? AND n=? AND name='stage'",
                            (run.req['request'],run.req['attempt'])).fetchone()
    require(staged==(digest(obj),),'staged segment drift')
    _note(run,'segment',dict(chain=chain,result=obj))
    return obj


def _recover_train(run,folder,notes,r):
    rows = _trajectory(folder,r)
    commits = set(p.name for p in folder.glob('*.committed'))
    allowed = {'00640.committed','00650.committed'} if r['op']=='trial' and not r['start'] else (
        {'%05d.committed'%r['step']} if r['op']=='formal' else set())
    require(commits<=allowed,'unrecognized committed step')
    require('segment' not in notes or 'stage' in notes,'missing engine witness')
    if 'stage' in notes:
        # Reading a complete gzip stream checks its trailer and CRC. A missing
        # or truncated stream is never repaired by inventing a shorter prefix.
        obj = notes['stage']
        chain = _segment(run,folder,r,obj)
        if 'segment' in notes:
            require(notes['segment']==dict(chain=chain,result=obj),'changed closed trajectory')
        _recover_part(run,obj,'different segment result')
    else:
        require('%05d.committed'%r['step'] not in commits and len(rows)<r['step']-r['start'],
                'unresolved completed segment')
        if '00640.committed' in commits:
            require(len(rows)>=640 and run.resume_commit is None,'unresolved 640 prefix')
            run.resume_commit = _commit(folder,r,640,None,False)
            run.resume_rows,run.resume_folder = rows[:640],folder
    for row in rows:
        require(run.prior_steps.setdefault(str(row['step']),digest(row))==digest(row),
                'conflicting prior trajectory')


def check_prefix(run,p):
    if run.req['op'] in ('formal','trial') and run.req['attempt']>1:
        prefix = p['committed_prefix']
        require(prefix['hashes']==run.prior_steps and prefix['end']==run.req['start']+len(run.prior_steps),
                'recovery prefix disagrees with retained trajectories')


def restore_local(engine,run):
    import torch
    from .training import fingerprint
    commit = run.resume_commit
    require(commit is not None and commit['step']==640 and run.req['op']=='trial'
            and run.req['start']==0 and run.req['step']==650,'local restore scope')
    raw = boundary(run.resume_folder,'00640.state.pt').read_bytes()
    require(sha(raw)==commit['state']['sha'],'local state bytes')
    state = torch.load(io.BytesIO(raw),map_location='cpu')
    require(fingerprint(state)==commit['state']['parts'] and state['step']==640
            and state['rolling']==run.resume_rows[-1]['rolling'],'local state parts')
    engine.restore(state,None,digest(commit))


def _recover(run):
    r,db = run.req,run.db
    history = []
    for n in range(1,r['attempt']):
        before = dict(r,attempt=n)
        prior = boundary(run.out,'a%04d'%n,True)
        identity = _read(prior/'identity.json')
        require(hex64(identity.pop('approval')) and identity==physical(before),'prior attempt identity')
        query = 'SELECT name,h FROM artifacts WHERE request=? AND n=?'
        notes = {}
        for name,h in db.execute(query,(r['request'],n)):
            body = _read(prior/('witness-'+safe_id(name)+'.json'))
            require(digest(body)==h,'changed recovery witness')
            notes[name] = body
        require({x.name for x in prior.glob('witness-*.json')}==
                {'witness-'+name+'.json' for name in notes},'unregistered witness')
        if 'generation' in notes:
            require(notes['generation']==identity and 'result' in notes,'unresolved generation')
        history.append((prior,notes))
        if r['role']=='score':
            _recover_score(run,prior,notes,identity)
        if r['op'] in ('formal','trial'):
            _recover_train(run,prior,notes,before)
        if 'result' in notes:
            _recover_part(run,notes['result'],'inconsistent completed result')
        if (prior/'result.json').exists():
            require(run.adopted is not None and _read(prior/'result.json')==run.adopted,
                    'recover prior result')
    if r['op']=='test':
        _recover_test(run,history)
    if r['role']=='score':
        expected = list(run.layout_paths)
        require(list(run.recovered)==expected[:len(run.recovered)] and
                (run.adopted is None or len(run.recovered)==len(expected)),'score layout gap')


@contextlib.contextmanager
def attempt(run):
    r = run.req
    registry = Path(r['registry'])
    require(registry.is_absolute() and registry.resolve(strict=True)==registry
            and registry.name==r['role'] and registry.parent.name=='HP13-24-M0','registry')
    run.active = True
    try:
        run.guard()
        with contextlib.closing(database(registry/'claims.sqlite')) as db:
            db.execute('CREATE TABLE IF NOT EXISTS claims (slot TEXT PRIMARY KEY, request TEXT UNIQUE, identity TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS attempts (request TEXT,n INTEGER,status TEXT,'
                       'started REAL,finished REAL,receipt TEXT,PRIMARY KEY(request,n))')
            db.execute('CREATE TABLE IF NOT EXISTS artifacts (request TEXT,n INTEGER,name TEXT,'
                       'h TEXT,PRIMARY KEY(request,n,name))')
            run.db = db
            run.work = run.out/('a%04d'%r['attempt'])
            run.adopted,run.recovered_events,run.resume_commit = None,None,None
            run.resume_rows,run.recovered,run.prior_steps = [],{},{}
            names = ('original','cold','warm') if r['op']=='anchor' else ('shared',)
            run.layout_paths = {name:run.work/name for name in names}
            request = r['request']
            n = r['attempt']
            slot = digest(logical(r))
            ident = digest(invariant(r))
            with db:
                db.execute('BEGIN IMMEDIATE')
                if n==1:
                    db.execute('INSERT INTO claims VALUES (?,?,?)',(slot,request,ident))
                else:
                    require(db.execute('SELECT request,identity FROM claims WHERE slot=?',(slot,)).fetchone()
                            == (request,ident),'retry identity')
                    previous = db.execute('SELECT n,status FROM attempts WHERE request=? ORDER BY n DESC LIMIT 1',
                                          (request,)).fetchone()
                    require(previous and previous[0]==n-1 and previous[1]=='failed','prior attempt unresolved')
                    require(db.execute("SELECT COUNT(*) FROM attempts WHERE request=? AND status='failed'",
                                       (request,)).fetchone()==(n-1,),'incomplete attempt history')
                    _recover(run)
                db.execute('INSERT INTO attempts VALUES (?,?,?,?,NULL,NULL)',(request,n,'pending',time.time()))
            try:
                run.work = run.out/('a%04d'%n)
                run.work.mkdir(mode=0o700)
                record(run.work/'identity.json',dict(physical(r),approval=run.identity),run.guard)
                if run.recovered_events is not None:
                    record(run.work/'events.json',run.recovered_events,run.guard)
                yield
                receipt = sha(boundary(run.work,'result.json').read_bytes())
                status = 'done'
            except BaseException as e:
                status,receipt = 'failed',type(e).__name__
                raise
            finally:
                with db:
                    db.execute('UPDATE attempts SET status=?,finished=?,receipt=? WHERE request=? AND n=?',
                               (status,time.time(),receipt,request,n))
    finally:
        run.active = False


class Journal:
    """One durable intent before inference; an unresolved intent forbids reissue."""
    def __init__(self,path,binding,ids,attempt_no,guard):
        require(ids and len(set(ids))==len(ids) and binding['ids']==digest(ids), 'journal IDs')
        guard()
        require(path.exists()==(attempt_no>1), 'request already issued or missing')
        self.db = db = database(path)
        self.guard,self.ids,self.attempt = guard,tuple(ids),attempt_no
        self.identity = digest(binding)
        self.issued = binding.get("issued")
        self.head = self.identity
        self.count = 0
        if attempt_no==1:
            db.executescript('CREATE TABLE identity(h TEXT PRIMARY KEY);'
                             'CREATE TABLE intent(i INTEGER PRIMARY KEY,a INTEGER);'
                             'CREATE TABLE entries(i INTEGER PRIMARY KEY,payload BLOB,h TEXT);'
                             'CREATE TABLE seal(h TEXT PRIMARY KEY);')
            with db:
                db.execute('INSERT INTO identity VALUES (?)',(self.identity,))
        try:
            with db:
                db.execute('BEGIN IMMEDIATE')
                rows,self.head = _prefix(db,self.identity,self.ids,attempt_no-1)
                self.count = len(rows)
        except BaseException:
            db.close()
            raise

    def begin(self,index):
        self.guard()
        require(self.count==index<len(self.ids),'noncontiguous intent')
        with self.db:
            self.db.execute('INSERT INTO intent VALUES (?,?)',(index,self.attempt))

    def commit(self,index,uid,row):
        self.guard()
        require(index==self.count and uid==self.ids[index] and type(row['text']) is str and
                self.db.execute('SELECT a FROM intent WHERE i=?',(index,)).fetchone()==(self.attempt,),
                'intent or ID mismatch')
        require('missing' not in row or row['missing'] is (row.get('event') is None),
                'contradictory event evidence')
        data = canonical(dict(index=index,id=uid,parent=self.head,binding=self.identity,attempt=self.attempt,
                              text=row['text'],buffer=row['buffer'],length=row['length'],
                              event=row.get('event'),missing=row.get('event') is None))
        with self.db:
            self.db.execute('INSERT INTO entries VALUES (?,?,?)',(index,data,sha(data)))
        self.head,self.count = sha(data),index+1

    def seal(self):
        self.guard()
        require(self.count==len(self.ids),'partial predictions')
        with self.db:
            # The same write transaction reads persisted bytes, verifies the
            # caller's last acknowledged head and publishes the unique seal.
            self.db.execute('BEGIN IMMEDIATE')
            rows,head = _prefix(self.db,self.identity,self.ids,self.attempt)
            require((len(rows),head)==(self.count,self.head),'changed journal head')
            seal,pred = _seal(rows,self.identity,self.issued,self.ids,head)
            self.guard()
            self.db.execute('INSERT INTO seal VALUES (?)',(digest(seal),))
        return seal,pred,rows

    def close(self):
        self.db.close()


def _prefix(db,identity,ids,last_attempt,sealed=False):
    require(db.execute('SELECT * FROM identity').fetchall()==[(identity,)]
            and (sealed or not db.execute('SELECT * FROM seal').fetchall()),'request identity/sealed')
    intent = db.execute('SELECT i,a FROM intent ORDER BY i').fetchall()
    entries = db.execute('SELECT i,payload,h FROM entries ORDER BY i').fetchall()
    require(len(entries)==len(intent)<=len(ids),'execution uncertain')
    head,previous,rows = identity,1,[]
    fields = set('index id parent binding attempt text buffer length event missing'.split())
    for index,(i,raw,h) in enumerate(entries):
        j,a = intent[index]
        require(i==j==index and type(a) is int and previous<=a<=last_attempt,'intent attempt')
        require(type(raw) is bytes and sha(raw)==h,'changed journal bytes')
        obj = json.loads(raw)
        require(isinstance(obj,dict) and set(obj)==fields and canonical(obj)==raw
                and type(obj['index']) is int and obj['index']==index and obj['id']==ids[i]
                and obj['parent']==head and obj['binding']==identity
                and type(obj['attempt']) is int and obj['attempt']==a and type(obj['text']) is str
                and obj['missing'] is (obj['event'] is None),'ambiguous prefix')
        rows.append(obj)
        head,previous = h,a
    return rows,head


def _seal(rows,identity,issued,ids,head):
    require(len(rows)==len(ids),'partial predictions')
    pred = [dict(image_id=x['id'],caption=x['text']) for x in rows]
    seal = dict(binding=identity,head=head,ids=digest(ids),prediction=digest(pred))
    if issued:
        seal['issued'] = issued
    return seal,pred


def save_object(path,obj,guard):
    import torch
    from .training import fingerprint
    expected = fingerprint(obj)
    def verify(tmp):
        read = torch.load(str(tmp),map_location='cpu')
        require(fingerprint(read)==expected,'serialization drift')
        return dict(parts=expected,sha=sha(tmp.read_bytes()),step=obj['step'])
    return publish(path,lambda f:torch.save(obj,f),verify,guard)


def checkpoint(run,u,state,pure):
    proof = dict(identity=physical(run.req),parent=state['parent'],uid=run.key.uid,step=u)
    for name,obj in (('state',state),('model',pure)):
        if obj is not None:
            path = run.work/('%05d.%s.pt'%(u,name))
            proof[name] = save_object(path,obj,run.guard)
            record(path.with_suffix('.proof'),proof[name],run.guard)
    return record(run.work/('%05d.committed'%u),proof,run.guard)


def restore(engine,run,link):
    import torch
    from .training import fingerprint
    root = run.view
    obj = json.loads(boundary(root,link['commit']).read_bytes())
    require(digest(obj)==link['proof'] and obj['uid']==run.key.uid and
            obj['identity']['op']==run.req['op'] and obj['identity']['batch']==run.req['batch']
            and obj['step']==run.req['start'] and obj['parent']==link['parent'],'state parent')
    path = boundary(root,link['state'])
    raw = path.read_bytes()
    require(sha(raw)==obj['state']['sha'],'state bytes')
    state = torch.load(io.BytesIO(raw),map_location='cpu')
    require(fingerprint(state)==obj['state']['parts'] and state['step']==obj['step'],'state parts')
    engine.restore(state,obj['parent'],link['proof'])


def retirement_candidate(commits,uid,batch,approval):
    """Eligibility only. Actual file retirement is a separate custodial operation."""
    require(approval==digest([batch,uid,'two-generations',commits]) and len(commits)>=3,'rolling grant')
    for index,item in enumerate(commits):
        require(item['identity']['batch']==batch and item['uid']==uid and
                item['identity']['op']=='formal' and item['step']==(index+1)*1000
                and item['parent']==(digest(commits[index-1]) if index else None)
                and all(hex64(item[name]['sha']) for name in ('model','state')), 'rolling chain')
    return commits[-3]['state']['sha']
