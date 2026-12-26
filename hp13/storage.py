"""No I/O until admitted. Atomic files and an append-only per-request TEST journal."""
import contextlib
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
    if op=='anchor':
        return [op,req['key'][0]]
    if op in ('test','testscore','test_input','compat','compatval','reload'):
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
                    require(not (run.out/('a%04d'%(n-1))/'result.json').exists(),'recover prior result')
                    if r['role']=='score':
                        prior = run.out/('a%04d'%(n-1))
                        for layout in ('original','cold','warm','shared'):
                            require(not (prior/(layout+'.json')).exists() and
                                    not (prior/layout/'out/result.json').exists(),
                                    'recover existing scoring output before retry')
                db.execute('INSERT INTO attempts VALUES (?,?,?,?,NULL,NULL)',(request,n,'pending',time.time()))
            try:
                run.work = run.out/('a%04d'%n)
                run.work.mkdir(mode=0o700)
                record(run.work/'identity.json',dict(physical(r),approval=run.identity),run.guard)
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
        self.guard,self.ids,self.attempt = guard,ids,attempt_no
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
            require(db.execute('SELECT * FROM identity').fetchall()==[(self.identity,)] and
                    not db.execute('SELECT * FROM seal').fetchall(),'request identity/sealed')
            for i,raw,h in db.execute('SELECT * FROM entries ORDER BY i'):
                obj = json.loads(raw)
                require(i==self.count==obj['index'] and obj['id']==ids[i] and obj['parent']==self.head
                        and obj['binding']==self.identity and sha(raw)==h, 'ambiguous prefix')
                self.head,self.count = h,i+1
            require([i for i, in db.execute('SELECT i FROM intent ORDER BY i')]==list(range(self.count)),
                    'execution uncertain')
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
        data = canonical(dict(index=index,id=uid,parent=self.head,binding=self.identity,attempt=self.attempt,
                              text=row['text'],buffer=row['buffer'],length=row['length'],
                              event=row.get('event'),missing=row.get('event') is None))
        with self.db:
            self.db.execute('INSERT INTO entries VALUES (?,?,?)',(index,data,sha(data)))
        self.head,self.count = sha(data),index+1

    def seal(self):
        self.guard()
        require(self.count==len(self.ids),'partial predictions')
        rows = [json.loads(x) for x, in self.db.execute('SELECT payload FROM entries ORDER BY i')]
        pred = [dict(image_id=x['id'],caption=x['text']) for x in rows]
        seal = dict(binding=self.identity,head=self.head,ids=digest(self.ids),prediction=digest(pred))
        if self.issued:
            seal["issued"] = self.issued
        with self.db:
            self.db.execute('INSERT INTO seal VALUES (?)',(digest(seal),))
        return seal,pred,rows

    def close(self):
        self.db.close()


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
