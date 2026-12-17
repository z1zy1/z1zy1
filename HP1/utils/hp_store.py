"""Single trusted writer. Immutable external event journal plus independent high water marks."""
import contextlib,hashlib,json,os,time,tempfile,math
from pathlib import Path

def need(ok,msg):
    if not ok:raise ValueError(str(msg))

def parse(raw):
    def pairs(items):
        d={}
        for k,v in items:
            need(k not in d,'duplicate '+k)
            d[k]=v
        return d
    x=json.loads(raw,object_pairs_hook=pairs)
    encode(x)
    return x

def encode(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()

def sha(b):return hashlib.sha256(b).hexdigest()
def identity(x):return sha(encode(x))

def safe(root,name):
    p=root/name
    need(root.is_absolute() and root.resolve()==root and root in p.parents and p.resolve()==p
         and '..' not in p.parts and not p.is_symlink() and (not p.exists() or p.is_dir() or
         (p.is_file() and p.stat().st_nlink==1)),('unsafe',p))
    return p

def syncdir(p):
    if os.name=='posix':
        fd=os.open(str(p),os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)

def put(p,b):
    if p.exists():
        need(p.read_bytes()==b,('immutable',p))
        return False
    new=[]
    parent=p.parent
    while not parent.exists():
        new.append(parent);parent=parent.parent
    p.parent.mkdir(parents=True,exist_ok=True)
    for d in reversed(new):syncdir(d.parent)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    try:os.link(f.name,p)
    finally:os.unlink(f.name)
    syncdir(p.parent)
    return True

def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def inventory(p):
    out={}
    for f in sorted(p.rglob('*')):
        rel=f.relative_to(p).as_posix()
        safe(p,rel)
        if f.is_file():out[rel]=filehash(f)
    return out

@contextlib.contextmanager
def exclusive(path):
    with path.open('r+b') as f:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

class Journal:
    def __init__(self,root,store,heads,anchor,hook=lambda x:None):
        paths=(root,store,heads)
        need(len(set(paths))==3 and all(p.resolve()==p and p.is_dir() and not set(paths).intersection(p.parents) for p in paths),'trust domains')
        self.root,self.store,self.heads=paths
        self.anchor=anchor
        self.hook=hook
        self.locked=False
        self.verify()
    @contextlib.contextmanager
    def writer(self):
        with exclusive(safe(self.store,'mutex')):
            self.verify()
            self.locked=True
            try:yield self
            finally:self.locked=False
    def verify(self):
        self.events={}
        self.head=self.anchor
        files=sorted(safe(self.store,'events').iterdir())
        heads=sorted(self.heads.iterdir())
        need(files and len(heads)==len(files),'missing trusted latest / dual write')
        for i,(f,h) in enumerate(zip(files,heads)):
            n='%09d'%i
            need(f==safe(self.store,'events/'+n) and h==safe(self.heads,n),'gap')
            b=f.read_bytes();e=parse(b)
            need(encode(e)==b and e['seq']==i and e['prev']==self.head and e['id'] not in self.events
                 and h.read_bytes()==sha(b).encode(),'chain or latest')
            if not i:
                self.plan=e['data']
                need(e['id']=='genesis' and identity(self.plan)==self.anchor and
                     self.plan['root']==str(self.root) and self.plan['store']==str(self.store) and
                     self.plan['heads']==str(self.heads),'anchor')
            need(e['batch']==self.plan['batch'],'batch')
            for name,v in e['files'].items():
                p=safe(self.root,name)
                need(p.is_file() and filehash(p)==v,('rollback',name))
            self.events[e['id']]=e
            self.head=sha(b)
        return self.head
    def record(self,key,data,files=(),expected=None):
        need(self.locked,'no writer')
        cert={n:filehash(safe(self.root,n)) for n in files}
        if key in self.events:
            old=self.events[key]
            need(old['data']==data and old['files']==cert,'conflict '+key)
            return old
        i=len(self.events)
        need(expected is None or expected==self.head,'stale predecessor')
        need(safe(self.heads,'%09d'%(i-1)).read_text()==self.head,'head changed')
        event=dict(batch=self.plan['batch'],seq=i,prev=self.head,time=time.time_ns(),id=key,data=data,files=cert)
        b=encode(event)
        need(put(safe(self.store,'events/%09d'%i),b),'concurrent event')
        self.hook('journal')
        need(put(safe(self.heads,'%09d'%i),sha(b).encode()),'concurrent head')
        self.events[key]=event
        self.head=sha(b)
        self.hook(key.split('/')[-1])
        return event
    def publish(self,key,name,value):
        p=safe(self.root,name)
        if key not in self.events:
            need(not p.exists(),'unconfirmed original '+name)
            put(p,encode(value))
            self.hook('file')
        return self.record(key,value,[name])
    def get(self,k):
        return self.events[k]['data']

def initialize(plan):
    """Only for a separately provisioned empty domain. Never called by recovery."""
    root,store,heads=[Path(plan[k]) for k in ('root','store','heads')]
    need(not any(root.iterdir()) and not any(store.iterdir()) and not any(heads.iterdir()),'nonempty')
    (store/'events').mkdir()
    put(store/'mutex',b'1')
    b=encode(dict(batch=plan['batch'],seq=0,prev=identity(plan),time=time.time_ns(),id='genesis',data=plan,files={}))
    put(store/'events/000000000',b)
    put(heads/'000000000',sha(b).encode())
    return identity(plan)
