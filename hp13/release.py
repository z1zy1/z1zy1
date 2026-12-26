"""Current TRAIN labels only. No listener, signing, automatic run or file access.

The external supervisor holds the immutable released.jsonl.gz (open binary gzip
reader), the trusted request and a durable intent registry. It owns an AF_UNIX
SOCK_STREAM listener at address(req), serves each accepted connection exactly
once via the SAME Outlet, and closes that connection. The privileged supervisor
and unprivileged main worker must share the PID and network namespaces. A worker
view never includes the archive, labels, or any socket connected before forking.

guard(step) must affirm live authorization, resource limits and completion of
prior work for this attempt (both routes in compat). reserve(record) must commit
a unique (grant, step) intent before any send. Both must return True. Uncertain
delivery or a supervisor restart requires adjudication, never automatic retry.
"""
from collections import deque
import json
import os
import socket
import struct
from threading import Lock
import time

from .design import FORMAL, TRIAL, Key, canonical, cursor, digest, require
from .protocol import TRAIN, hex64

MAX_BATCH = 128 * 1024
MAX_REQUEST = 2048
TIMEOUT = 30.
CREDENTIALS = struct.Struct('iII')


def address(req):
    """Linux abstract namespace; authenticated separately via SO_PEERCRED."""
    return b'\0hp13.' + digest(req).encode('ascii')


def _peer(channel,pid,uid):
    raw = channel.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,CREDENTIALS.size)
    got_pid,got_uid,_ = CREDENTIALS.unpack(raw)
    require((got_pid,got_uid)==(pid,uid), 'release peer')


def _recv(channel,limit):
    # One canonical JSON document, bounded even when sent in many fragments.
    raw = bytearray()
    until = time.monotonic()+TIMEOUT
    while True:
        left = until-time.monotonic()
        require(left>0,'release timeout')
        channel.settimeout(left)
        part = channel.recv(min(16384,limit+1-len(raw)))
        if not part:
            break
        raw.extend(part)
        require(len(raw)<=limit,'release frame size')
    require(raw,'empty release')
    obj = json.loads(raw)
    require(canonical(obj)==raw,'release encoding')
    return obj


def _live(req):
    require(req['expires']>time.time() and not req['suspended'],'release expired')


class Window:
    """Only commitments to approved batches are retained in the channel state."""
    def __init__(self,req,proof,schedule,resume):
        _live(req)
        key = Key(*req['key']).check(req['switches'])
        require(req['op'] in TRAIN and req['split']=='train' and req['uid']==key.uid
                and type(req['attempt']) is int and req['attempt']>0
                and type(req['worker']) is int and req['worker']>0,
                'release scope')
        delivery = req['delivery']
        require(set(delivery)=={'supervisor_pid','worker_pid'} and
                all(type(x) is int and x>0 for x in delivery.values())
                and len(set(delivery.values()))==2, 'release process identity')
        self.main = delivery['worker_pid']
        self.supervisor = delivery['supervisor_pid']
        self.uid = req['worker']
        self.grant = digest(req)
        self.stream = proof['stream']
        require(proof['ds']==key.ds and proof['seed']==key.seed and
                self.stream==req['evidence']['C05.offline']==
                digest({k:v for k,v in proof.items() if k!='stream'}), 'release plan')
        start,end = req['start'],req['step']
        require(type(start) is type(end) is int and 0<=start<end<=10000,'release range')
        if req['op']=='formal':
            require(key in FORMAL and start%1000==0 and end==start+1000, 'release formal range')
        elif req['op']=='trial':
            require(key in TRIAL and (start,end) in ((0,650),(640,651),(650,651)), 'release trial range')
        else:
            require(key.group in ('S-Full','C-NN') and req['attempt']==1,'release compat scope')
        steps = list(range(start+1,end+1))
        if req['op']=='compat':
            extra = req['supplements']
            require(steps==[1,2] and len(extra)<=2 and
                    all(type(i) is int and 2<i<=10000 for i in extra) and
                    sorted(set(extra))==extra,'release supplements')
            steps += extra
        require(set(schedule)=={str(i) for i in steps}, 'release schedule')
        self.expected = {}
        for step in steps:
            index = str(step)
            ids = schedule[index]
            require(type(ids) is list and all(type(i) is str and i for i in ids)
                    and len(set(ids))==len(ids)==cursor(key.ds,step)[2]-cursor(key.ds,step-1)[2]
                    and digest(ids)==proof['schedule_hashes'][index], 'release schedule IDs')
            self.expected[step] = proof['batch_hashes'][index],digest(ids)
        if resume is not None:
            # Only storage's authenticated internal 640 recovery can skip these.
            require(req['op']=='trial' and (start,end)==(0,650) and req['attempt']>1 and
                    resume['step']==640 and resume['uid']==key.uid and
                    resume['identity']['request']==req['request'], 'release resume')
            steps = steps[640:]
        self.steps = deque(steps)
        self.identity = dict(grant=self.grant,uid=key.uid,request=req['request'],
                             attempt=req['attempt'],stream=self.stream,
                             resume=None if resume is None else digest(resume))
        self.failed = False
        self.lock = Lock()

    def request(self,step,nonce):
        require(not self.failed and self.steps and type(step) is int and step==self.steps[0],
                'release out of order')
        require(hex64(nonce),'release challenge')
        return dict(self.identity,step=step,challenge=nonce)

    def check(self,step,entry):
        require(type(entry) is list and len(entry)==2 and entry[0]['step']==step and
                [r['id'] for r in entry[1]]==entry[0]['ids'] and
                (digest(entry),digest(entry[0]['ids']))==self.expected[step], 'release batch')
        return entry


def _inventory(view):
    """Metadata only. Never descend through links or read an unlisted file."""
    pending = [view]
    while pending:
        parent = pending.pop()
        with os.scandir(parent) as entries:
            for entry in entries:
                path = parent/entry.name
                folder = entry.is_dir(follow_symlinks=False)
                require(folder or entry.is_file(follow_symlinks=False),'release view link or device')
                yield path.relative_to(view).as_posix(),folder
                if folder:
                    pending.append(path)


def check_view(p,contents):
    """The archive, old segment, unselected assets and other files stay out."""
    require(set(p['assets'])=={x for names in p['schedule'].values() for x in names},
            'release feature set')
    allowed = {'payload.json'}
    for item in p['assets'].values():
        allowed.update(entry['file'] for entry in item['assets'].values())
    if 'restore' in p:
        allowed.update((p['restore']['commit'],p['restore']['state']))
    dirs = set()
    for name in allowed:
        names = name.split('/')
        require(all(x not in ('','.','..') for x in names), 'release view path')
        dirs.update('/'.join(names[:i]) for i in range(1,len(names)))
    files = set()
    for name,folder in contents:
        require(name in (dirs if folder else allowed), 'release view excess')
        if not folder:
            files.add(name)
    require(files==allowed,'release view missing')


def validate(run,p):
    """Call once after protocol and C05 approval, before any consumer prefetch."""
    run.guard()
    require(not hasattr(run,'delivery_window'), 'release already open')
    w = Window(run.req,p['proof'],p['schedule'],run.resume_commit)
    require((os.getpid(),os.geteuid())==(w.main,w.uid) and run.key.uid==run.req['uid'],
            'release main process')
    check_view(p,_inventory(run.view))
    run.delivery_window = w
    return list(w.steps)


def current(run,p,u):
    """Open after the prefetch workers have forked. Return a single [batch,rows]."""
    run.guard()
    w = run.delivery_window
    require((os.getpid(),os.geteuid())==(w.main,w.uid) and w.grant==digest(run.req)
            and w.stream==p['proof']['stream'], 'release main process')
    with w.lock:
        message = w.request(u,os.urandom(32).hex())
        w.failed = True
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as channel:
            channel.settimeout(TIMEOUT)
            channel.connect(address(run.req))
            _peer(channel,w.supervisor,0)
            channel.sendall(canonical(message))
            channel.shutdown(socket.SHUT_WR)
            reply = _recv(channel,MAX_BATCH+MAX_REQUEST)
        require(set(reply)=={'request','entry'} and canonical(reply['request'])==canonical(message),
                'release echo')
        run.guard()
        result = w.check(u,reply['entry'])
        w.steps.popleft()
        w.failed = False
        return result


class Outlet:
    """Supervisor library only. No bind/listen/accept, no built-in authorization."""
    def __init__(self,req,proof,schedule,source,guard,reserve,resume=None):
        self.req,self.source,self.guard,self.reserve = req,source,guard,reserve
        self.window = Window(req,proof,schedule,resume)
        self.line = 0

    def _live(self,step):
        _live(self.req)
        require(digest(self.req)==self.window.grant and self.guard(step) is True,
                'release authorization')

    def serve_one(self,channel):
        w = self.window
        require((os.getpid(),os.geteuid())==(w.supervisor,0),'release supervisor')
        _peer(channel,w.main,w.uid)
        with w.lock:
            request = _recv(channel,MAX_REQUEST)
            step = request['step']
            expected = w.request(step,request['challenge'])
            require(canonical(expected)==canonical(request),'release grant mismatch')
            self._live(step)
            w.failed = True
            while self.line < step:
                raw = self.source.readline(MAX_BATCH+1)
                require(0<len(raw)<=MAX_BATCH and raw.endswith(b'\n'),'release source line')
                self.line += 1
            entry = w.check(step,json.loads(raw))
            require(raw==canonical(entry)+b'\n','release source encoding')
            intent = dict(request,entry=digest(entry))
            self._live(step)
            require(self.reserve(intent) is True, 'release intent')
            self._live(step)
            channel.settimeout(TIMEOUT)
            channel.sendall(canonical(dict(request=request,entry=entry)))
            channel.shutdown(socket.SHUT_WR)
            w.steps.popleft()
            w.failed = False
            return intent
