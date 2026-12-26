"""Planning arithmetic is advisory. Admission takes current limits, never old prices."""
import math
import time
import os
from .design import number, require, SWITCH

MiB = 2**20
GiB = 2**30


def estimate(s_full=False, c_nn=False, m=(), *, generations=10, state=240,
             dynamic=16, other=128, extra=0):
    """03/13 serial scenarios. No scheduling or permission inferred here."""
    require(set(m) <= set(SWITCH) and len(set(m)) == len(m)
            and type(s_full) is type(c_nn) is bool and generations in (2,10), 'scenario')
    k = len(m)
    s,c = 15+3*s_full,9+3*c_nn
    l = c+3*k
    n,t = s+l,(s+l)//3
    val = 1190*s+1333*l
    test = 1227*s+1929*l
    reloads = 166*s+181*l
    storage = 9216+(2*state+80+dynamic+64)*t+(generations*state+800+11*dynamic+other)*n+extra
    slow = (62.82715315*s+60*l)/60
    tech = 3+.15*k+.25*(k>0)
    return dict(formal=n, trial=t, updates=10000*n, train_pairs=319630*s+319954*l,
                trial_updates=662*t, trial_pairs=(21164*s+21181*l)//3,
                resumes=9*n, trial_resumes=2*t, points=10*n, tests=n, test_rows=test,
                val_rows=10*val, trial_rows=val//3, reload_rows=reloads,
                scores=11*n+t+3*(2+(k>0)), old_text=7569+3999*(k>0),
                max_updates=10000*n+662*t+24, max_decode=10*val+val//3+test+reloads+7569,
                max_extra_batches=24, max_extra_pairs=702, compat_pairs=768,
                models=10*n+t, states=generations*n+2*t, event_bytes=test*64,
                mib=storage, gib=6*storage/5120,
                hours=(37.41240228*s+54.89450940*l)/60+tech, slow=slow+tech,
                proposed_hours=math.ceil(1.2*slow+tech))


def allocated(files):
    seen = {}
    for p in files:
        stat = p.stat()
        seen[stat.st_dev,stat.st_ino] = stat.st_blocks*512
    return sum(seen.values())


def check_budget(x, now):
    require(all(number(x[f]) for f in (
        'billed','unsettled','balance','cap','gpu_used','cpu_used','gpu_left','cpu_left',
        'gpu_limit','cpu_limit','gpu_rate','cpu_rate','quantum','exit_seconds',
        'price_until','deadline','other_cost')), 'meter')
    require(x['controller'] and x['handover'] and x['price_until']>now and x['quantum']>0 and
            x['exit_seconds']>=1800 and x['mode'] in ('gpu','cpu'), 'exit or quote')
    future = x['other_cost'] + x['unsettled']
    seconds = 0
    for mode in ('gpu','cpu'):
        left = x[mode+'_left'] + (x['exit_seconds'] if mode==x['mode'] else 0)
        left = math.ceil(left/x['quantum'])*x['quantum']
        seconds += left
        require(x[mode+'_used']+left <= x[mode+'_limit'], 'remaining '+mode)
        future += left*x[mode+'_rate']/3600
    require(future <= x['balance'] and future+x['billed'] <= x['cap']
            and now+seconds <= x['deadline'], 'cost or deadline')
    return future


def check_space(x, free, inodes):
    # Incremental bytes after measuring statvfs. No credit for pending reclamation.
    fields = ('resident','cache','failed','other','exit','archive','quota','inode_need',
              'inode_quota','staging','third','static','handles')
    require(all(type(x[n]) is int and x[n]>=0 for n in fields), 'space estimate')
    require(x['exit']>=2048*MiB and x['exit']>=x['archive'] and x['inode_need']>0, 'exit space')
    require(x['static_verified'] is True or x['copy_permit'] and x['static']>0, 'static layout')
    need = sum(x[n] for n in ('resident','cache','failed','other','exit','staging','third','static','handles'))
    factor = 1.25 if x.get('free_fifth') else 1.20
    require(math.ceil(need*factor)<=min(free,x['quota'])
            and math.ceil(x['inode_need']*factor)<=min(inodes,x['inode_quota']), 'capacity')
    return need


def reconcile(attempts):
    totals = {}
    seen = set()
    for x in attempts:
        k = x['request'],x['attempt']
        require(k not in seen and x['status'] in ('done','failed','cancelled','pending'), 'attempt')
        seen.add(k)
        d = totals.setdefault(k[0],dict(done=0,failed=0,cancelled=0,pending=0,seconds=0,cost=0))
        require(not d['done'] and number(x['cost']) and number(x['seconds']), 'duplicate success or cost')
        d[x['status']] += 1
        d['cost'] += x['cost']
        d['seconds'] += x['seconds']
    return dict(logical=len(totals), physical=len(seen), requests=totals)


def reserve(root, limits, compute=False):
    now = time.time()
    check_budget(limits['meter'], now)
    require(now <= limits['valid_until'] and limits['observed']<=now, 'stale resource approval')
    v = os.statvfs(str(root))
    check_space(limits['space'],v.f_bavail*v.f_frsize,v.f_favail)
    if compute:
        for name,minimum in [('vram',8),('ram',32),('shm',12)]:
            free,peak = limits[name]
            require(number(free) and number(peak) and free>=max(minimum*GiB,1.2*peak), name)
        require(limits['meter']['mode']=='gpu', 'device class')


def reassess(measured, actions):
    """E04 and handovers. Max measured serial times, concurrent byte deltas."""
    from .design import TRIAL, FORMAL
    require(set(measured)=={k.uid for k in TRIAL}, 'eight trials')
    remaining = 0
    for k in TRIAL:
        r = measured[k.uid]
        fields = ('init','full','tail','save','resume','val','cold','handover',
                  'singleton_bound','wait','archive','evidence','state_bytes','cache_bytes',
                  'third_peak','failure_bytes','staging_bytes','final_bytes','extra')
        require(all(number(r[f]) for f in fields) and all(r[f]>0 for f in
                ('full','tail','save','val','cold','singleton_bound','state_bytes','evidence')),
                'missing measurements')
        require(r['third_peak']>=3*r['state_bytes'] and r['evidence']>=64*
                (1227 if k.ds=='S' else 1929), 'coexistence or H01')
        require(r['static_ok'] is True and r['handles_checked'] is True, 'static or open handle')
        for item in (x for x in FORMAL if x.group==k.group):
            start = actions[item.uid]
            require(type(start) is int and start in range(0,10001,1000),'committed cursor')
            period = 264 if k.ds=='S' else 213
            tails = 10000//period-start//period
            points = (10000-start)//1000
            remaining += (10000-start-tails)*r['full']+tails*r['tail']
            remaining += points*(r['save']+r['val']+r['cold']) + (start==0)*r['init']
            remaining += max(0,points-int(start==0))*r['resume']
            remaining += r['handover']+r['wait']+r['archive']+r['extra']
            remaining += (1227 if k.ds=='S' else 1929)*r['singleton_bound']+r['cold']
    return math.ceil(remaining)


def formal_capacity(capacity,limits):
    from .design import FORMAL
    measured = capacity['measured']
    seconds = reassess(measured,{k.uid:0 for k in FORMAL})
    require(limits['meter']['gpu_left']>=seconds, 'slow-time reprice')
    copies = 2 if capacity.get('rolling_authorization') else 10
    if copies==2:
        from .protocol import hex64
        require(hex64(capacity['rolling_authorization']), 'storage approval')
    space = limits['space']
    require(space['resident']>=sum(3*(copies*r['state_bytes']+r['final_bytes'])
                                   for r in measured.values()), 'full retention')
    require(space['third']>=max(r['third_peak']-2*r['state_bytes'] for r in measured.values())
            and space['staging']>=max(r['staging_bytes'] for r in measured.values())
            and space['cache']>=max(r['cache_bytes'] for r in measured.values())
            and space['failed']>=max(r['failure_bytes'] for r in measured.values()), 'peak deltas')
    return seconds


def closeout(attempts,billing,archive):
    """Reconcile observed actions, including partial attempts, without filling gaps."""
    from .design import ALL,FORMAL,TRIAL,HISTORY,POINTS,cursor,digest
    from .protocol import RULES,hex64,safe_id
    require(billing['mode'] in ('stopped','running','unknown') and
            all(number(billing[n]) for n in ('billed','unsettled','human_seconds',
                                              'instance_seconds','calendar_seconds')) and
            (billing['mode']!='stopped' or hex64(billing['stop_receipt'])), 'billing evidence')
    require(hex64(archive['inventory']) and type(archive['allocated']) is int and
            archive['allocated']>=0 and archive['retention'] in ('all','rolling-approved') and
            type(archive['roles_exited']) is bool, 'archive evidence')
    logical,completed,score_calls,spent = {},set(),0,{}
    decoded,anchors = {},set()
    counts = reconcile(attempts)
    by_key = {k.uid:k for k in ALL}
    for row in attempts:
        uid,op,request = row['uid'],row['op'],safe_id(row['request'])
        require(uid in by_key and op in RULES and type(row['attempt']) is int
                and row['attempt']>=1 and hex64(row['package']) and hex64(row['data']), 'action')
        k = by_key[uid]
        start,end = row['start'],row['step']
        ident = (uid,op,start,end,row['package'],row['data'])
        require(logical.setdefault(request,ident)==ident,'request drift')
        score = RULES[op][0]=='score'
        units = row['physical_calls']
        require(type(units) is int and 0<=units<=(3 if op=='anchor' else 1),'physical count')
        if score:
            score_calls += units
        current = spent.setdefault(uid,dict(seconds=0,cost=0,updates=0,pairs=0,decoded=0,scores=0))
        for field in ('seconds','cost','updates','pairs','decoded'):
            require(number(row[field]) and (field in ('seconds','cost') or type(row[field]) is int),
                    'observed counts')
            current[field] += row[field]
        current['scores'] += units if score else 0
        decoded[request] = decoded.get(request,0)+row['decoded']
        if row['status']!='done':
            continue
        require(hex64(row['receipt']) and units==(3 if op=='anchor' else 1),'missing result')
        if op=='anchor':
            require(k.ds in ('C','S') and k.ds not in anchors,'duplicate anchor')
            anchors.add(k.ds)
        slot = (uid,op,start,end)
        require(slot not in completed,'duplicate slot')
        completed.add(slot)
        if op in ('trial','formal'):
            require(row['updates']==end-start and
                    row['pairs']==cursor(k.ds,end)[2]-cursor(k.ds,start)[2], 'TRAIN counts')
        if op=='compat':
            require(row['updates']==4 and 128<=row['pairs']<=128+2*(32+(22 if k.ds=='S' else 31)),
                    'two-route counts')
        if op in ('test','val','trialval','compatval','reload'):
            n = {'test':(1227,1929),'reload':(166,181)}.get(op,(1190,1333))[k.ds!='S']
            require((decoded[request] if op=='test' else row['decoded'])==n, 'logical decode coverage')
    required = set()
    for k in FORMAL:
        for end in POINTS:
            required.update([(k.uid,'formal',end-1000,end),(k.uid,'val',0,end),(k.uid,'valscore',0,end)])
        for op in ('test_input','reload','test','testscore'):
            selected = [s for s in completed if s[:2]==(k.uid,op)]
            require(len(selected)<=1,'duplicate winner')
            if not selected:
                required.add((k.uid,op,0,None))
    for k in TRIAL:
        required.update((k.uid,'trial',s,t) for s,t in ((0,650),(640,651),(650,651)))
        required.update((k.uid,op,0,650) for op in ('trialval','trialscore','resume_check'))
    for k in HISTORY:
        required.add((k.uid,'reuse',0,k.old_step))
        if k.ds!='M':
            required.update([(k.uid,'compat',0,2),(k.uid,'compatval',0,k.old_step)])
    missing = sorted(required-completed)
    missing.extend((ds,'anchor',0,None) for ds in sorted({'S','C'}-anchors))
    return dict(counts=counts,per_key=spent,observed_score_calls=score_calls,attempts=digest(attempts),
                missing=missing,design=estimate(generations=2 if archive['retention']=='rolling-approved' else 10),
                billing=billing,archive=archive,open_bill=billing['mode']!='stopped' or billing['unsettled']>0)
