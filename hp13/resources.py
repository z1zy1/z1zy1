"""Planning arithmetic is advisory. Admission takes current limits, never old prices."""
import math
import time
import os
from .design import number, require, SWITCH, digest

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
                scores=11*n+t+3*(2+(k>0)), score_requests=11*n+t+2+(k>0), old_text=7569+3999*(k>0),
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
        require(not d['done'] and not d['pending'] and number(x['cost']) and number(x['seconds']), 'duplicate success or cost')
        d[x['status']] += 1
        d['cost'] += x['cost']
        d['seconds'] += x['seconds']
    return dict(logical=len(totals), physical=len(seen), requests=totals)


def reserve(root, limits, compute=False, *, live, close=False):
    """live is read from an independently protected, request-bound current lease.

    Each observation is already net of written blocks, used time and paid charges.
    The observed reservation burns down until the next refresh. Do not re-round
    at each call or add elapsed seconds again to the deadline. No credit for
    predicted deletion, and no authority to extend the parent grant.
    """
    now = time.time()
    at = live['observed']
    require(all(number(x) for x in (at,limits['observed'],limits['valid_until'],live['valid_until']))
            and limits['observed']<=at<=now<min(limits['valid_until'],live['valid_until']),
            'stale resource approval')
    v = os.statvfs(str(root))
    free = v.f_bavail*v.f_frsize
    space = live['space']
    if close:
        # A distinct accounting-only grant may document an exhausted or unknown
        # account. It cannot create any new computational work or borrow its time.
        require(not compute and type(space['exit']) is int and space['exit']>=2048*MiB
                and min(free,space['quota'])>=space['exit']
                and 0<space['inode_need']<=min(v.f_favail,space['inode_quota']), 'close reserve')
        return
    base,meter = limits['meter'],live['meter']
    require(all(meter[n]<=base[n] for n in ('cap','deadline','cpu_limit','gpu_limit'))
            and all(meter[n]>=base[n] for n in ('billed','gpu_used','cpu_used','exit_seconds'))
            and meter['mode']==base['mode'] and meter['price_until']>now,'meter approval')
    check_budget(meter,at)
    require(now-at<=meter[meter['mode']+'_left'],'renew remaining work')
    check_space(space,free,v.f_favail)
    if compute:
        for name,minimum in [('vram',8),('ram',32),('shm',12)]:
            available,peak = live[name]
            require(number(available) and number(peak) and peak>0 and
                    available>=max(minimum*GiB,1.2*peak), name)
        require(meter['mode']=='gpu', 'device class')


def _measurement(r,k):
    # All bytes refer to disjoint future allocations, not total directory
    # lengths. final_bytes and third_peak are derived totals, never addends.
    byte_fields = ('state_bytes','model_bytes','dynamic_bytes','evidence','trajectory_bytes',
                   'database_bytes','archive_bytes','cache_bytes','failure_bytes','staging_bytes',
                   'handle_bytes','third_peak','final_bytes')
    times = ('init','full','tail','save','resume','val','cold','handover','singleton_bound',
             'reload_singleton','reload_batch','wait','archive','extra')
    require(all(number(r.get(f)) for f in times)
            and all(type(r.get(f)) is int and r[f]>=0 for f in byte_fields),'missing measurements')
    optional = {'wait','extra','handle_bytes'}
    zero = {f for f in byte_fields+times if not r[f]}
    require(zero<=optional and set(r['zero_basis'])==zero and
            all(isinstance(x,str) and x.strip() for x in r['zero_basis'].values()),'unmeasured zero')
    require(r['static_ok'] is True and r['handles_checked'] is True, 'static or open handle')
    require(r['third_peak']>=3*r['state_bytes'] and
            r['evidence']>=64*(1227 if k.ds=='S' else 1929),'coexistence or H01')
    require(r['final_bytes']==10*r['model_bytes']+11*r['dynamic_bytes']+r['evidence']
            +r['trajectory_bytes']+r['database_bytes'],'retained components')
    labels = r['allocations']
    chargeable = set(byte_fields)-zero-{'final_bytes','third_peak'}
    require(set(labels)==chargeable and all(isinstance(v,str) and v.strip() for v in labels.values())
            and len(set(labels.values()))==len(labels),'duplicate allocation or missing category')


def reassess(measured, actions):
    """Price all remaining updates and evaluation, including fixed reload rows."""
    from .design import TRIAL, FORMAL
    require(set(measured)=={k.uid for k in TRIAL} and set(actions)=={k.uid for k in FORMAL},
            'eight trials and complete cursors')
    remaining = 0
    for k in TRIAL:
        r = measured[k.uid]
        _measurement(r,k)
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
            remaining += (166 if k.ds=='S' else 181)*max(r['reload_singleton'],r['reload_batch'])
    return math.ceil(remaining)


def formal_capacity(capacity,limits):
    """E04 full planned obligations. The parent approval must bind this capacity.

    A ten-generation estimate is mandatory unless the external grant separately
    approves rolling for these measurements. No file deletion happens here.
    """
    from .design import FORMAL
    measured = capacity['measured']
    seconds = reassess(measured,{k.uid:0 for k in FORMAL})
    require(limits['meter']['gpu_left']>=seconds, 'slow-time reprice')
    copies = 10
    if capacity.get('rolling_authorization') is not None:
        require(capacity['rolling_authorization']==limits.get('rolling_authorization')
                ==digest(['HP13-24-M0','two-generations',measured]), 'storage approval')
        copies = 2
    space = limits['space']
    items = list(measured.values())
    require(space['resident']>=sum(3*(copies*r['state_bytes']+r['final_bytes']) for r in items),
            'full retention')
    require(space['third']>=max(r['third_peak']-2*r['state_bytes'] for r in items)
            and space['staging']>=max(r['staging_bytes'] for r in items)
            and space['cache']>=max(r['cache_bytes'] for r in items)
            and space['failed']>=max(r['failure_bytes'] for r in items)
            and space['handles']>=max(r['handle_bytes'] for r in items)
            and space['archive']>=sum(3*r['archive_bytes'] for r in items)
            and space['exit']>=max(2048*MiB,space['archive']), 'peak deltas')
    # Each checkpoint includes a proof and commit; each retained model a proof.
    require(space['inode_need']>=len(FORMAL)*(2*copies+10+20+11+2),'retention inodes')
    check_space(space,space['quota'],space['inode_quota'])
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
    from .storage import logical
    counts = reconcile(attempts)
    by_key = {k.uid:k for k in ALL}
    completed,spent,identities,claims = set(),{},{},{}
    layout_done,layout_spend,score_requests = set(),{},set()
    score_calls = 0
    selections,candidates,decoded,updates,pairs = {},{},{},{},{}
    expected,score_expected = set(),set()

    def slot(k,op,step=0,start=0,split=None):
        return tuple(logical(dict(uid=k.uid,key=k,op=op,start=start,step=step,
                                  split=split or RULES[op][1])))

    def need(k,op,step=0,start=0,split=None):
        x = slot(k,op,step,start,split)
        expected.add(x)
        if RULES[op][0]=='score':
            names = ('original','cold','warm') if op=='anchor' else ('shared',)
            score_expected.update(x+(name,) for name in names)

    for op in ('candidate','authorize','freeze'):
        need(FORMAL[0],op)
    for ds in ('S','C','M'):
        need(next(k for k in ALL if k.ds==ds),'analysis')
    for k in ALL:
        if k.ds!='M':
            for split in ('train','val'):
                need(k,'input',split=split)
            need(k,'initial')
            need(k,'plan')
    for k in FORMAL:
        for end in POINTS:
            need(k,'formal',end,end-1000)
            need(k,'val',end)
            need(k,'valscore',end)
        need(k,'select',10000)
        for op in ('test_input','reload','test','testscore','diagnose'):
            need(k,op)
    for k in TRIAL:
        for start,end in ((0,650),(640,651),(650,651)):
            need(k,'trial',end,start)
        for op in ('trialval','trialscore','resume_check'):
            need(k,op,650)
    for k in HISTORY:
        need(k,'reuse',k.old_step)
        if k.ds!='M':
            need(k,'compat',2)
            need(k,'compatval',k.old_step)
            need(k,'anchor',k.old_step)

    def choose(uid,end,weight):
        require(type(end) is int and end in POINTS and hex64(weight)
                and selections.setdefault(uid,(end,weight))==(end,weight),'winner fork')

    history = {}
    for row in attempts:
        uid,op,request = row['uid'],row['op'],safe_id(row['request'])
        require(uid in by_key and op in RULES and type(row['attempt']) is int
                and row['attempt']==history.get(request,0)+1 and hex64(row['package'])
                and hex64(row['data']),'action')
        history[request] = row['attempt']
        k = by_key[uid]
        start,end,split = row['start'],row['step'],row['split']
        role,required,_ = RULES[op]
        require(type(start) is type(end) is int and 0<=start<=end<=10000 and
                (split in ('train','val') if required=='dynamic' else split==required),'action scope')
        if op in ('anchor','compat','compatval'):
            require(k.group in ('S-Full','C-NN') and not start and end==(2 if op=='compat' else k.old_step),
                    'historical point')
        x = slot(k,op,end,start,split)
        require(x in expected and claims.setdefault(x,request)==request,'unregistered or duplicate slot')
        ident = (uid,op,start,end,split,row['package'],row['data'],row.get('weight'))
        require(identities.setdefault(request,ident)==ident,'request drift')
        if op in ('test_input','reload','test','testscore','diagnose'):
            require(start==0,'winner start')
            choose(uid,end,row['weight'])
        if op in ('val','valscore'):
            require(hex64(row['weight']) and candidates.setdefault((uid,end),row['weight'])==
                    row['weight'],'candidate weight fork')
        score = role=='score'
        units = row['physical_calls']
        require(type(units) is int and 0<=units<=(3 if op=='anchor' else 1),'physical count')
        current = spent.setdefault(uid,dict(seconds=0,cost=0,updates=0,pairs=0,decoded=0,scores=0))
        for field in ('seconds','cost','updates','pairs','decoded'):
            require(number(row[field]) and (field in ('seconds','cost') or type(row[field]) is int),
                    'observed counts')
            current[field] += row[field]
        if score:
            names = ('original','cold','warm') if op=='anchor' else ('shared',)
            launches = row['layouts']
            require(isinstance(launches,list) and len(launches)==units,'layout count')
            pending = [name for name in names if x+(name,) not in layout_done]
            require([z['layout'] for z in launches]==pending[:units],'duplicate or unordered layout')
            for i,z in enumerate(launches):
                y = x+(z['layout'],)
                require(number(z['seconds']) and number(z['cost']) and
                        (z['status']=='done' or (i==units-1 and z['status'] in ('failed','pending'))),
                        'layout status')
                line = layout_spend.setdefault(y,dict(calls=0,seconds=0,cost=0))
                line['seconds'] += z['seconds']
                line['cost'] += z['cost']
                line['calls'] += 1
                if z['status']=='done':
                    require(hex64(z['receipt']),'layout receipt')
                    layout_done.add(y)
            require(all(sum(z[n] for z in launches)<=row[n]+1e-9 for n in ('seconds','cost')),
                    'layout exceeds attempt')
            score_requests.add(request)
            score_calls += units
            current['scores'] += units
        decoded[request] = decoded.get(request,0)+row['decoded']
        updates[request] = updates.get(request,0)+row['updates']
        pairs[request] = pairs.get(request,0)+row['pairs']
        if row['status']!='done':
            continue
        require(hex64(row['receipt']) and x not in completed,'missing or duplicate result')
        if score:
            require(all(x+(n,) in layout_done for n in names),'unsettled layout')
        if op=='select':
            winner,step,weight = row['selection']
            require(uid==winner,'selected key')
            choose(uid,step,weight)
        if op=='freeze':
            require(set(row['items'])=={k.uid for k in FORMAL},'freeze coverage')
            for name,item in row['items'].items():
                choose(name,item['step'],item['weight'])
        if op in ('trial','formal'):
            expected_pairs = cursor(k.ds,end)[2]-cursor(k.ds,start)[2]
            require((row['updates'],row['pairs'])==(end-start,expected_pairs) or
                    (updates[request],pairs[request])==(end-start,expected_pairs),'TRAIN counts')
        if op=='compat':
            require(row['updates']==4 and 128<=row['pairs']<=128+2*(32+(22 if k.ds=='S' else 31)),
                    'two-route counts')
        if op in ('test','val','trialval','compatval','reload'):
            n = {'test':(1227,1929),'reload':(166,181)}.get(op,(1190,1333))[k.ds!='S']
            require(decoded[request]==n, 'logical decode coverage')
        completed.add(x)
    for uid,(end,weight) in selections.items():
        require(candidates.get((uid,end),weight)==weight,'selected candidate fork')
    design = estimate(generations=2 if archive['retention']=='rolling-approved' else 10)
    expected_requests = {x[:-1] for x in score_expected}
    require(len(expected_requests)==design['score_requests'] and len(score_expected)==design['scores'],
            'scoring design')
    missing = sorted(expected-completed)
    return dict(counts=counts,per_key=spent,observed_score_calls=score_calls,attempts=digest(attempts),
                observed_score_requests=len(score_requests),completed_score_items=len(layout_done),
                missing_layouts=sorted(score_expected-layout_done),
                layouts=[dict(slot=x,**v) for x,v in sorted(layout_spend.items())],
                missing=missing,design=design,billing=billing,archive=archive,
                open_bill=billing['mode']!='stopped' or billing['unsettled']>0)
