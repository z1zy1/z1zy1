"""Fictitious clocks, allocation identities and action ledger, no real jobs."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .. import resources
from ..design import ALL,FORMAL,HISTORY,POINTS,SIZES,TRIAL,cursor,digest
from ..protocol import RULES

H = digest('demonstration')
M = resources.MiB


def measurement():
    x = dict.fromkeys(('init','full','tail','save','resume','val','cold','handover','singleton_bound',
                       'reload_singleton','reload_batch','archive'),1)
    x.update(state_bytes=240*M,model_bytes=80*M,cache_bytes=M,evidence=M,dynamic_bytes=M,
             trajectory_bytes=M,database_bytes=M,archive_bytes=M,handle_bytes=0,third_peak=720*M,
             failure_bytes=M,staging_bytes=240*M,final_bytes=814*M,static_ok=True,handles_checked=True,
             wait=0,extra=0,zero_basis=dict(wait='no queue',extra='included',handle_bytes='inspected'))
    x['allocations'] = {k:'tag-'+k for k in x if (k.endswith('_bytes') or k=='evidence')
                        and k not in ('final_bytes','handle_bytes')}
    return x


def limits():
    s = dict(resident=24*(2400+814)*M,cache=M,failed=M,other=0,exit=2048*M,archive=24*M,
             quota=200000*M,inode_need=3000,inode_quota=5000,staging=240*M,third=240*M,static=0,
             handles=0,static_verified=True,copy_permit=None)
    m = dict(gpu_left=1000000,gpu_limit=1001800,cpu_limit=0,cpu_used=0,cpu_left=0,gpu_used=0,
             gpu_rate=1,cpu_rate=1,exit_seconds=1800,price_until=2000000,quantum=1,deadline=1001900,
             billed=0,unsettled=0,other_cost=0,balance=300,cap=300,controller='owner',
             handover='guard',mode='gpu')
    return dict(space=s,meter=m,observed=100,valid_until=115)


class Capacity(unittest.TestCase):
    def setUp(self):
        self.capacity = dict(measured={k.uid:measurement() for k in TRIAL})
        self.limits = limits()

    def test_reload_charged(self):
        baseline = resources.formal_capacity(self.capacity,self.limits)
        for x in self.capacity['measured'].values():
            x['reload_singleton'] += 1
        self.assertEqual(resources.formal_capacity(self.capacity,self.limits)-baseline,4119)
        self.limits['meter']['gpu_left'] = baseline
        with self.assertRaisesRegex(ValueError,'slow-time reprice'):
            resources.formal_capacity(self.capacity,self.limits)

    def test_unmeasured_or_twice(self):
        r = self.capacity['measured'][TRIAL[0].uid]
        for name in ('model_bytes','final_bytes','dynamic_bytes','reload_batch','reload_singleton'):
            with self.subTest(name=name),patch.dict(r,{name:0}),self.assertRaisesRegex(ValueError,'zero'):
                resources.formal_capacity(self.capacity,self.limits)
        with patch.dict(r,final_bytes=813*M),self.assertRaisesRegex(ValueError,'retained components'):
            resources.formal_capacity(self.capacity,self.limits)
        r['allocations']['model_bytes'] = r['allocations']['state_bytes']
        with self.assertRaisesRegex(ValueError,'duplicate allocation'):
            resources.formal_capacity(self.capacity,self.limits)

    def test_rolling_and_peaks(self):
        self.limits['space']['resident'] = 24*(480+814)*M
        with self.assertRaisesRegex(ValueError,'full retention'):
            resources.formal_capacity(self.capacity,self.limits)
        self.capacity['rolling_authorization'] = H
        with self.assertRaisesRegex(ValueError,'storage approval'):
            resources.formal_capacity(self.capacity,self.limits)
        grant = digest(['HP13-24-M0','two-generations',self.capacity['measured']])
        self.capacity['rolling_authorization'] = self.limits['rolling_authorization'] = grant
        resources.formal_capacity(self.capacity,self.limits)
        for name in ('third','staging','archive','cache','failed'):
            with self.subTest(name=name),patch.dict(self.limits['space'],{name:0}),self.assertRaisesRegex(
                    ValueError,'peak deltas'):
                resources.formal_capacity(self.capacity,self.limits)

    def test_current_increment_only(self):
        live = copy.deepcopy(self.limits)
        space = live['space']
        space['resident'] -= 500*M
        remaining = sum(space[n] for n in ('resident','cache','failed','exit','staging','third'))
        volume = SimpleNamespace(f_bavail=(6*remaining+4)//5,f_frsize=1,f_favail=4000)
        with patch.object(resources.os,'statvfs',return_value=volume),patch.object(
                resources.time,'time',return_value=101):
            resources.reserve('.',self.limits,live=live)
            with self.assertRaisesRegex(ValueError,'capacity'):
                resources.reserve('.',self.limits,live=self.limits)
            with patch.dict(live,valid_until=101),self.assertRaisesRegex(ValueError,'stale'):
                resources.reserve('.',self.limits,live=live)
            with patch.dict(live['meter'],cap=301),self.assertRaisesRegex(ValueError,'meter approval'):
                resources.reserve('.',self.limits,live=live)
            live['meter']['balance'] = 0
            with self.assertRaisesRegex(ValueError,'cost or deadline'):
                resources.reserve('.',self.limits,live=live)
            resources.reserve('.',self.limits,live=live,close=True)
            with self.assertRaisesRegex(ValueError,'close reserve'):
                resources.reserve('.',self.limits,True,live=live,close=True)


def row(k,op,step=0,start=0,split=None):
    role,domain,_ = RULES[op]
    names = ('original','cold','warm') if op=='anchor' else ('shared',)
    launches = [dict(layout=n,status='done',seconds=1,cost=1,receipt=digest([k.uid,n,step]))
                for n in names] if role=='score' else []
    split = split or domain
    updates,pairs = 0,0
    if op in ('formal','trial'):
        updates,pairs = step-start,cursor(k.ds,step)[2]-cursor(k.ds,start)[2]
    if op=='compat':
        updates,pairs = 4,128
    decoded = 0
    if op in ('test','val','trialval','compatval','reload'):
        decoded = SIZES[k.ds][2 if op=='test' else 1]
        if op=='reload':
            decoded = 166 if k.ds=='S' else 181
    return dict(uid=k.uid,op=op,start=start,step=step,package=H,data=H,split=split,weight=H,
                request=digest([k.uid,op,start,step,split])[:20],attempt=1,receipt=H,seconds=4,cost=4,
                physical_calls=len(launches) if launches else 1,status='done',decoded=decoded,
                pairs=pairs,updates=updates,layouts=launches)


def ledger():
    rows = [row(FORMAL[0],op) for op in ('candidate','authorize')]
    for ds in ('S','C','M'):
        rows.append(row(next(k for k in ALL if k.ds==ds),'analysis'))
    for k in ALL:
        if k.ds!='M':
            rows.extend([row(k,'input',split=s) for s in ('train','val')])
            rows.extend([row(k,'initial'),row(k,'plan')])
    for k in HISTORY:
        rows.append(row(k,'reuse',k.old_step))
        if k.ds!='M':
            rows.extend([row(k,'compat',2),row(k,'compatval',k.old_step)])
            if k.seed==1111:
                rows.append(row(k,'anchor',k.old_step))
    for k in TRIAL:
        rows.extend([row(k,'trial',650),row(k,'trial',651,640),row(k,'trial',651,650)])
        rows.extend(row(k,op,650) for op in ('trialval','trialscore','resume_check'))
    for k in FORMAL:
        for step in POINTS:
            rows.extend([row(k,'formal',step,step-1000),row(k,'val',step),row(k,'valscore',step)])
        rows.append(dict(row(k,'select',10000),selection=[k.uid,2000,H]))
        for op in ('test_input','reload','test','testscore','diagnose'):
            rows.append(row(k,op,2000))
    rows.append(dict(row(FORMAL[0],'freeze'),items={k.uid:dict(step=2000,weight=H) for k in FORMAL}))
    return rows


def close(rows):
    bill = dict(mode='running',billed=0,unsettled=1,human_seconds=10,calendar_seconds=20,instance_seconds=5)
    archive = dict(inventory=H,allocated=700,retention='all',roles_exited=False)
    return resources.closeout(rows,bill,archive)


class Closeout(unittest.TestCase):
    def test_full_and_missing_freeze(self):
        rows = ledger()
        out = close(rows)
        self.assertEqual((out['missing'],out['missing_layouts']),([],[]))
        self.assertEqual((out['observed_score_requests'],out['completed_score_items'],
                          out['observed_score_calls']),(274,278,278))
        self.assertEqual(close(rows[:-1])['missing'],[('freeze',)])

    def test_winner_drift(self):
        for change in (dict(step=3000),dict(weight=digest('another'))):
            rows = ledger()
            next(r for r in rows if r['op']=='diagnose').update(change)
            with self.assertRaisesRegex(ValueError,'winner fork'):
                close(rows)

    def test_one_layout_retry(self):
        x = row(HISTORY[0],'anchor',HISTORY[0].old_step)
        before = copy.deepcopy(x)
        before['status'] = before['layouts'][-1]['status'] = 'failed'
        partial = close([before])
        self.assertEqual(partial['completed_score_items'],2)
        after = dict(x,attempt=2,physical_calls=1,layouts=x['layouts'][-1:])
        out = close([before,after])
        self.assertEqual((out['observed_score_requests'],out['completed_score_items'],
                          out['observed_score_calls']),(1,3,4))
        self.assertEqual(sum(t['cost'] for t in out['layouts']),4)
        with self.assertRaisesRegex(ValueError,'duplicate or unordered layout'):
            close([before,dict(x,attempt=2)])

    def test_completed_output_read_only_takeover(self):
        a = dict(row(FORMAL[0],'val',1000),status='failed')
        b = dict(a,status='done',decoded=0,physical_calls=0,attempt=2)
        self.assertEqual(close([a,b])['per_key'][a['uid']]['decoded'],1190)
        with self.assertRaisesRegex(ValueError,'logical decode coverage'):
            close([a,dict(b,decoded=1190)])
        with self.assertRaisesRegex(ValueError,'duplicate success or cost'):
            close([dict(a,status='pending'),b])
