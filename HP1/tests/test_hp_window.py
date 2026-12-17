from test_hp_flow import Flow
import unittest,copy,math
from utils import hp_window as w
from utils.hp_analysis import contrasts,dec,quality,costs,summarize
from utils.hp_store import identity,parse
from utils.hp_audit import finite_step,singleton,compare
from utils.hp_protocol import matrix
from utils.lsce_report import SEEDS
import torch
del Flow

class Window(unittest.TestCase):
    def setUp(self):
        self.policy=dict(session='fixture',frequency=1,monitor=20,sample=4,swap=6,pair=8,reason='fake clock',
                         unit='ns',inclusive=True,uuid='fake',occupancy='fake lock',max_load=2)
        self.state=dict(session='fixture',controller='ctrl',lease='once',boot='boot',uuid='fake')
        ids={k:list(map(str,range(n))) for k,n in [('second_cc',1190),('levir_mci',1333)]}
        self.seq=w.sequence(ids,{r['logical_key']:dict(h='old',hp='new') for r in matrix('formal')},'fixture')
        self.rows=[dict(x,start=i*10,end=i*10+8,read_ms=1.,model_ms=.5) for i,x in enumerate(self.seq)]
        self.mon=[dict(self.state,time=i,load=1,exclusive=True,ssh=i!=30) for i in range(0,8281,10)]
    def test_continuous(self):
        r=self.rows;m=self.mon
        def test(rows,mon):return w.window(rows,self.seq,self.policy,mon,dict(self.state,digest=identity(rows)))
        self.assertEqual(test(r,m)['stats']['second_cc/hp']['n'],192)
        warm=[x for x in r if x['section']=='warm'];timed=[x for x in r if x not in warm]
        for part in (warm,timed):w.validate('latency',part,part)
        self.assertEqual((len(warm),len(timed)),(60,768))
        for bad,mon in [(warm+timed,m),(r[:69],m),(r,m[:4]+m[8:]),(r,m[:5]+[dict(m[5],lease='new')]+m[6:]),
                        (r,m[:5]+[dict(m[5],load=3)]+m[6:]),(r[:69]+[dict(x,start=x['start']+86400*10**9,end=x['end']+86400*10**9) for x in r[69:]],m)]:
            with self.assertRaises(ValueError) as exc:test(bad,mon)
            print('N01',exc.exception)
        with self.assertRaises(ValueError):w.window(r,self.seq,self.policy,m,None)
    def test_tables(self):
        for n in ('prediction','cider'):
            row=dict(stage='formal',key='F1',attempt='a002',step=1000,split='test',sample='one',call='valid',source='success',value=1 if n=='cider' else 'word')
            w.validate(n,[row],[row])
            for k,v in [('call','other'),('source','failed'),('sample','wrong'),('attempt','a001'),('value',2)]:
                with self.assertRaises(ValueError):w.validate(n,[dict(row,**{k:v})],[row])
            with self.assertRaises(ValueError):w.read_csv(n,'stage,stage\n',[])
        for name in ('registration','val'):
            vals=[]
            for r in matrix('formal'):
                k=r['logical_key']
                if name=='val':
                    for i in range(1,11):vals.append(dict(stage='formal',key=k,attempt='a002',step=i*1000,point=str(i),source='ok'))
                else:vals.append(dict(stage='formal',key=k,arm='hp',dataset=r['dataset'],seed=int(r['seed']),source='ok'))
            w.validate(name,vals,vals)
            with self.assertRaises(ValueError):w.validate(name,vals[:-1]+vals[:1],vals)
        for raw in ('{"s":1,"s":2}','{"v":NaN}','{"v":1e999}'):
            with self.assertRaises(ValueError):parse(raw)
    def test_capacity(self):
        b=dict(window=10,credit_seconds=10,task=8,exit=2,remaining=['pair'],bytes=0,files=0,extra=0,extra_files=0,temporary=0)
        for name in ('main','tmp','shm'):b[name]=dict(quota='shared',device=name,free=50<<30,inodes=90000)
        w.capacity(b)
        for bad in [dict(b,task=9),dict(b,main=dict(b['main'],free=45<<30)),dict(b,shm=dict(b['shm'],inodes=10000))]:
            with self.assertRaises(ValueError):w.capacity(bad)
    def test_directions(self):
        for x,y,z in [('0.99','0.96','.03'),('1.009','1.010','-.001'),('1.012','1.010','.002')]:
            self.assertEqual(contrasts(dict(hp=dec(x),h=1,l2=1,l3=dec(y)))['I'],dec(z))
        vals=dict.fromkeys(SEEDS,(.8,1,0))
        self.assertEqual(quality(vals)['full']['state'],'pass')
        vals.update({1111:(1,1,0),2222:(.7,1,0)})
        self.assertTrue(quality(vals)['leave_out']['1111']['flip'])
        self.assertEqual(costs('second_cc',[dict(peak=4<<30)],None,None,{})['state'],'fail')
        self.assertIsNone(summarize([])['second_cc']['primary']['mean'])
        with self.assertRaises(ValueError):summarize([dict(dataset='second_cc',arm='hp',seed=111)])
    def test_technical(self):
        a,b=torch.nn.Linear(1,1),torch.nn.Linear(1,1)
        opt=torch.optim.Adam(list(a.parameters())+list(b.parameters()),lr=4e-7)
        sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1)
        b(a(torch.ones(1))).sum().backward();opt.step()
        finite_step((a,b,opt,sch),1)
        opt.state[a.weight]['exp_avg'].fill_(math.nan)
        with self.assertRaises(ValueError):finite_step((a,b,opt,sch),1)
        with self.assertRaises(KeyError):singleton({})
        for k in ('worker','seed','captions','inputs','generator_after','tensors','stage'):
            with self.assertRaises(ValueError):compare({k:'ok'},{k:'bad'},k)

