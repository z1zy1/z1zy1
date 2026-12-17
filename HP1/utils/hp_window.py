"""N01 and N02. Thresholds supplied by the independent site policy, in monotonic ns."""
import csv,io,math,time,unicodedata,os
from decimal import Decimal
from statistics import median
from utils.hp_store import need,identity
from utils.lsce_report import p95
from utils.hp_protocol import matrix

SCHEMAS={}
def table(name,pk,fields):
    types=dict(x.split(':') for x in fields.split())
    SCHEMAS[name]=(pk.split(),types)
for name in ('registration','accepted','selected'):
    table(name,'stage key','stage:s key:s dataset:s arm:s seed:i source:s')
table('attempt','stage key attempt','stage:s key:s attempt:s state:s call:s cost:d')
table('event','batch seq','batch:s seq:i prev:s event:s source:s')
table('val','stage key attempt step','stage:s key:s attempt:s step:i point:s source:s')
for name in ('prediction','cider'):
    table(name,'stage key attempt step split sample','stage:s key:s attempt:s step:i split:s sample:s call:s source:s value:'+('text' if name=='prediction' else 'd'))
table('latency','session arm dataset seed section n','session:s arm:s dataset:s seed:i section:s n:i sample:s snapshot:s start:i end:i model_ms:d read_ms:d')
def validate(name,rows,expected):
    pk,types=SCHEMAS[name]
    seen=set()
    need(len(rows)==len(expected),'coverage')
    for i,r in enumerate(rows):
        need(set(r)==set(types),'schema')
        for k,t in types.items():
            x=r[k]
            if t in ('s','text'):
                need(type(x)==str and (t=='text' or x and x.strip()==x and unicodedata.normalize('NFC',x)==x),k)
            elif t=='i':need(type(x)==int and x>=0,k)
            else:need(type(x) in (int,float) and math.isfinite(x) and x>=0,k)
        key=tuple(r[k] for k in pk)
        need(key not in seen,'duplicate')
        seen.add(key)
        need(r==expected[i],('order/source',i))
    return rows

def read_csv(name,text,expected):
    reader=csv.reader(io.StringIO(text),strict=True)
    head=next(reader)
    types=SCHEMAS[name][1]
    need(len(set(head))==len(head) and set(head)==set(types),'headers')
    rows=[]
    for fields in reader:
        need(len(fields)==len(head),'width')
        r=dict(zip(head,fields))
        for k,t in types.items():
            if t=='i':
                need(str(int(r[k]))==r[k],'canonical integer')
                r[k]=int(r[k])
            if t=='d':r[k]=float(r[k])
        rows.append(r)
    return validate(name,rows,expected)

def sequence(ids,snapshots,session):
    import numpy as np
    out=[]
    for r in matrix('formal'):
        ds=r['dataset'];seed=int(r['seed'])
        samples=ids[ds]
        need(len(set(samples))==len(samples)==(1190 if ds=='second_cc' else 1333),'VAL coverage')
        for arm in (('hp','h') if int(r['plan_order'])%2 else ('h','hp')):
            snap=snapshots[r['logical_key']][arm]
            for i,pos in enumerate(list(range(5))+np.linspace(5,len(samples)-1,64,dtype=int).tolist()):
                out.append(dict(session=session,arm=arm,dataset=ds,seed=seed,section='warm' if i<5 else 'measure',
                    n=i+1 if i<5 else i-4,sample=samples[pos],snapshot=snap))
    return out

def policy(p):
    for key in ('monitor','sample','swap','pair','frequency'):
        need(type(p[key])==int and p[key]>0,key)
    need(p['reason'] and p['session'] and p['unit']=='ns' and p['inclusive'] is True and
         p['uuid'] and p['occupancy'] and 0<=p['max_load']<=100 and p['frequency']<=p['monitor'],'site policy')

def window(rows,expected,p,monitor,end):
    policy(p)
    need(len(rows)==len(expected)==828 and end and end['session']==p['session'] and
         end['digest']==identity(rows),'window end')
    need(monitor and monitor[0]['time']<=rows[0]['start'] and monitor[-1]['time']>=rows[-1]['end'],'monitor coverage')
    for i,m in enumerate(monitor):
        need(all(m[k] and m[k]==end[k] for k in ('session','controller','lease','boot','uuid')) and
             m['uuid']==p['uuid'] and 0<=m['load']<=p['max_load'] and m['exclusive'] is True,'discontinuity')
        if i:need(0<m['time']-monitor[i-1]['time']<=p['monitor'],'monitor gap')
    validate('latency',rows,rows)
    for i,(r,x) in enumerate(zip(rows,expected)):
        need(all(r[k]==v for k,v in x.items()) and r['end']>r['start'] and r['read_ms']>=r['model_ms']>0,'sample')
        if i:
            kind='sample' if i%69 else 'swap' if i%138 else 'pair'
            need(0<=r['start']-rows[i-1]['end']<=p[kind],kind+' gap')
    return summarize(rows)

def summarize(rows):
    out={};paired={}
    for r in rows:
        if r['section']!='measure':continue
        ds,arm=r['dataset'],r['arm']
        for key in (ds+'/'+arm,ds+'/'+arm+'/'+str(r['seed'])):
            out.setdefault(key,[]).append(Decimal(str(r['model_ms'])))
        paired.setdefault((ds,r['seed'],r['sample']),{})[arm]=Decimal(str(r['model_ms']))
    need(len(paired)==384 and len(out)==16,'samples')
    return dict(stats={k:dict(n=len(v),median=str(median(v)),p95=str(p95(v))) for k,v in out.items()},
        pairs=[[d,s,i,str(x['hp']-x['h'])] for (d,s,i),x in paired.items()])

def session(j,p,expected,capacity,sample,observe):
    policy(p)
    need(j.locked and 'window/start' not in j.events and len(expected)==828,'no automatic remeasurement')
    state=observe('begin')
    j.record('window/start',dict(state=state,resources=capacity(6),order=identity(expected)))
    rows=[]
    for i in range(12):
        key='window/%02d/'%i
        if i%2==0:j.record(key+'pair',capacity(1))
        chunk=expected[69*i:69*(i+1)]
        j.record(key+'start',chunk[0])
        result=sample(i,chunk)
        j.publish(key+'commit','evidence/timing/%02d.json'%i,result)
        need(len(result['rows'])==69,'snapshot length')
        rows.extend(result['rows'])
        need(phase_valid(rows,expected,p),'timing order')
        observe('check')
    monitor=observe('end')
    end=dict(state,digest=identity(rows))
    result=window(rows,expected,p,monitor,end)
    j.publish('window/end','evidence/timing/end.json',dict(end=end,monitor=monitor,report=result))
    return result

def phase_valid(rows,expected,p):
    for i,r in enumerate(rows):
        if not all(r[k]==v for k,v in expected[i].items()):return False
        if i and not 0<=r['start']-rows[i-1]['end']<=p['sample' if i%69 else 'swap' if i%138 else 'pair']:return False
    return True

def capacity(b):
    need(b['window']>=0 and b['credit_seconds']>=0 and b['task']>0 and b['exit']>0 and
         min(b['window'],b['credit_seconds'])>=b['task']+b['exit'] and b['remaining'],'safe stop')
    need(all(b[k]>=0 for k in ('extra','extra_files','temporary','bytes','files')),'negative reserve')
    main=max(24<<30,b['bytes']+(12<<30)+max(b['temporary'],6<<30))+b['extra']
    needs={'main':(main,max(62000,b['files']+50000)+b['extra_files']),'tmp':(5<<30,7001),'shm':(17<<30,10001)}
    groups={}
    for k,(size,count) in needs.items():
        m=b[k]
        need(m['quota'] and m['device'],'mount')
        for label in ('quota','device'):
            a=groups.setdefault((label,m[label]),[0,0,m['free'],m['inodes']])
            a[0]+=size;a[1]+=count
            a[2]=min(a[2],m['free']);a[3]=min(a[3],m['inodes'])
    need(all(x<=f and n<=i for x,n,f,i in groups.values()),'storage/inode')
    return b
