"""Selection and inference operators. The caller owns authorization and durable receipts."""
import math
import re
from .design import FORMAL, HISTORY, POINTS, SIZES, canonical, digest, number, require

METRICS = ('Bleu_4','METEOR','ROUGE_L','CIDEr','SPICE')
BASE = (.4375,.3377,.6942,1.2299,.2607)
HASHES = ('weight','ids','initial','plan','environment','data',
          'prediction','reference','vector','receipt')


def _hash(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value)


def _category(word):
    return {0:0,3:1,4:2}.get(word,3)


def event_bytes(choices):
    """First selected word (uint16), count, then two bits per selection, little endian."""
    require(1 <= len(choices) <= 41 and all(type(w) is int and 0 <= w < 956 and w != 1
                                          for w in choices), 'choices')
    require(3 not in choices[:-1], 'selection after END')
    bits = sum(_category(w) << (2*i) for i,w in enumerate(choices))
    return (choices[0].to_bytes(2,'little') + bytes([len(choices)])
            + bits.to_bytes((len(choices)+3)//4,'little')).hex()


def render(buffer, words):
    require(buffer[0] == 2 and len(buffer) in (23,41), 'return shape')
    tokens = []
    for pos,word in enumerate(buffer[1:]):
        if word in (0,3):
            return ''.join(tokens),pos,len(tokens),'zero' if word == 0 else 'END'
        if word != 4:
            tokens.append((' ' if pos else '')+words[word])
    return ''.join(tokens),len(buffer)-1,len(tokens),'exhausted'


def audit_event(buffer, text, words, event):
    """Audit only. Missing cause evidence never grants a second prediction."""
    actual,length,count,stop = render(buffer,words)
    require(actual == text, 'return/text mismatch')
    require(event is not None, 'missing evidence')
    raw = bytes.fromhex(event)
    require(len(raw) >= 4, 'short event')
    first,n = int.from_bytes(raw[:2],'little'),raw[2]
    bits = int.from_bytes(raw[3:],'little')
    require(0 < n <= len(buffer) and len(raw)==3+(n+3)//4 and bits >> (2*n)==0, 'event size')
    codes = [(bits >> (2*i)) & 3 for i in range(n)]
    require(codes[0] == _category(first) and first != 1 and
            first < (956 if len(buffer)==23 else 860), 'first selection')
    require(1 not in codes[:-1] and (codes[-1]==1 or n==len(buffer)), 'internal stop')
    require(buffer[1] == (0 if first==3 else first), 'first slot')
    for i,w in enumerate(buffer[1:]):
        if i >= n or codes[i] == 1:
            require(w == 0, 'end padding')
        else:
            require(_category(w) == codes[i], 'event alignment')
    return dict(first=first,rounds=n,zero=codes.index(0)+1 if 0 in codes else None,
                end=n if codes[-1]==1 else None, internal='END' if codes[-1]==1 else 'limit',
                slots=length,visible=count,stop=stop,first_sep=first==4,empty=text=='')


def greedy(speaker,z,words):
    """S15 sample_max=1, beam=1. Observe pre-zero choices, never retain logits."""
    import torch
    from torch.nn import functional as F
    n,size = z.size(0),speaker.seq_length
    require(not speaker.training and size in (23,41) and 1 <= n <= 64, 'eval only')
    with torch.no_grad():
        tokens = z.new_zeros((n,size),dtype=torch.long)
        mask = z.new_zeros(n,size).float()
        previous = torch.LongTensor([2]*n)
        events = []
        for i in range(size):
            tokens[:,i] = previous
            mask[:,i] = 1
            decoded,_ = speaker.core(tokens,mask,z,diagonal_mask=True)
            scores = F.log_softmax(speaker.logit(decoded),-1)
            require(torch.isfinite(scores[:,i]).all(), 'log probabilities')
            scores[:,:,1] = -1e10
            selected = scores[:,i].max(1)[1]
            if n == 1:
                events.append(int(selected.item()))
            unfinished = selected != 3 if i==0 else unfinished * (selected != 3)
            previous = selected * unfinished.type_as(selected)
            if unfinished.sum() == 0:
                break
    result = []
    for row in tokens.tolist():
        text,length,_,_ = render(row,words)
        result.append(dict(buffer=row,text=text,length=length,
                           event=event_bytes(events) if n==1 else None))
    return result


def reload_batches(ds, ids):
    n = SIZES[ds][1]
    require(len(ids)==len(set(ids))==n, 'VAL order')
    return [(i,ids[i//64*64:i//64*64+64]) for i in (0,(n-1)//2,n-1)]


def _target(ds,i,names,row):
    buf = row['buffer']
    require(len(buf)==(23 if ds=='S' else 41) and buf[0]==2 and
            all(type(t) is int and 0<=t<(956 if ds=='S' else 860) for t in buf), 'tokens')
    length = next((j for j,v in enumerate(buf[1:]) if v in (0,3)),len(buf)-1)
    require(type(row['text']) is str and row['length']==length, 'target')
    return dict(position=i+1,batch=i//64+1,ids=names,id=names[i%64],
                buffer=buf,text=row['text'],length=length)


def targets(ds, ids, decoded):
    require(len(ids)==len(decoded), 'incomplete VAL')
    rows = [_target(ds,i,names,decoded[i]) for i,names in reload_batches(ds,ids)]
    return dict(rows=rows,sha256=digest(rows))


def verify_reload(ds,ids,proof,batches):
    require(len(batches)==3 and digest(proof['rows'])==proof['sha256'], 'reload identity')
    got = []
    for (i,names),(order,rows) in zip(reload_batches(ds,ids),batches):
        require(order==names and len(rows)==len(order), 'reload batch')
        got.append(_target(ds,i,names,rows[i%64]))
    require(canonical(got)==canonical(proof['rows']), 'reload mismatch')
    return digest(got)


def utility(metrics):
    require(set(metrics)==set(METRICS) and all(map(number,metrics.values())), 'metrics')
    return sum(math.log(max(metrics[name],1.e-12)/base) for name,base in zip(METRICS,BASE))/5


def _rank_a(key,ledger):
    require(len(ledger)==10 and {row['step'] for row in ledger}==set(POINTS), 'ten VAL points')
    result = []
    for row in ledger:
        require(row['uid']==key.uid and type(row['step']) is int and
                row.get('split','val')=='val', 'candidate identity')
        require(all(_hash(row[name]) for name in HASHES), 'candidate hashes')
        require(row['receipt']==digest({k:v for k,v in row.items() if k!='receipt'}), 'receipt')
        result.append((utility(row['metrics']),row['step'],row['weight']))
    for name in ('ids','initial','plan','environment','data','reference'):
        require(len({r[name] for r in ledger})==1,'identity drift '+name)
    return sorted(result,key=lambda t:(-t[0],t[1]))


def _rank_b(key,artifacts):
    # Read the independently reconstructed records in chronological order.
    require(len(artifacts)==10,'artifact inventory')
    result = []
    for step in range(1000,10001,1000):
        found = [r for r in artifacts if r['uid']==key.uid and r['step']==step]
        require(len(found)==1,'artifact key')
        item = found[0]
        total = 0.
        for name,r in [('Bleu_4',.4375),('METEOR',.3377),('ROUGE_L',.6942),
                       ('CIDEr',1.2299),('SPICE',.2607)]:
            x = item['metrics'][name]
            require(type(x) in (int,float) and math.isfinite(x) and x>=0, 'raw score')
            total += math.log((x if x>1.e-12 else 1.e-12)/r)
        result.append((total/5,step,item['weight']))
    return sorted(result,key=lambda t:t[0],reverse=True)


def select(key,ledger,artifacts):
    require(key in FORMAL and ledger is not artifacts, 'formal independent sources')
    a,b = _rank_a(key,ledger),_rank_b(key,artifacts)
    for x,y in zip(a,b):
        require(x[1:]==y[1:] and abs(x[0]-y[0])<=1.e-12,'rank divergence')
    by_step = {x['step']:x for x in artifacts}
    for row in ledger:
        other = by_step[row['step']]
        require(all(canonical(row[k]) == canonical(other[k]) for k in HASHES+('metrics',)),
                'artifact drift')
    return dict(next(r for r in ledger if r['step']==a[0][1]), ranking=a)


def freeze(winners,reloads,histories,scope):
    require(_hash(scope) and set(winners)==set(reloads)=={k.uid for k in FORMAL}
            and set(histories)=={k.uid for k in HISTORY}, 'full batch')
    for k in FORMAL:
        row = winners[k.uid]
        proof = reloads[k.uid]
        rank = row['ranking']
        require(len(rank)==10 and {item[1] for item in rank}==set(POINTS) and
                row['uid']==k.uid and _hash(row['weight']) and _hash(proof['proof']) and
                (row['step'],row['weight'])==tuple(rank[0][1:])==(proof['step'],proof['weight']),
                'selection/reload proof')
        require(row['receipt']==digest({x:v for x,v in row.items() if x not in ('receipt','ranking')}),
                'winning record')
    for k in HISTORY:
        old = histories[k.uid]
        require(old['step']==k.old_step and _hash(old['decision']), 'historical decision')
    return digest(dict(scope=scope,winners=winners,reloads=reloads,histories=histories))
