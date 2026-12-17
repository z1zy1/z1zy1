from utils.lsce_ledger import *
from scripts.lsce_independent import recompute
def freeze(ledger,reload_fn,external):
    root=ledger.base
    idx=read(root/'success.index.json')
    check(idx['entries'].keys()==ledger.keys.keys() and ledger.stage=='formal' and idx['plan']==ledger.h,'index keys')
    entries={};ranking=[]
    for k,r in ledger.keys.items():
        rec=idx['entries'][k]
        points=hashed(Path(rec['run'])/'complete.json',rec['complete'])['points']
        result=select(points)
        best,=[p for p in points if digest(p)==result['point_sha256']]
        req=ledger.request(k,int(rec['attempt'][1:]))
        reload_fn(req,best)
        entries[k]=dict(result,success=rec)
        ranking.append(dict(dataset=r['dataset'],seed=r['seed'],arm=r['arm'],metrics=best['metrics']))
    table=rank(ranking)
    alt,order,detail=recompute(root,CODE/'configs/lsce_formal.csv')
    check(entries==alt and order=={k:[r['arm'] for r in group] for k,group in table.items()},'independent selection')
    evidence=put(root/'validation-recomputed.json',detail)
    s=put(root/'selection.json',dict(entries=entries,plan=ledger.h,index=digest(idx),ranking=table,independent=evidence))
    fr=put(root/'frozen.json',dict(entries=entries,plan=ledger.h,selection=s,strict=True))
    t=put(root/'test.lock.json',dict(entries=entries,plan=ledger.h,freeze=fr,fixture=ledger.fixture))
    receipt=dict(test=t,freeze=fr,plan=ledger.h)
    put(external,receipt)
    return receipt

