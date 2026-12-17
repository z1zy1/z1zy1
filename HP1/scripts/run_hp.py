"""One explicit HP1 operation. No all, implicit stages, arbitrary root or config options."""
import argparse,sys,os,json,re
from pathlib import Path
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
OPS=('preview','status','cpu','preflight','trial','formal','freeze','admit','predict','score','timing','repair','summary')

def arguments(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('op',choices=OPS)
    p.add_argument('key',nargs='?')
    a=p.parse_args(argv)
    valid={'trial':'T[12]','formal':'F[1-6]','predict':'F[1-6]','score':'F[1-6]',
           'repair':'(trial-T[12]|(formal|predict|score)-F[1-6]|timing)'}
    if not re.fullmatch(valid.get(a.op,''),a.key or ''):p.error('invalid key for operation')
    return a

def main(argv):
    a=arguments(argv)
    if a.op=='preview':
        from utils.hp_protocol import matrix
        return {s:matrix(s) for s in ('trial','formal')}
    root=CODE.parent.parent
    if not (__debug__ and sys.dont_write_bytecode and sys.platform=='linux' and
            re.fullmatch(r'/root/autodl-tmp/CARD-a0-lsce-hp-[0-9]{8}-[0-9]{4}-[A-Za-z0-9_]+',str(root)) and
            CODE.parent.name=='code' and re.fullmatch('[a-f0-9]{16}',CODE.name)):
        raise PermissionError('HP production deployment required')
    from utils.hp_site import dispatch
    return dispatch(root,a.op,a.key)

if __name__=='__main__':print(json.dumps(main(sys.argv[1:]),ensure_ascii=False,allow_nan=False))

