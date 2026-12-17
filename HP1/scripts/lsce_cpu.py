import os,sys,time,subprocess,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.lsce_protocol import *
def run(op):
    import torch
    from scripts.lsce_inputs import audit
    check(os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available() and not sys.flags.optimize,'CPU only')
    files={p.relative_to(CODE).as_posix():sha(path_ok(p)) for p in CODE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    check(CODE.parent==ROOT/'code' and digest(files)[:16]==CODE.name,'deployment')
    cpu=ROOT/'cpu'/CODE.name
    cpu.mkdir(exist_ok=True)
    info=dict(version=digest(files),python=platform.python_version(),torch=torch.__version__,command=sys.argv,started=time.time())
    if op=='inputs':
        for ds in DATA:
            r=matrix('trial',dataset=ds)[0]
            audit(ds,cpu,P0/'material/168a42881f0eba5a',cfg=config(r,cpu/r['logical_key']))
        commit(cpu/'inputs.json',dict(info,ended=time.time(),files={d:sha(cpu/(d+'.json')) for d in DATA}))
    elif op=='tests':
        cmd=[sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py','-v']
        with (cpu/'tests.log').open('xb') as f:
            result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        log=(cpu/'tests.log').read_text()
        commit(cpu/'tests.json',dict(info,ended=time.time(),cmd=cmd,exit=result.returncode,log=sha(cpu/'tests.log')))
        check(result.returncode==0 and 'skipped' not in log.lower() and 'OK' in log and
              all(p.stem+'.' in log for p in (CODE/'tests').glob('test_*.py')),'CPU tests')
    else:raise ValueError(op)
if __name__=='__main__':run(sys.argv[1])

