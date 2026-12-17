from utils.lsce_protocol import *
import sys,shutil,hashlib
def isolate():
    root=ROOT
    op=root/'operations'/CODE.name
    op.mkdir(exist_ok=True)
    version=read(ROOT/'cpu'/CODE.name/'PASS.json')['version']
    import pycocoevalcap
    original=Path('/root/miniconda3/envs/card/lib/python3.8/site-packages/pycocoevalcap')
    assert list(pycocoevalcap.__path__)==[str(original)]
    dest=root/'audit'/'dependencies'/CODE.name/'pycocoevalcap'
    assert dest.resolve()==dest
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    files={}
    for p in sorted(original.rglob('*')):
        if not p.is_file() or {'__pycache__','tmp','cache'}.intersection(p.parts):continue
        key=p.relative_to(original)
        if p.name.startswith('tmp'):
            files[str(key)]=dict(excluded='inactive temporary tokenizer input',sha256=digest(p))
            continue
        assert not p.is_symlink() and p.suffix in ('.py','.gz','.jar')
        target=dest/key
        assert target.resolve()==target
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            with target.open('xb') as out,p.open('rb') as src:shutil.copyfileobj(src,out)
        assert digest(p)==digest(target)
        files[str(key)]=digest(target)
    pycocoevalcap.__path__=[str(dest)]
    import pycocoevalcap.eval
    for k,v in list(sys.modules.items()):
        if k.startswith('pycocoevalcap.') and getattr(v,'__file__',None):
            assert dest in Path(v.__file__).resolve().parents,k
    evidence=dict(original=str(original),runtime=str(dest),files=files,version=version,bootstrap=digest(Path(__file__)))
    receipt=op/'device-entry.json'
    if receipt.exists():assert json.loads(receipt.read_bytes())==evidence
    else:
        with receipt.open('x') as f:json.dump(evidence,f,sort_keys=True)
    print('Isolated evaluation imports',pycocoevalcap.eval.__file__,flush=True)
    return evidence
