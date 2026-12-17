"""Only generated files. Exercise actual state restoration with a fixed synthetic batch."""
from test_lsce_data import fixture,S,M
from utils.lsce_runs import *
import unittest,tempfile
from types import SimpleNamespace
class Engine(unittest.TestCase):
    def test_C10_restore(self):
        check(not torch.cuda.is_available(),'CPU only')
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp).resolve()
            cfg,data=fixture(run,M,'train')
            _,val=fixture(run,M,'val')
            models=build(cfg,'cpu')
            det,sp,opt,sch,groups=models
            det.train();sp.train()
            req=dict(logical_key='fixture',row={'arm':'l3'},attempt='a001',initial_sha='synthetic',config=cfg)
            raw=data.combine([data[0],data[1]])
            x=unpack(raw[0],M,raw[1],'cpu')
            t=Tracker(det)
            report=train_step(models,x,raw[1],1,t,probe=True)
            check(report['probe'],'full probe')
            # Synthetic schedule positioning only; never counts as real steps.
            for _ in range(649):sch.step()
            def val_fn():
                state=capture_rng_state()
                rows,diag,rec=evaluate(models,[val.combine([val[0],val[1]])],val.get_idx_to_word(),650,'cpu',diagnostics=True)
                check(len(diag)==2 and len(rows)==2,'validation')
                digest(diag);digest(rec)
                restore_rng_state(state);det.train();sp.train()
            proof=restored_probe(models,iter([raw]),SimpleNamespace(generator=torch.Generator()),req,val_fn,run,device='cpu')
            check(proof['branches'][0]['report']==proof['branches'][1]['report'],'A vs B')
            path=run/'step-00650'
            path.mkdir()
            info=checkpoint(models,cfg,650,path/'model.pt',binding(req,650))
            raw=load_bytes(info,run,650,binding(req,650),cfg)
            deserialize(raw,info,cfg,models)
            bad=dict(info,binding=dict(info['binding'],row={'arm':'h'}))
            with self.assertRaises(ValueError):deserialize(raw,bad,cfg,models)
            for p in run.rglob('*'):
                if p.is_file():p.chmod(0o644)

