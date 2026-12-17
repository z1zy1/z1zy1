"""Generated 20-slot fixtures and a real HP optimizer, no external scorer or checkpoints."""
from test_lsce_data import fixture,S,M
from utils import hp_train as engine,hp_protocol as hp,hp_site
from utils.lsce_engine import build,unpack,Tracker,capture_rng_state,restore_rng_state,evaluate
from utils.lsce_data import probe_singleton
from scripts.run_hp import main,arguments
import torch,unittest,tempfile,contextlib,io
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

class Integrated(unittest.TestCase):
    def test_operation(self):
        self.assertEqual([len(v) for v in main(['preview']).values()],[2,6])
        for cmd in ['all','resume','trial F1','formal T1','predict H','timing F1','summary --force','score F7']:
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):arguments(cmd.split())
        with patch('scripts.run_hp.CODE',Path.cwd()/'invalid'):
            for cmd in ['summary','repair timing','timing','predict F1','score F1','cpu']:
                with self.assertRaises(PermissionError):main(cmd.split())
    def test_probe(self):
        torch.set_num_threads(1)
        for r in hp.matrix('trial'):
            ds=r['dataset']
            with tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp).resolve()
                c=hp.config(r,run/'trial')
                _,data=fixture(run,ds,'train')
                _,val=fixture(run,ds,'val')
                with hp.scope(c,'trial',lambda:None):
                    models=build(c,'cpu')
                    det,sp,opt,sch,_=models
                    req=dict(logical_key=r['logical_key'],row=r,attempt='a001',initial_sha=hp.digest(det.lsce_initial),config=c)
                    batch=data.combine([data[0],data[1]])
                    x=unpack(batch[0],ds,batch[1],'cpu')
                    with torch.no_grad():det.temp.fill_(.7 if ds==S else .0001)
                    result=engine.train_step(models,x,batch[1],1,Tracker(det),probe=True)
                    self.assertAlmostEqual(result['temp'][1],.5 if ds==S else .001)
                    self.assertIn('tl',result['updates']['stats'])
                    for _ in range(649):sch.step()
                    called=[]
                    def validation():
                        state=capture_rng_state()
                        rows,diag,rec=evaluate(models,[val.combine([val[0],val[1]])],val.get_idx_to_word(),650,'cpu',diagnostics=True)
                        self.assertEqual(len(diag),2)
                        restore_rng_state(state);det.train();sp.train()
                        called.append(1)
                        return dict(iter=650,score_sha256='synthetic-no-scoring')
                    gen=SimpleNamespace(generator=torch.Generator())
                    proof=engine.restored_probe(models,iter([batch]),gen,req,validation,run,'cpu')
                    self.assertEqual(called,[1])
                    self.assertEqual(proof['branches'][0]['report'],proof['branches'][1]['report'])
                    (run/'pre_val.pt').chmod(0o644)
                    singleton=probe_singleton(models,val,650,'cpu')
                    self.assertFalse(singleton['single']['loss_ind_applicable'])
                    if ds==M:
                        saved=torch.load(run/'pre_val.pt',map_location='cpu')
                        det.load_state_dict(saved['det']);sp.load_state_dict(saved['sp'])
                        opt.load_state_dict(saved['opt']);sch.load_state_dict(saved['sch'])
                        again=run/'bad';again.mkdir()
                        with self.assertRaisesRegex(ValueError,'B reload'):
                            engine.restored_probe(models,iter([batch]),gen,req,lambda:det.load_state_dict(det.state_dict()),again,'cpu')
                        (again/'pre_val.pt').chmod(0o644)
