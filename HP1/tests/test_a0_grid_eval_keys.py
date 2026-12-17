import tempfile
import unittest
from pathlib import Path

from utils.a0_grid_protocol import matrix_entries
from utils.rsaca_supplement import eval_config, training_run
from utils.semantic_controls import A0_GRID_SERIES


class EvaluationRunKeyTests(unittest.TestCase):
    def test_a0_eval_key_matches_every_frozen_matrix_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / A0_GRID_SERIES
            for dataset,seed,arm,run in matrix_entries(root):
                requested = {'exp_name':run.name,'train':{'protocol_id':'a0_semantic_grid_20261214'},'model':{}}
                cfg = eval_config(requested,root,dataset,seed,arm)
                target = training_run(cfg)
                self.assertEqual(f'runs/{target.parent.name}/{target.name}', run.relative_to(root).as_posix())
            cfg = eval_config(requested,root.parent/'new-ablation','second_cc',1111,'dense_local')
            self.assertEqual(cfg.exp_name,'dense_local_second_cc_seed1111')
