"""CPU acceptance for the A0 grid integration."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from models.CARD import SemanticCrossAttentionFusion, partial_detach_feature
from scripts.select_best_snapshot_p1 import DEFAULT_REFERENCE, validation_rows
from utils.a0_grid_counts import check_paths, pair_counts
from utils.a0_grid_protocol import DATASETS, contrasts, matrix_entries, ranking, validation_groups
from utils.semantic_controls import A0_GRID_GROUPS, METRICS, SEEDS


def module():
    return SemanticCrossAttentionFusion(
        8, 8, dropout=0, gamma_init=.01, gamma_max=.5, use_sparse_change_tokens=True,
        use_reliability_gate=True, use_global_semantic_token=True,
        gate_whole_adapter=True, dense_local_access=True)


class GridCPU(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)
        torch.set_num_threads(1)
        self.model = module().eval()
        self.q = torch.randn(2, 196, 8)

    def run_groups(self, before, after):
        dataset = 'second_cc' if before is not None else 'levir_mci'
        counts = torch.stack([pair_counts(dataset, None if before is None else before[i], a)
                              for i, a in enumerate(after)])
        records = {}
        for group in (None, *A0_GRID_GROUPS):
            self.model.a0_grid_group = group
            observed = {}
            orig = self.model.attention.forward

            def attention(*args, **kwargs):
                observed['kv'] = args[1]
                observed['mask'] = kwargs['key_padding_mask']
                out = orig(*args, **kwargs)
                observed['h'] = out[0]
                return out

            def gate(_, args):
                observed['inputs'] = args[0]
            hook = self.model.reliability_gate.register_forward_pre_hook(gate)
            try:
                with patch.object(self.model.attention, 'forward', side_effect=attention):
                    output = self.model(self.q, before, after if before is not None else None,
                                        detach_ratio=.5, semantic_diff=after if before is None else None,
                                        grid_counts=counts)
            finally:
                hook.remove()
            records[group] = dict(observed, output=output, gate=self.model.last_reliability_gate)
            self.assertTrue(torch.isfinite(output).all())
        return records

    def test_factor_isolation(self):
        for before, after in [(None, torch.randint(0, 3, (2, 29, 31))),
                              (torch.randint(0, 6, (2, 29, 31)), torch.randint(0, 6, (2, 29, 31)))]:
            after[:, 0, 0] = -1
            records = self.run_groups(before, after)
            for groups, keys in [((None, '00'), records['00'].keys()),
                                 (('00', '01'), ('kv', 'mask', 'h')),
                                 (('10', '11'), ('kv', 'mask', 'h')),
                                 (('00', '10'), ('inputs', 'gate')),
                                 (('01', '11'), ('inputs', 'gate'))]:
                for key in keys:
                    self.assertTrue(torch.equal(records[groups[0]][key], records[groups[1]][key]), (groups,key))
            self.assertEqual(records['11']['kv'].size(0), 198)
        fresh = module()
        fresh.load_state_dict(self.model.state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in fresh.parameters()),
                         sum(p.numel() for p in self.model.parameters()))

    def test_empty_ignored_and_all_missed(self):
        before = torch.zeros(2, 28, 28, dtype=torch.long)
        after = before.clone()
        after[0, 1, 1] = 2
        after[1] = -1
        output = self.run_groups(before, after)
        for group in ('00', '10'):
            self.assertTrue(torch.equal(output[group]['output'], self.q))
            self.assertEqual(output[group]['gate'][0].item(), 0)
        for group in ('01', '11'):
            self.assertGreater(output[group]['gate'][0].item(), 0)
            self.assertTrue(torch.equal(output[group]['output'][1], self.q[1]))
        self.assertTrue(torch.equal(self.run_groups(before, before)['11']['output'], self.q))

    def test_pixel_reference_and_gradients(self):
        for dataset, n in [('second_cc',6), ('levir_mci',3)]:
            before = torch.randint(n,(29,31)) if dataset == 'second_cc' else None
            after = torch.randint(n,(29,31))
            after[0, :3] = -1
            after[3, 3] = -1
            counts = pair_counts(dataset, before, after)
            expected = torch.zeros_like(counts)
            cells, changes = [], []
            nearest = torch.randn(1, 196, 8, requires_grad=True)
            for row in range(14):
                for col in range(14):
                    k = row*14+col
                    aa = after[row*29//14:(row+1)*29//14, col*31//14:(col+1)*31//14].flatten()
                    bb = (before[row*29//14:(row+1)*29//14,
                                 col*31//14:(col+1)*31//14].flatten()
                          if before is not None else torch.zeros_like(aa))
                    valid = (aa != -1) & (bb != -1)
                    aa, bb = aa[valid], bb[valid]
                    for i, j in zip(bb, aa):
                        expected[k, i*n+j] += 1
                    e1, e2 = self.model.class_embedding(bb), self.model.class_embedding(aa)
                    raw = self.model.diff_projection(torch.cat((e1,e2,(e1-e2).abs()),dim=-1))
                    raw = partial_detach_feature(raw, .5)
                    cells.append(raw.mean(0) if raw.numel() else nearest[0,k])
                    changes.append(raw[bb != aa])
            self.assertTrue(torch.equal(counts, expected))
            self.assertEqual(pair_counts(dataset, before, after).sum(), (after != -1).sum())
            area, cov, summary = self.model._grid_paths(
                nearest, counts.unsqueeze(0), torch.ones(1,196,dtype=torch.bool),
                torch.zeros(1,196,dtype=torch.bool), .5)
            changed = torch.cat(changes)
            reference = torch.stack(cells)
            self.assertAlmostEqual(cov.item(), len(changed)/int(counts.sum()))
            self.assertTrue(torch.allclose(reference,area[0],atol=4e-7))
            self.assertTrue(torch.allclose(changed.mean(0),summary[0],atol=4e-7))
            params = (self.model.class_embedding.weight,self.model.diff_projection.weight,
                      self.model.diff_projection.bias)
            a = torch.autograd.grad(area.sum()+summary.sum(),params)
            b = torch.autograd.grad(reference.sum()+changed.mean(0).sum(),params)
            for aa,bb in zip(a,b):
                self.assertTrue(torch.allclose(aa,bb,atol=3e-5,rtol=2e-5))

    def test_single_pixel_and_directed_cycle(self):
        before = torch.tensor([[0,1,2]])
        after = torch.tensor([[1,2,0]])
        counts = pair_counts('second_cc', before, after, grid=(1,1))
        reversed_counts = pair_counts('second_cc', after, before, grid=(1,1))
        self.assertEqual(counts.sum().item(),3)
        self.assertEqual(pair_counts('levir_mci', None, torch.tensor([[2]])).sum().item(),1)
        self.assertFalse(torch.equal(counts,reversed_counts))
        masks = torch.ones(1,196,dtype=torch.bool)
        nearest = torch.zeros(1,196,8)
        args = [self.model._grid_paths(nearest,c.expand(196,36).unsqueeze(0),masks,masks,.5)
                for c in (counts,reversed_counts)]
        self.assertTrue(torch.allclose(args[0][0],args[1][0],atol=2e-7))

    def test_missing_or_wrong_file_phase(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root/'val'/'sem'/phase/'a.png' for phase in ('A','B')]
            for path in paths:
                path.parent.mkdir(parents=True)
                path.touch()
            check_paths('second_cc',root,'val','a.png',paths)
            with self.assertRaises(FileNotFoundError):
                check_paths('second_cc',root,'val','a.png',[paths[0],None])
            with self.assertRaises(ValueError):
                check_paths('second_cc',root,'val','a.png',paths[::-1])
            with self.assertRaises(ValueError):
                pair_counts('second_cc',None,torch.ones(28,28,dtype=torch.long))

    def test_validation_grid_and_ties(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'val_metrics.csv'
            for steps in (list(range(1000,10001,1000)), [1000]*10, list(range(1000,10000,1000))):
                with path.open('w',newline='') as handle:
                    writer = csv.DictWriter(handle,fieldnames=['iter','snapshot_path',*METRICS])
                    writer.writeheader()
                    writer.writerows(dict(iter=i,snapshot_path='fixture',**DEFAULT_REFERENCE) for i in steps)
                if len(set(steps)) == 10:
                    rows = validation_rows(path,DEFAULT_REFERENCE)
                    self.assertEqual(min(rows,key=lambda row:(-row['score'],row['iter']))['iter'],1000)
                else:
                    with self.assertRaises(ValueError):
                        validation_rows(path,DEFAULT_REFERENCE)

    def test_matrix_stats_and_strata(self):
        matrix = matrix_entries(Path('.'))
        self.assertEqual(len(set(x[3] for x in matrix)),24)
        self.assertEqual(len(matrix_entries(Path('.'),'second_cc','01',1111)),1)
        self.assertEqual([x[2] for x in matrix[3:6]],['10','11','01'])
        groups = validation_groups(Path('.'))
        self.assertEqual([len(groups[d]['ids']) for d in DATASETS],[1190,1333])
        score = {(d,g,s): {m:dict(zip(A0_GRID_GROUPS,(1,3,2,5)))[g] for m in METRICS}
                 for d in DATASETS for g in A0_GRID_GROUPS for s in SEEDS}
        rows = [dict(dataset=d,arm=g,seed=s,metrics=v) for (d,g,s),v in score.items()]
        ranks = ranking(rows)
        self.assertEqual(ranks['combined'][0]['group'],'11')
        report = contrasts(score,ranks)['second_cc']['CIDEr']
        self.assertEqual(report['main']['mean'],4)
        self.assertEqual(report['interaction']['mean'],1)
        self.assertEqual(report['main']['sample_sd'],0)


if __name__ == '__main__':
    unittest.main()

class ProtocolCPU(unittest.TestCase):
    def test_previews_and_legacy_arms(self):
        from scripts.run_a0_grid import schedule
        from utils.rsaca_supplement import entries
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'absent'
            self.assertEqual([schedule(root,r)['new_training'] for r in
                              ((),('second_cc',), DATASETS)],[24,21,18])
            self.assertEqual(schedule(root,group='10',seed=1111)['total'],2)
            self.assertEqual(schedule(root,trial=True)['total'],8)
            self.assertFalse(root.exists())
            self.assertEqual(len(entries(root,'new-ablation')),27)
            self.assertEqual(len(entries(root,'new-full')),54)

    def test_shared_initialized_models_and_config_merge(self):
        from configs.config_transformer import _merge_a_into_b, cfg
        from copy import deepcopy
        from utils.experiment_tracking import cfg_to_plain
        from utils.rsaca_supplement import node
        from utils.semantic_controls import a0_grid_configuration, build_control_models, parameter_summary

        class SmallCard(torch.nn.Module):
            def __init__(self, configuration):
                super().__init__()
                self.public = torch.nn.Linear(3, 4)
                if configuration.model.semantic_input_mode != 'none':
                    self.fusion = module()

        with tempfile.TemporaryDirectory() as temp:
            summaries = []
            for group in A0_GRID_GROUPS:
                planned = a0_grid_configuration(Path('.'),Path(temp),'second_cc',1111,group,{})
                merged = deepcopy(cfg)
                _merge_a_into_b(node(cfg_to_plain(planned)),merged)
                self.assertEqual(merged.train.a0_grid_group,group)
                from utils.config_validation import validate_resolved_config
                validate_resolved_config(merged)
                models = build_control_models(merged,SmallCard,lambda _:torch.nn.Linear(4, 6))
                summaries.append([parameter_summary(m) for m in models])
            self.assertTrue(all(s==summaries[0] for s in summaries))
            self.assertNotIn('a0_grid_group',cfg.train)

    def test_mixed_batch_cannot_drop_semantics(self):
        from datasets.rcc_dataset_transformer_levir import rcc_collate
        sample = [None] * 18
        sample[11] = sample[12] = torch.zeros(2,2,dtype=torch.long)
        sample[17] = torch.zeros(196,36,dtype=torch.int32)
        partial = sample.copy()
        partial[12] = None
        for batch in ([sample,partial],[partial,sample]):
            with self.assertRaises(ValueError):
                rcc_collate(batch)

    def test_missing_freeze_and_nonmatching_identity(self):
        from scripts.run_a0_grid import freeze
        from utils.checkpoint_integrity import sha256_file
        from utils.rsaca_supplement import freeze_payload, read_frozen, validate_training
        from utils.semantic_control_audit import write, enforce_test_admission
        from utils.semantic_controls import A0_GRID_SERIES, a0_grid_configuration
        from utils.experiment_tracking import cfg_to_plain
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/A0_GRID_SERIES
            cfg = a0_grid_configuration(Path('.'),root/'runs','second_cc',1111,'00',{})
            run = Path(cfg.exp_dir)/cfg.exp_name
            key = run.relative_to(root).as_posix()
            with self.assertRaises((FileNotFoundError,ValueError)):
                enforce_test_admission(Path('.'),cfg,'weight','prediction')
            request = cfg_to_plain(cfg)
            identity = {'fixture':True}
            lock = dict(protocol_id=cfg.train.protocol_id,execution=identity,configurations={key:request})
            write(root/'training.json',lock)
            with patch('utils.rsaca_supplement.execution_identity',return_value=identity):
                with self.assertRaisesRegex(ValueError,'differs'):
                    validate_training(Path('.'),cfg,root/'incorrect')
            with self.assertRaises(ValueError):
                freeze_payload(root,dict(series=A0_GRID_SERIES,errors=[],runs={}))
            runs = {p.relative_to(root).as_posix():{'strict_load':True} for _,_,_,p in matrix_entries(root)}
            frozen = freeze_payload(root,dict(series=A0_GRID_SERIES,errors=[],runs=runs))
            write(root/'frozen.json',frozen)
            with self.assertRaises((FileNotFoundError,ValueError)):
                read_frozen(root)
            write(root/'frozen_identity.json',dict(sha256=sha256_file(root/'frozen.json')))
            self.assertEqual(len(read_frozen(root)['runs']),24)

    def test_failure_preservation_and_restart(self):
        from scripts.run_a0_grid import train_one
        from utils.semantic_control_audit import read
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            run=root/'runs'/'00'/'fixture'
            run.mkdir(parents=True)
            (run/'prior.log').write_text('kept')
            config={'train':{'max_iter':10000}}
            with patch('scripts.run_a0_grid.execute') as execute:
                with self.assertRaises(ValueError):
                    train_one(root,run,config,False,False)
                execute.assert_not_called()
                train_one(root,run,config,True,False)
                self.assertEqual(execute.call_count,1)
            self.assertEqual(read(run/'request_config.json'),config)
            parked = list((root/'failed_training').glob('*/training/prior.log'))
            self.assertEqual([p.read_text() for p in parked],['kept'])

    def test_diagnostics_pending_and_paired(self):
        from utils.a0_grid_report import paired_judgments, overlap_slices, aggregate_cider
        data = {'ids':{'a':'all_missed','b':'some_missed'},'template_match_ids':['a']}
        empty = paired_judgments(data,{}, {}, 'second_cc',1111,'11')
        self.assertEqual(empty['omission']['counts']['pending_reference_images'],2)
        self.assertEqual(empty['false_alarm']['counts']['pending→pending'],1)
        judgments = {'second_cc':{'1111':{
            '00':{'omission':{'a':{'road':{'outcome':'error'}}}},
            '11':{'omission':{'a':{'road':{'outcome':'correct'}}}},
        }}}
        result = paired_judgments(data,{'omission':{'a':{'road':'eligible'}}},judgments,'second_cc',1111,'11')
        self.assertEqual(result['omission']['counts']['error→correct'],1)
        self.assertEqual(result['omission']['counts']['paired_denominator'],1)
        case = {'overlap':{'train_to_test_rgb':['x']}}
        sub = overlap_slices('levir_mci','test',['x','y'],case)
        self.assertEqual(aggregate_cider({'x':1,'y':3},sub)['excluded_overlap']['CIDEr'],3)

