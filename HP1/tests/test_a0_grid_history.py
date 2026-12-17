"""CPU-only refusal and identity checks for the history and replay entry points."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils.a0_grid_history import audit_history, decide_reuse
from utils.a0_grid_replay import _compare_inference
from utils.semantic_control_audit import write


class HistoryFixtures(unittest.TestCase):
    def test_missing_archive_suggests_all_three_00_seeds_for_each_dataset(self):
        with tempfile.TemporaryDirectory() as name:
            report = audit_history(Path(name)/'missing')
        self.assertEqual(len(report['runs']), 6)
        for details in report['datasets'].values():
            self.assertEqual(details['status'], 'retrain_candidates')
            self.assertEqual([row['seed'] for row in details['retrain_candidates']], [1111, 2222, 3333])
            self.assertTrue(all(row['group'] == '00' for row in details['retrain_candidates']))

    def test_static_history_does_not_grant_reuse_and_retrain_requires_reason(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            history = root/'history.json'
            write(history, {'history_root': str(root/'history')})
            decision = root/'decision'
            with patch('utils.rsaca_supplement.execution_identity', return_value={'identity': 'CPU fixture'}):
                with self.assertRaisesRegex(ValueError, 'requires baseline source'):
                    decide_reuse(root, decision, history, 'second_cc', 'reuse')
                with self.assertRaisesRegex(ValueError, 'Explain the explicit decision'):
                    decide_reuse(root, decision, history, 'second_cc', 'retrain')
                self.assertFalse(decision.exists())
                registered = decide_reuse(root, decision, history, 'second_cc', 'retrain', reason='fixture')
                self.assertEqual(registered['outcome'], 'retrain')
                self.assertTrue((decision/'second_cc'/'decision.json').exists())
                with self.assertRaisesRegex(ValueError, 'immutable'):
                    decide_reuse(root, decision, history, 'second_cc', 'retrain', reason='changed fixture')

    def test_replay_requires_feature_gate_logit_and_greedy_identity(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            left, right = root/'baseline', root/'group_00'
            trace = {key: {'calls': 1, 'sha256': key} for key in ('features', 'gates', 'logits')}
            for folder in (left, right):
                write(folder/'trace.json', trace)
                write(folder/'captions'/'val.json', [{'image_id': 'known.png', 'caption': 'matching'}])
            report = _compare_inference(left, right, None, 'train', {'known.png'}, 0)
            self.assertTrue(report['passed'])
            changed = {**trace, 'gates': {'calls': 1, 'sha256': 'different'}}
            write(right/'trace.json', changed)
            report = _compare_inference(left, right, None, 'train', {'known.png'}, 0)
            self.assertFalse(report['passed'])
            self.assertFalse(report['trace_exact']['gates'])
            write(right/'captions'/'val.json', [{'image_id': 'known.png', 'caption': 'changed'}])
            report = _compare_inference(left, right, None, 'train', {'known.png'}, 0)
            self.assertEqual(report['greedy_mismatched_ids'], ['known.png'])
            with self.assertRaisesRegex(ValueError, 'differ from the registered split'):
                _compare_inference(left, right, None, 'train', {'unexpected.png'}, 0)


if __name__ == '__main__':
    unittest.main()
