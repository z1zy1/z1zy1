"""Opt-in comparison of archived A0 and development 00 checkpoint inference."""

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from utils.checkpoint_integrity import sha256_file
from utils.rsaca_supplement import execution_identity, scorer_identity
from utils.semantic_control_audit import metrics, read, write
from utils.semantic_controls import METRICS, SEEDS


PROJECT = Path(__file__).resolve().parents[1]
TARGETS = ('features', 'gates', 'logits')


def _source_runtime(source):
    command = 'from pathlib import Path; from utils.rsaca_supplement import execution_identity; ' \
              'import json; print(json.dumps(execution_identity(Path.cwd())))'
    return json.loads(subprocess.check_output([sys.executable, '-c', command], cwd=str(source), text=True))


def _prediction_map(path):
    from utils.a0_grid_history import require

    rows = read(path)
    result = {str(row['image_id']): row['caption'] for row in rows}
    require(len(result) == len(rows), 'Replay output contains duplicate IDs')
    return result


def _compare_inference(left, right, archived, split, expected_ids, tolerance):
    from utils.a0_grid_history import require

    outputs = [_prediction_map(p/'captions'/'val.json') for p in (left, right)]
    traces = [read(p/'trace.json') for p in (left, right)]
    mismatched = sorted(k for k in outputs[0].keys() | outputs[1].keys()
                        if outputs[0].get(k) != outputs[1].get(k))
    require(set(outputs[0]) == expected_ids and set(outputs[1]) == expected_ids,
            'Replay output IDs differ from the registered split')
    trace_pass = {key: traces[0][key] == traces[1][key] and traces[0][key]['calls'] > 0 for key in TARGETS}
    result = {
        'split': split, 'sample_count': len(expected_ids), 'trace_exact': trace_pass,
        'greedy_mismatched_ids': mismatched, 'passed': all(trace_pass.values()) and not mismatched,
        'outputs': {p.name: {'predictions_sha256': sha256_file(p/'captions'/'val.json'),
                            'trace_sha256': sha256_file(p/'trace.json')} for p in (left, right)},
    }
    if split == 'val':
        from utils.eval_utils_spot import score_generation
        reference = archived['frozen_item']['config']['data']['eval_anno_path']
        require(sha256_file(reference) == archived['test_identity']['reference_sha256'],
                'Replay reference changed')
        saved = _prediction_map(archived['validation_prediction'])
        require(set(saved) == expected_ids
                and sha256_file(archived['validation_prediction']) == archived['validation_prediction_sha256'],
                'Archived validation predictions changed')
        archived_mismatch = {
            p.name: sorted(k for k in expected_ids if output[k] != saved[k])
            for p, output in zip((left, right), outputs)
        }
        scored = {p.name: metrics(score_generation(reference, str(p/'captions'/'val.json')))
                  for p in (left, right)}
        deltas = {k: {m: score[m]-archived['validation_metrics'][m] for m in METRICS}
                  for k, score in scored.items()}
        result.update(validation_metrics=scored, archival_metric_delta=deltas,
                      archival_greedy_mismatched_ids=archived_mismatch, validation_tolerance=tolerance)
        result['passed'] &= not any(archived_mismatch.values()) and all(
            abs(delta) <= tolerance for differences in deltas.values() for delta in differences.values())
    return result


def _worker(attempt, split, train_batches):
    """Run the selected checkout's evaluator with read-only instrumentation."""
    import numpy as np
    from datasets import datasets
    from models.CARD import SemanticCrossAttentionFusion
    from models.transformer_decoder import DynamicSpeaker

    trace = {name: hashlib.sha256() for name in TARGETS}
    calls = dict.fromkeys(TARGETS, 0)
    ids = []

    def record(key, value):
        tensor = value.detach().cpu().contiguous()
        array = tensor.numpy()
        if not np.isfinite(array).all():
            raise ValueError('Non-finite model replay trace: '+key)
        trace[key].update(repr((tuple(tensor.shape), str(tensor.dtype))).encode('ascii'))
        trace[key].update(array.tobytes())
        calls[key] += 1

    fusion_forward = SemanticCrossAttentionFusion.forward

    def traced_fusion(self, *args, **kwargs):
        output = fusion_forward(self, *args, **kwargs)
        record('features', output)
        record('gates', self.last_reliability_gate)
        return output

    speaker_init = DynamicSpeaker.__init__

    def traced_speaker(self, *args, **kwargs):
        speaker_init(self, *args, **kwargs)
        self.logit.register_forward_hook(lambda _, __, result: record('logits', result))

    create_dataset = datasets.create_dataset

    def tracked_create(cfg, phase):
        dataset, loader = create_dataset(cfg, 'train' if phase == 'val' and split == 'train' else phase)
        if phase != 'val':
            return dataset, loader

        def recorded_batches():
            batches = itertools.islice(loader, train_batches) if split == 'train' else loader
            for batch in batches:
                ids.extend(str(key) for key in (batch['image_id'] if isinstance(batch, dict) else batch[15]))
                yield batch

        return dataset, recorded_batches()

    SemanticCrossAttentionFusion.forward = traced_fusion
    DynamicSpeaker.__init__ = traced_speaker
    datasets.create_dataset = tracked_create
    prediction = attempt/'captions'/'val.json'
    plan = read(attempt/'replay_request.json')
    script = Path.cwd()/'test_card_spot.py'
    sys.argv = [str(script), '--cfg', str(attempt/'config.json'), '--model', 'sgc_card',
                '--snapshot_path', plan['checkpoint'], '--split', 'val', '--result_json', str(prediction)]
    try:
        if split == 'val':
            # The registered VAL predictions came from train_card_spot.py, which
            # disables cuDNN. Apply that setting to the replay only; leave the
            # checked-in frozen evaluator and the formal TEST path untouched.
            source = script.read_text(encoding='utf8')
            before = 'torch.backends.cudnn.enabled  = True'
            if source.count(before) != 2:
                raise ValueError('Unexpected standalone evaluator cuDNN settings')
            source = source.replace(before, 'torch.backends.cudnn.enabled = False')
            exec(compile(source, str(script), 'exec'),
                 dict(__name__='__main__', __file__=str(script), __package__=None))
        else:
            runpy.run_path(str(script), run_name='__main__')
        result = {key: {'sha256': trace[key].hexdigest(), 'calls': calls[key]} for key in TARGETS}
        write(attempt/'trace.json', dict(result, ids=ids, split=split), immutable=True)
    finally:
        SemanticCrossAttentionFusion.forward = fusion_forward
        DynamicSpeaker.__init__ = speaker_init
        datasets.create_dataset = create_dataset


def replay_inference(baseline, output, history_report, dataset, seed, train_batches, tolerance):
    """Run only after separately authorizing actual checkpoint use and GPU replay."""
    from utils.a0_grid_history import BASELINE, COUNTS, DATASETS, require
    from utils.semantic_controls import A0_GRID_PROTOCOL

    baseline = Path(baseline).resolve()
    output = Path(output).resolve()
    history_path = Path(history_report).resolve()
    history = read(history_path)
    require(dataset in DATASETS and seed in SEEDS and train_batches > 0 and math.isfinite(tolerance)
            and tolerance >= 0, 'Invalid inference replay registration')
    require(history['datasets'][dataset]['status'] == 'pending_replay'
            and history['train_val_current_sample_bytes_checked']
            and history['current_baseline_source_bytes_checked'] and history['current_scorer_checked'],
            'Complete static history validation is required before replay')
    key = 'runs/dense_local/dense_local_%s_seed%d' % (dataset, seed)
    archived = history['runs'][key]
    item = archived['frozen_item']
    require(archived['status'] == 'pending_replay'
            and sha256_file(item['checkpoint']) == item['checkpoint_sha256']
            and sha256_file(item['manifest']) == item['manifest_sha256'],
            'Static checkpoint or manifest identity changed before replay')
    original = _source_runtime(baseline)
    current = execution_identity(PROJECT, A0_GRID_PROTOCOL)
    original_execution = read(Path(history['history_root'])/'training.json')['execution']
    require(original['source'] == original_execution['source'] and original['source']['commit'] == BASELINE,
            'Baseline executable source differs from the original frozen training')
    for identity in (original, current):
        require(all(identity['runtime'][k] == original_execution['runtime'][k]
                    for k in ('python', 'torch', 'numpy', 'cuda', 'device')),
                'Replay requires the registered historical Python, PyTorch, NumPy and GPU environment')
    current_scorer = scorer_identity()
    require(current_scorer == read(archived['test_score'])['scorer'],
            'Current scorer fingerprint differs from the published historical identity')
    manifest = read(item['manifest'])
    allowed_ids = {split: {row['sample_id'] for row in manifest['samples'] if row['split'] == split}
                   for split in ('train', 'val')}
    require(tuple(map(len, allowed_ids.values())) == COUNTS[dataset][:2], 'Replay TRAIN/VAL manifest grid differs')
    require(baseline not in output.parents and Path(history['history_root']).resolve() not in output.parents
            and output not in (baseline, Path(history['history_root']).resolve()),
            'Replay outputs must be isolated from historical assets')
    output.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='inference-%s-%d-' % (dataset, seed), dir=str(output)))
    report = {
        'key': key, 'dataset': dataset, 'seed': seed, 'kind': 'checkpoint_inference_replay',
        'history_report_sha256': sha256_file(history_path), 'checkpoint_sha256': item['checkpoint_sha256'],
        'historical_validation_prediction_sha256': archived['validation_prediction_sha256'],
        'baseline_execution': original, 'current_execution': current, 'scorer': current_scorer,
        'validation_metric_tolerance': tolerance, 'trace_tolerance': 'exact', 'train_batches': train_batches,
        'validation_cudnn_enabled': False,
        'attempt': str(attempt), 'splits': {}, 'passed': False,
    }
    write(attempt/'registration.json', report, immutable=True)
    try:
        for split in ('train', 'val'):
            split_dir = attempt/split
            split_dir.mkdir()
            folders = []
            for name, source, identity in (('baseline', baseline, original), ('group_00', PROJECT, current)):
                folder = split_dir/name
                cfg = copy.deepcopy(item['config'])
                cfg['exp_dir'] = str(folder/'evaluation')
                if name == 'group_00':
                    cfg['train']['protocol_id'] = A0_GRID_PROTOCOL
                    cfg['train']['a0_grid_group'] = '00'
                write(folder/'config.json', cfg, immutable=True)
                write(folder/'replay_request.json', {
                    'config': cfg, 'execution': identity,
                    **{k: item[k] for k in ('checkpoint', 'checkpoint_sha256', 'manifest', 'manifest_sha256')},
                }, immutable=True)
                # Keep the selected checkout first on sys.path, while importing its
                # own evaluator in a process isolated from the other checkout.
                boot = 'import runpy, sys; sys.path.insert(0, "."); runpy.run_path(sys.argv.pop(1), run_name="__main__")'
                command = [sys.executable, '-c', boot, str(Path(__file__).resolve()),
                           '--worker', str(folder), '--split', split, '--train-batches', str(train_batches)]
                with (folder/'console.log').open('x', encoding='utf8') as log:
                    subprocess.run(command, cwd=str(source), stdout=log, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PROJECT_DIR=str(source), PYTHONDONTWRITEBYTECODE='1'),
                                   check=True)
                folders.append(folder)
            ordered = [read(p/'trace.json')['ids'] for p in folders]
            require(ordered[0] == ordered[1] and len(ordered[0]) == len(set(ordered[0])),
                    'Replay sample order differs or contains duplicate IDs')
            expected = set(ordered[0]) if split == 'train' else allowed_ids[split]
            require(expected and expected <= allowed_ids[split], 'Replay sampled outside registered TRAIN/VAL split')
            report['splits'][split] = _compare_inference(*folders, archived, split, expected, tolerance)
        report['passed'] = all(r['passed'] for r in report['splits'].values())
    except (Exception, KeyboardInterrupt) as error:
        report['error'] = repr(error)
        write(attempt/'replay.json', report, immutable=True)
        raise
    write(attempt/'replay.json', report, immutable=True)
    require(report['passed'], 'Checkpoint inference replay differs; see '+str(attempt/'replay.json'))
    return attempt/'replay.json'


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        worker = argparse.ArgumentParser()
        worker.add_argument('--worker', required=True, type=Path)
        worker.add_argument('--split', required=True, choices=('train', 'val'))
        worker.add_argument('--train-batches', required=True, type=int)
        args = worker.parse_args()
        _worker(args.worker, args.split, args.train_batches)
        return
    from utils.a0_grid_history import DATASETS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--history-report', type=Path, required=True)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--seed', choices=SEEDS, type=int, required=True)
    parser.add_argument('--train-batches', type=int, default=2)
    parser.add_argument('--validation-metric-atol', type=float, required=True)
    args = parser.parse_args()
    print(replay_inference(args.baseline_source, args.output, args.history_report, args.dataset, args.seed,
                           args.train_batches, args.validation_metric_atol))


if __name__ == '__main__':
    main()
