"""Verify archived dense_local runs without loading models or scoring captions."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile

from scripts.select_best_snapshot_p1 import validation_rows
from utils.checkpoint_integrity import sha256_file
from utils.experiment_tracking import stable_hash
from utils.rsaca_supplement import node, scorer_identity, verified_score
from utils.semantic_control_audit import read, source_identity, verify_frozen_files, write
from utils.semantic_controls import REFERENCE, SEEDS, SUPPLEMENT_PROTOCOL


BASELINE = 'b3ac0be5462073a0c203515a9765cf7c2190a984'
DATASETS = ('second_cc', 'levir_mci')
COUNTS = {'second_cc': (8438, 1190, 1227), 'levir_mci': (6815, 1333, 1929)}
SPLITS = ('train', 'val', 'test')
# Independent anchors from the author's archived formal test delivery.
FROZEN_SHA256 = 'fee6c089a1f274a1954db7e4088b0e4bc4c49e29ade1657d9e6e465781249c72'
SCORE_SHA256 = {
    'dense_local_levir_mci_seed1111': '65240294855d564e064b3a275ec441f48172e53a68e028809dcb4109a295d22b',
    'dense_local_levir_mci_seed2222': '68b836bdbbd705cc20f96aa8f66afee641f764e2f3040646bcd6685f1c629396',
    'dense_local_levir_mci_seed3333': '2b6777f8b478dd4f87bf245395c087fad1d920b3f69a754fdbc7d1618592e374',
    'dense_local_second_cc_seed1111': 'fb8b126f6cf48b975c220aec941e9514e08e2112b2f530ca1b25e1019f8fb43d',
    'dense_local_second_cc_seed2222': '5a131fe93cd9ead33cb8305a0d645b8057188e5da9a7e80650e21df4dce7b0f3',
    'dense_local_second_cc_seed3333': '05baf9f0defa925c95ba5a56fb11f1397eac522a91e914c2b5c8a4790d314eec',
}
REPLAY_REQUIRED = (
    'same-initialization TRAIN mini-trajectory: batch IDs, caption indices, learning rates, '
    'loss, gradients, updated parameters, validation RNG state',
    'historical selected checkpoint on TRAIN/VAL: features, gates, logits, greedy captions',
    'register numeric tolerances before opening replay results',
    'bind current validation scorer and document historical per-point fingerprint gaps',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_local_archive(path):
    """Check the original locally archived freeze and six score receipts in-place."""
    prefix = 'CARD-rsaca-supplement-output/new-ablation/'
    expected = {prefix + 'frozen.json': FROZEN_SHA256}
    expected.update({
        prefix + 'evaluations/dense_local/' + key + '/test_score.json': value
        for key, value in SCORE_SHA256.items()
    })
    verified = {}
    with tarfile.open(path) as archive:
        for item in archive:
            if item.name in expected:
                require(item.isfile() and item.name not in verified, 'Duplicate or invalid archive entry: '+item.name)
                with archive.extractfile(item) as handle:
                    digest = hashlib.sha256(handle.read()).hexdigest()
                require(digest == expected[item.name], 'Independent archive digest mismatch: '+item.name)
                verified[item.name] = digest
    require(verified == expected, 'Independent archive evidence is incomplete')
    return {'archive': str(Path(path).resolve()), 'verified': verified}


def _input_binding(manifest, request, dataset, verify_inputs):
    require(not manifest['missing'], 'Historical input manifest records missing files')
    artifacts = manifest['artifacts']
    for key, entry in artifacts.items():
        require(entry['path'] == request['data'][key], 'Configuration input path mismatch: '+key)
        require(sha256_file(entry['path']) == entry['sha256'], 'Current input artifact mismatch: '+key)
    data = node(request['data'])
    splits = read(data.splits_json)
    ids = {split: [] for split in SPLITS}
    indices = {split: [] for split in SPLITS}
    if verify_inputs:
        from datasets.rcc_dataset_transformer_levir import RCCDataset
        reader = RCCDataset.__new__(RCCDataset)
        reader.semantic_map_root = data.semantic_map_root or data.semantic_img_dir
        reader.s_img_dir = data.semantic_img_dir
        reader.semantic_diff_root = data.semantic_diff_root
        reader.semantic_diff_phase = data.semantic_diff_phase
    verified_files = 0
    for row in manifest['samples']:
        split, index, sample_id = row['split'], row['index'], row['sample_id']
        filename = splits['idx_to_filename'][index]
        require((splits['idx_to_split'][index], Path(filename).name) == (split, sample_id),
                'Archived input split or ID mismatch: '+sample_id)
        ids[split].append(sample_id)
        indices[split].append(index)
        expected = row['visual'] + row['semantic']
        require(len(row['visual']) == 2 and len(row['semantic']) == (2 if dataset == 'second_cc' else 1),
                'Archived input phase count mismatch: '+sample_id)
        if not verify_inputs or split == 'test':
            continue
        visual = [reader._resolve_feature_path(root, split, phase, filename)
                  for root, phase in ((data.default_feature_dir, data.default_phase),
                                      (data.semantic_feature_dir, data.semantic_phase))]
        if data.semantic_diff_only:
            semantic = [reader._resolve_semantic_diff_path(split, filename)]
        else:
            semantic = [reader._resolve_semantic_path(split, phase, filename)
                        for phase in (data.semantic_before_phase, data.semantic_after_phase)]
        for path, entry in zip(visual + semantic, expected):
            require(path and str(Path(path)) == entry['path'] and sha256_file(path) == entry['sha256'],
                    'Current TRAIN/VAL phase or bytes mismatch: %s/%s (%s)' % (split, sample_id, path))
            verified_files += 1
    require(tuple(map(len, ids.values())) == COUNTS[dataset], 'Official input split counts differ')
    require(len({i for split_ids in ids.values() for i in split_ids}) == sum(COUNTS[dataset]),
            'Archived input IDs repeat across splits')
    require(all(indices[split] == list(map(str, splits[split])) for split in SPLITS),
            'Archived input split order differs from the original split file')
    return ids, verified_files


def _run_binding(root, run, frozen, training, manifest, ids):
    key = run.relative_to(root).as_posix()
    item = frozen['runs'][key]
    request = training['configurations'][key]
    training_sha = sha256_file(root/'training.json')
    require(read(run/'supplement_training_provenance.json') == {
        'key': key, 'training_sha256': training_sha, 'manifest_sha256': item['manifest_sha256'],
    }, 'Training provenance mismatch')
    require(item['strict_load'], 'Historical strict-load receipt is absent')
    verify_frozen_files(item)
    require(read(run/'request_config.json') == request == read(run/'resolved_config.json'),
            'Historical training request differs from the lock')
    require(read(run/'actual_model_config.json') == item['training_config'],
            'Historical actual configuration differs from the freeze')
    summary = read(run/'run_summary.json')
    require((summary['status'], summary['final_global_step'], summary['dataset'], summary['seed'],
             summary['experiment_name']) == ('completed', 10000, request['data']['dataset'],
                                              request['train']['seed'], run.name),
            'Historical completion identity differs')
    points = validation_rows(run/'val_metrics.csv', REFERENCE, exp_dir=str(run))
    selection = read(item['selection'])
    require((selection['protocol_id'], selection['selection_metric_split'], selection['selection_strategy'],
             selection['selection']['reference'], selection['selection']['tie_break']) ==
            (SUPPLEMENT_PROTOCOL, 'validation', 'five_metric_equal_weight_log', REFERENCE, 'earlier_step'),
            'Historical selection protocol differs')
    candidates = {row['iter']: row for row in selection['candidates']}
    require(len(candidates) == len(selection['candidates']) == len(points), 'Historical checkpoint count differs')
    for row in points:
        recorded = candidates[row['iter']]
        require(all(row[k] == recorded[k] for k in row if k != 'score')
                and math.isclose(row['score'], recorded['score'], rel_tol=0, abs_tol=5e-15),
                'Historical checkpoint or selection row identity differs')
    selected = min(points, key=lambda row: (-row['score'], row['iter']))
    require(selection['best'] == candidates[selected['iter']] and
            (item['step'], item['checkpoint_sha256'], item['checkpoint_size'],
             item['checkpoint'], item['original_checkpoint'], item['validation_metrics']) ==
            (selected['iter'], selected['snapshot_sha256'], selected['snapshot_size_bytes'],
             selected['snapshot_path'], selected['snapshot_path'], selected['metrics']),
            'Frozen selection differs from recomputed validation winner')
    initial_file = run/'initial_parameter_summary.json'
    initial = read(initial_file)
    require((initial['seed'], initial['protocol_id']) == (request['train']['seed'], SUPPLEMENT_PROTOCOL),
            'Historical initialization key differs')
    sibling = root/'runs'/'rsaca'/run.name.replace('dense_local_', 'rsaca_', 1)
    require(initial == read(sibling/'initial_parameter_summary.json'), 'Historical shared initial parameters differ')
    expected_model = {
        'num_semantic_classes': 8, 'semantic_fusion_dense_local_access': True,
        'semantic_fusion_reliability_gate': True, 'semantic_fusion_global_token_mode': 'all_mean',
        'semantic_fusion_detach_reliability_inputs': False, 'semantic_fusion_gate_whole_adapter': True,
    }
    require(all(item['training_config']['model'][name] == value for name, value in expected_model.items()),
            'Historical execution is not the dense_local A0')
    reference = manifest['artifacts']['eval_anno_path']
    validation = read(run/'validation_prediction_identity.json')
    require(set(validation) == {str(row['iter']) for row in points}, 'Historical validation prediction grid differs')
    val_ids = set(ids['val'])
    val_binding = (len(val_ids), stable_hash(sorted(val_ids)), reference['path'], reference['sha256'])
    for entry in validation.values():
        require((entry['count'], entry['sample_ids_sha256'], entry['reference'], entry['reference_sha256']) ==
                val_binding, 'Historical validation IDs or reference mismatch')
        prediction = Path(entry['prediction'])
        require(run in prediction.resolve().parents and item['files'][str(prediction)] == entry['prediction_sha256'],
                'Historical validation path or digest mismatch')
        predicted_ids = [str(row['image_id']) for row in read(prediction)]
        require(len(predicted_ids) == len(val_ids) and set(predicted_ids) == val_ids,
                'Historical validation prediction IDs differ')
    require(validation[str(item['step'])]['prediction'] == item['validation_prediction'],
            'Selected validation prediction does not match the selected step')
    output = root/'evaluations'/'dense_local'/run.name
    test_identity = read(output/'prediction_identity.json')['identity']
    expected_test = {
        'checkpoint_sha256': item['checkpoint_sha256'], 'step': item['step'],
        'selection_sha256': item['selection_sha256'], 'frozen_sha256': FROZEN_SHA256,
        'prediction_sha256': sha256_file(output/'captions'/'test.json'),
        'reference_sha256': reference['sha256'], 'sample_ids_sha256': stable_hash(sorted(ids['test'])),
        'count': len(ids['test']), 'split': 'test',
    }
    require(all(test_identity[k] == v for k, v in expected_test.items()), 'Frozen test receipt identity mismatch')
    score_file = output/'test_score.json'
    require(sha256_file(score_file) == SCORE_SHA256[run.name], 'Archived and server test score receipts disagree')
    score = verified_score(output, test_identity, frozen['scorer'])
    return {
        'status': 'pending_replay', 'historical_run': key, 'seed': request['train']['seed'],
        'historical_training_sha256': training_sha, 'historical_manifest': item['manifest'],
        'historical_manifest_sha256': item['manifest_sha256'],
        'initial_sha256': stable_hash({key: initial[key] for key in ('change_detector', 'speaker')}),
        'initial_file_sha256': item['files'][str(initial_file)],
        'initial_file': str(initial_file),
        'frozen_item': item,
        'original_request': request,
        'checkpoint': item['checkpoint'], 'checkpoint_sha256': item['checkpoint_sha256'],
        'selection': item['selection'], 'selection_sha256': item['selection_sha256'],
        'step': item['step'], 'validation_metrics': item['validation_metrics'],
        'validation_points': points, 'validation_prediction': item['validation_prediction'],
        'validation_prediction_sha256': item['files'][item['validation_prediction']],
        'test_prediction': str(output/'captions'/'test.json'),
        'test_prediction_sha256': test_identity['prediction_sha256'], 'test_identity': test_identity,
        'test_score': str(score_file), 'test_score_sha256': SCORE_SHA256[run.name],
        'test_metrics': score['metrics'],
    }


def audit_history(root, *, verify_inputs=True, baseline_source=None, verify_scorer=False):
    """Static checks can only produce pending replay or dataset-wide retrain candidates."""
    root = Path(root).resolve()
    results = {
        'history_root': str(root), 'baseline': BASELINE, 'archive_frozen_sha256': FROZEN_SHA256,
        'runs': {}, 'datasets': {}, 'replay_required': REPLAY_REQUIRED,
        'official_test_contents_parsed': False, 'weights_deserialized': False,
        'train_val_current_sample_bytes_checked': verify_inputs,
        'current_baseline_source_bytes_checked': baseline_source is not None,
        'current_scorer_checked': verify_scorer,
    }
    global_error = None
    try:
        frozen = read(root/'frozen.json')
        lock = read(root/'training.json')
        require(sha256_file(root/'frozen.json') == FROZEN_SHA256
                and read(root/'frozen_identity.json')['sha256'] == FROZEN_SHA256,
                'Historical freeze differs from independently archived identity')
        source = lock['execution']['source']
        require(lock['execution'] == frozen['training_identity'] and lock['protocol_id'] == SUPPLEMENT_PROTOCOL
                and source['commit'] == BASELINE and not source['dirty_execution'],
                'Historical training identity is not the frozen A0 source')
        if baseline_source is not None:
            require(source_identity(baseline_source) == source, 'Frozen baseline source bytes differ')
        if verify_scorer:
            require(scorer_identity() == frozen['scorer'], 'Current scorer fingerprint differs from historical test scorer')
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        global_error = str(error)
    for dataset in DATASETS:
        failures = {}
        verified_files = 0
        ids = None
        try:
            require(global_error is None, global_error)
            first_key = 'runs/dense_local/dense_local_%s_seed%d' % (dataset, SEEDS[0])
            path = frozen['runs'][first_key]['manifest']
            manifest = read(path)
            require(path == lock['inputs'][dataset]['fusion']
                    and sha256_file(path) == lock['input_digests'][path], 'Input manifest digest or role differs')
            ids, verified_files = _input_binding(manifest, lock['configurations'][first_key], dataset, verify_inputs)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            failures['inputs'] = str(error)
        for seed in SEEDS:
            key = 'runs/dense_local/dense_local_%s_seed%d' % (dataset, seed)
            try:
                require(ids is not None, 'Dataset input binding did not pass')
                require(frozen['runs'][key]['manifest'] == path
                        and lock['configurations'][key]['data'] == lock['configurations'][first_key]['data'],
                        'Within-dataset seed input identity differs')
                results['runs'][key] = _run_binding(root, root/key, frozen, lock, manifest, ids)
            except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
                results['runs'][key] = {'historical_run': key, 'seed': seed, 'status': 'static_failed', 'error': str(error)}
                failures[str(seed)] = str(error)
        status = 'retrain_candidates' if failures else 'pending_replay'
        results['datasets'][dataset] = {
            'status': status, 'errors': failures, 'train_val_current_sample_files_checked': verified_files,
            'test_input_scope': 'historical manifest and receipts only',
            'retrain_candidates': [
                {'dataset': dataset, 'group': '00', 'seed': seed} for seed in SEEDS
            ] if failures else [],
        }
    return results


def _verify_inference_receipt(path, archived, historical_report, execution, dataset, seed):
    receipt = read(path)
    require(receipt['passed'] is True and receipt['kind'] == 'checkpoint_inference_replay'
            and receipt['dataset'] == dataset and receipt['seed'] == seed
            and receipt['key'] == archived['historical_run']
            and receipt['checkpoint_sha256'] == archived['checkpoint_sha256']
            and receipt['historical_validation_prediction_sha256'] == archived['validation_prediction_sha256']
            and receipt['history_report_sha256'] == sha256_file(historical_report)
            and receipt['current_execution'] == execution,
            'Inference replay identity does not match the static historical run and current execution')
    require(set(receipt['splits']) == {'train', 'val'} and Path(receipt['attempt']) == path.parent
            and receipt['trace_tolerance'] == 'exact', 'Inference replay split or attempt mismatch')
    files = {str(path): sha256_file(path)}
    for split, report in receipt['splits'].items():
        require(report['passed'] is True and report['split'] == split and not report['greedy_mismatched_ids']
                and report['trace_exact'] == {'features': True, 'gates': True, 'logits': True}
                and report['sample_count'] > 0 and set(report['outputs']) == {'baseline', 'group_00'},
                'Inference replay comparison failed: '+split)
        for version, identity in report['outputs'].items():
            folder = path.parent/split/version
            for p, field in ((folder/'captions'/'val.json', 'predictions_sha256'),
                             (folder/'trace.json', 'trace_sha256')):
                require(sha256_file(p) == identity[field], 'Inference replay artifact changed: '+str(p))
                files[str(p)] = identity[field]
    validation = receipt['splits']['val']
    require(validation['sample_count'] == COUNTS[dataset][1]
            and all(not ids for ids in validation['archival_greedy_mismatched_ids'].values())
            and all(abs(delta) <= receipt['validation_metric_tolerance']
                    for deltas in validation['archival_metric_delta'].values() for delta in deltas.values()),
            'Replay does not reproduce the historical validation observations')
    return files


def decide_reuse(project, decision_root, history_report, dataset, outcome, *,
                 baseline_source=None, trajectory_root=None, inference_receipts=(), reason=None):
    """Bind the dataset-wide explicit decision. Static evidence alone cannot admit reuse."""
    from utils.rsaca_supplement import execution_identity
    from utils.semantic_controls import A0_GRID_PROTOCOL

    project = Path(project).resolve()
    history_path = Path(history_report).resolve()
    history = read(history_path)
    historic_root = Path(history['history_root']).resolve()
    decision_root = Path(decision_root).resolve()
    require(decision_root != historic_root and historic_root not in decision_root.parents,
            'Decision output may not be placed in historical evidence')
    require(dataset in DATASETS and outcome in ('reuse', 'retrain'), 'Invalid dataset or decision')
    execution = execution_identity(project, A0_GRID_PROTOCOL)
    files = {str(history_path): sha256_file(history_path)}
    decision = {'dataset': dataset, 'execution': execution, 'outcome': outcome, 'runs': {}, 'files': files}
    if outcome == 'retrain':
        require(reason and reason.strip(), 'Explain the explicit decision to retrain all three 00 seeds')
        decision['reason'] = reason.strip()
    else:
        require(baseline_source and trajectory_root and len(inference_receipts) == len(SEEDS),
                'Reuse requires baseline source plus inference and trajectory receipts for all three seeds')
        current = audit_history(historic_root, baseline_source=baseline_source, verify_scorer=True)
        require(current['datasets'][dataset]['status'] == history['datasets'][dataset]['status'] == 'pending_replay',
                'Current dataset static identity failed or differs from the registered evidence')
        by_seed = {}
        for path in map(Path, inference_receipts):
            path = path.resolve()
            seed = read(path)['seed']
            require(seed in SEEDS and seed not in by_seed, 'Duplicate or invalid replay receipt seed')
            by_seed[seed] = path
        for seed in SEEDS:
            key = 'runs/dense_local/dense_local_%s_seed%d' % (dataset, seed)
            archived = history['runs'][key]
            require(archived == current['runs'][key], 'Current historical asset identity changed: '+key)
            files.update(_verify_inference_receipt(by_seed[seed], archived, history_path, execution, dataset, seed))
            trajectory = Path(trajectory_root).resolve()/dataset/('seed%d' % seed)/'comparison.json'
            comparison = read(trajectory)
            require((comparison['dataset'], comparison['seed'], comparison['passed'], comparison['execution']) ==
                    (dataset, seed, True, execution), 'Training trajectory failed or has the wrong identity: '+key)
            require(bool(comparison['files']), 'Training trajectory receipt lacks artifact identity: '+key)
            verify_frozen_files(comparison)
            files.update(comparison['files'])
            files[str(trajectory)] = sha256_file(trajectory)
            decision['runs'][key] = {'checkpoint_sha256': archived['checkpoint_sha256'], 'passed': True}
    destination = decision_root/dataset/'decision.json'
    if destination.is_file():
        require(read(destination) == decision, 'Existing immutable reuse decision differs')
    else:
        write(destination, decision, immutable=True)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--history-root', type=Path)
    inputs.add_argument('--local-archive', type=Path)
    inputs.add_argument('--decision-root', type=Path)
    parser.add_argument('--baseline-source', type=Path)
    parser.add_argument('--verify-current-scorer', action='store_true')
    parser.add_argument('--skip-current-train-val-sample-hashes', action='store_true')
    parser.add_argument('--history-report', type=Path)
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--outcome', choices=('reuse', 'retrain'))
    parser.add_argument('--trajectory-root', type=Path)
    parser.add_argument('--inference-receipt', type=Path, action='append', default=[])
    parser.add_argument('--reason')
    args = parser.parse_args()
    if args.local_archive:
        report = audit_local_archive(args.local_archive)
    elif args.decision_root:
        if not (args.history_report and args.dataset and args.outcome):
            parser.error('--decision-root requires --history-report, --dataset and --outcome')
        report = decide_reuse(Path(__file__).resolve().parents[1], args.decision_root, args.history_report,
                              args.dataset, args.outcome, baseline_source=args.baseline_source,
                              trajectory_root=args.trajectory_root, inference_receipts=args.inference_receipt,
                              reason=args.reason)
    else:
        report = audit_history(args.history_root, baseline_source=args.baseline_source,
                               verify_inputs=not args.skip_current_train_val_sample_hashes,
                               verify_scorer=args.verify_current_scorer)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
