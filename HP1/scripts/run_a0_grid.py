#!/usr/bin/env python3
"""Run the separate A0 semantic grid series after the corresponding authorization."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile

if '--dry-run' in sys.argv:
    sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.run_rsaca_supplement import execute, publish, test_one
from utils import rsaca_supplement as shared
from utils.a0_grid_protocol import (
    DATASETS, OFFICIAL, STRATA_SHA256, contrasts, matrix_entries, ranking, validation_groups,
)
from utils.checkpoint_integrity import sha256_file
from utils.experiment_tracking import cfg_to_plain
from utils.semantic_control_audit import metrics, read, verify_frozen_files, write
from utils.semantic_controls import (
    A0_GRID_GROUPS, A0_GRID_PROTOCOL, A0_GRID_SERIES, A0_GRID_TRIAL, SEEDS, a0_grid_configuration,
)

TRIAL_UPDATES = 650


def digest_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256_file(path)}


def verified(record):
    if digest_record(record['path']) != record:
        raise ValueError('Changed evidence: '+record['path'])
    return read(record['path'])


def old_key(dataset, seed):
    return 'runs/dense_local/dense_local_%s_seed%d' % (dataset, seed)


def schedule(root, reuse=(), trial=False, **filters):
    rows = [dict(dataset=d, seed=s, group=g, key=p.relative_to(root).as_posix(),
                 action='reuse' if d in reuse and g == '00' else 'train')
            for d,s,g,p in selected(root, trial=trial, **filters)]
    return dict(total=len(rows), new_training=sum(row['action'] == 'train' for row in rows),
                runs=rows)


def selected(root, dataset=None, group=None, seed=None, trial=False):
    result = matrix_entries(root, dataset, group, seed)
    if trial:
        result = [(d,s,g,p) for d,s,g,p in result if s == SEEDS[0]]
    if not result:
        raise ValueError('No prescribed runs match the filter')
    return result


def preflight(root, trial, history_root=None, decision=None):
    import torch
    if not torch.cuda.is_available():
        raise ValueError('Authorized A0 preflight requires CUDA')
    if (root/'frozen.json').exists():
        raise ValueError('Experiment is already frozen')
    execution = shared.execution_identity(PROJECT, A0_GRID_PROTOCOL)
    scorer = shared.scorer_identity()
    entries = selected(root, trial=trial)
    groups = validation_groups(PROJECT)
    if not history_root:
        raise ValueError('Historical manifest root is required for input re-binding')
    source_lock = read(history_root/'training.json')
    reused, decisions, trial_receipts = {}, {}, {}
    if not trial:
        from utils.a0_grid_history import audit_history
        history = audit_history(history_root, verify_inputs=False, verify_scorer=True)
        for d in DATASETS:
            trial_root = root.parent/A0_GRID_TRIAL
            receipt = digest_record(trial_root/('admitted_'+d+'.json'))
            details = verified(receipt)
            if details['execution'] != execution or details['scorer'] != scorer or details['dataset'] != d:
                raise ValueError('Technical trial identity changed: '+d)
            verify_frozen_files(details)
            trial_receipts[d] = receipt
            decisions[d] = digest_record(decision/d/'decision.json')
            record = verified(decisions[d])
            if record['dataset'] != d or record['execution'] != execution:
                raise ValueError('Historical replay decision identity differs: '+d)
            verify_frozen_files(record)
            if record['outcome'] == 'reuse':
                if history['datasets'][d]['status'] != 'pending_replay':
                    raise ValueError('Static history inadmissible for '+d)
                for seed in SEEDS:
                    key = old_key(d,seed)
                    run = history['runs'][key]
                    if (record['runs'][key]['checkpoint_sha256'] != run['checkpoint_sha256']
                            or not record['runs'][key]['passed']):
                        raise ValueError('Replay receipt differs from historical run: '+key)
                    reused[f'runs/00/a0_00_{d}_seed{seed}'] = run
            elif record['outcome'] != 'retrain' or not record.get('reason'):
                raise ValueError('A0 baseline route remains undecided: '+d)
    inputs, digests, configs, prepared = {}, {}, {}, {}
    for d,s,g,p in entries:
        cfg = a0_grid_configuration(PROJECT, root/'runs', d, s, g, os.environ)
        if trial:
            cfg.train.max_iter = cfg.train.total_steps = TRIAL_UPDATES
            cfg.train.snapshot_interval = cfg.train.save_interval = cfg.train.eval_interval = TRIAL_UPDATES
            cfg.train.log_interval = 1
        if d not in inputs:
            manifest = shared.get_inputs(cfg, trial=trial)
            path = root/'inputs'/f'{d}_fusion.json'
            inputs[d] = {'fusion': str(path)}
            prepared[d] = path, manifest
            old_path = source_lock['inputs'][d]['fusion']
            if sha256_file(old_path) != source_lock['input_digests'][old_path]:
                raise ValueError('Historical input manifest changed: '+d)
            original = read(old_path)
            splits = ('train','val') if trial else ('train','val','test')
            if tuple(len(shared.split_ids(manifest, sp)) for sp in splits) != OFFICIAL[d][:len(splits)]:
                raise ValueError('Official split size differs: '+d)
            if set(shared.split_ids(manifest,'val')) != set(groups[d]['ids']):
                raise ValueError('Validation IDs differ from registered strata: '+d)
            if (original['artifacts'] != manifest['artifacts'] or
                    [row for row in original['samples'] if row['split'] in splits] != manifest['samples']):
                raise ValueError('Visual/semantic source, A/B order, split or reference differs from frozen A0: '+d)
        configs[p.relative_to(root).as_posix()] = cfg_to_plain(cfg)
    for path, manifest in prepared.values():
        publish(path,manifest)
        digests[str(path)] = sha256_file(path)
    publish(root/'training.json', dict(protocol_id=A0_GRID_PROTOCOL, configurations=configs,
            execution=execution, scorer=scorer, inputs=inputs, input_digests=digests,
            reused=reused, decisions=decisions, technical_trials=trial_receipts,
            strata_sha256=STRATA_SHA256, comparison='11−00 within dataset and seed', trial=trial))


def checked_lock(root):
    lock = read(root/'training.json')
    if (lock['protocol_id'] != A0_GRID_PROTOCOL or lock['strata_sha256'] != STRATA_SHA256
            or lock['trial'] != (root.name == A0_GRID_TRIAL)
            or lock['execution'] != shared.execution_identity(PROJECT, A0_GRID_PROTOCOL)
            or lock['scorer'] != shared.scorer_identity()):
        raise ValueError('Experiment training lock differs')
    return lock


def preserve_failure(root, run):
    target = root/'failed_training'
    target.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=run.name+'-', dir=str(target)))
    run.rename(attempt/'training')
    write(attempt/'retry.json', dict(original=str(run), reason='incomplete run, restart from seed',
                                   recorded_at=shared.now()), immutable=True)
    return attempt


@contextmanager
def exclusive_run(root, name):
    import os
    if os.name=='nt':
        from utils.hp_store import exclusive
        claim=root/'claims'/name
        claim.parent.mkdir(parents=True,exist_ok=True)
        claim.touch(exist_ok=True)
        with exclusive(claim):yield
        return
    import fcntl
    claim = root/'claims'/name
    claim.parent.mkdir(parents=True, exist_ok=True)
    with claim.open('a',encoding='utf-8') as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another process is acting on '+name) from error
        yield


def train_one(root, run, request, retry, trial):
    with exclusive_run(root,run.name):
        if run.is_dir() and any(run.iterdir()):
            summary = run/'run_summary.json'
            if summary.is_file():
                observed = read(summary)
                if observed.get('status') == 'completed' and observed.get('final_global_step') == request['train']['max_iter']:
                    if read(run/'request_config.json') != request:
                        raise ValueError('Completed run identity differs')
                    return
            if not retry:
                raise ValueError('Incomplete run retained. Re-invoke with --retry-incomplete to start from initial weights')
            preserve_failure(root, run)
        path = run/'request_config.json'
        publish(path, request)
        execute('train_card_spot.py', '--cfg', path, '--model', 'sgc_card', '--output_dir', run)


def trial_admit(root, lock, dataset):
    for d in (dataset,) if dataset else DATASETS:
        files, audits = {}, {}
        initial = None
        for _, _, arm, run in selected(root, dataset=d, trial=True):
            evidence = read(run/'a0_trial_receipt.json')
            summary = read(run/'run_summary.json')
            if (summary['status'] != 'completed' or summary['final_global_step'] != TRIAL_UPDATES
                    or evidence['post_warmup_finite_updates'] < 100 or not evidence['tail_batch']
                    or not evidence['validation_rng_restored'] or evidence['nonfinite_updates']
                    or not evidence['validation_finite'] or evidence['validation_count'] != OFFICIAL[d][1]):
                raise ValueError('Technical trial checks incomplete: '+str(run))
            current = read(run/'initial_parameter_summary.json')
            if initial is None:
                initial = current
            if current != initial:
                raise ValueError('Technical trial initialization differs: '+str(run))
            prediction = read(run/'validation_prediction_identity.json')[str(TRIAL_UPDATES)]
            if sha256_file(prediction['prediction']) != prediction['prediction_sha256']:
                raise ValueError('Trial validation prediction changed')
            metrics(read(Path(prediction['prediction']).parent/'metrics.json'))
            for path in (run/'a0_trial_receipt.json', run/'run_summary.json',
                         run/'initial_parameter_summary.json', Path(prediction['prediction']),
                         Path(prediction['prediction']).parent/'metrics.json'):
                files[str(path)] = sha256_file(path)
            audits[arm] = evidence
        files[str(root/'training.json')] = sha256_file(root/'training.json')
        publish(root/('admitted_'+d+'.json'), dict(dataset=d, execution=lock['execution'],
                scorer=lock['scorer'], files=files, results=audits))


def reuse_item(record):
    item = dict(record['frozen_item'])
    files = dict(item['files'])
    for path_key, sha_key in (('checkpoint','checkpoint_sha256'), ('test_prediction','test_prediction_sha256'),
                              ('test_score','test_score_sha256')):
        files[record[path_key]] = record[sha_key]
    for point in record['validation_points']:
        if 'snapshot_path' in point:
            files[point['snapshot_path']] = point['snapshot_sha256']
    verify_frozen_files({'files':files})
    return dict(item, reuse=True, strict_load=True, files=files, historical=record)


def freeze(root, lock):
    pending = root/'frozen.json'
    if pending.exists() and (root/'frozen_identity.json').exists():
        shared.read_frozen(root)
        return
    runs, rows, initial, actual = {}, [], {}, {}
    for entry in lock['decisions'].values():
        verify_frozen_files(verified(entry))
    for d,s,g,run in matrix_entries(root):
        key = run.relative_to(root).as_posix()
        request = lock['configurations'][key]
        path = Path(lock['inputs'][d]['fusion'])
        if sha256_file(path) != lock['input_digests'][str(path)]:
            raise ValueError('Training input changed')
        manifest = read(path)
        cfg = shared.eval_config(request,root,d,s,g)
        if d not in actual:
            actual[d] = shared.get_inputs(cfg, decode=False)
        if actual[d] != manifest:
            raise ValueError('Registered data changed: '+d)
        if key in lock['reused']:
            record = lock['reused'][key]
            item = reuse_item(record)
            initial_record = read(record['initial_file'])
            if sha256_file(record['initial_file']) != record['initial_file_sha256']:
                raise ValueError('Historical initial parameter identity changed')
        else:
            provenance = run/'supplement_training_provenance.json'
            if read(provenance) != dict(key=key, training_sha256=sha256_file(root/'training.json'),
                                        manifest_sha256=sha256_file(path)):
                raise ValueError('Training provenance changed: '+key)
            item = shared.run_evidence(run,request,A0_GRID_SERIES,manifest)
            initial_record = item.pop('initial')
            item.update(checkpoint=str(Path(item['original_checkpoint']).resolve()), manifest=str(path),
                        manifest_sha256=sha256_file(path), config=cfg_to_plain(cfg))
            item['files'].update({str(p): sha256_file(p) for p in (provenance,path,root/'training.json')})
            shared.check_checkpoint(dict(item, initial=initial_record), cfg, request)
            item['strict_load'] = True
        pairing = {name: initial_record[name] for name in ('change_detector','speaker')}
        if initial.setdefault((d,s),pairing) != pairing:
            raise ValueError('Initial parameters differ: '+key)
        rows.append(dict(dataset=d,seed=s,arm=g,metrics=item['validation_metrics'],step=item['step']))
        runs[key] = item
    payload = shared.freeze_payload(root, dict(series=A0_GRID_SERIES, runs=runs, errors=[], rows=rows,
              ranking=ranking(rows), execution=lock['execution'], scorer=lock['scorer'],
              training_sha256=sha256_file(root/'training.json'), validation_groups_sha256=STRATA_SHA256))
    if pending.exists():
        previous = read(pending)
        payload['frozen_at'] = previous['frozen_at']
        if previous != payload:
            raise ValueError('Incomplete freeze differs from the independently rechecked matrix')
    publish(pending,payload)
    publish(root/'frozen_identity.json',{'sha256':sha256_file(pending)})


def frozen_checked(root):
    payload = shared.read_frozen(root)
    if (payload['execution'] != shared.execution_identity(PROJECT,A0_GRID_PROTOCOL)
            or payload['scorer'] != shared.scorer_identity()
            or payload['training_sha256'] != sha256_file(root/'training.json')):
        raise ValueError('Frozen configuration/execution identity changed')
    return payload


def score_rows(root, payload):
    scores, rows = {}, []
    for d,s,g,run in matrix_entries(root):
        item = payload['runs'][run.relative_to(root).as_posix()]
        if item.get('reuse'):
            verify_frozen_files(item)
            values = metrics(item['historical']['test_metrics'])
        else:
            cfg = shared.node(item['config'])
            target = shared.training_run(cfg)
            prediction = target/'captions'/'test.json'
            if shared.admit(PROJECT,cfg,item['checkpoint'],prediction) != 'complete':
                raise ValueError('Incomplete test coverage: '+run.name)
            values = metrics(read(target/'test_score.json')['metrics'])
        scores[d,g,s] = values
        rows.append(dict(dataset=d, seed=s, group=g, metrics=values, reused=bool(item.get('reuse'))))
    return scores,rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=lambda x:Path(x).resolve(),required=True)
    parser.add_argument('--stage',choices=('matrix','config','preflight','train','trial-admit','select','freeze','test','summary'),required=True)
    parser.add_argument('--dataset',choices=DATASETS)
    parser.add_argument('--group',choices=A0_GRID_GROUPS)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--reuse',action='append',choices=DATASETS,default=[])
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--trial',action='store_true')
    parser.add_argument('--history-root',type=lambda x:Path(x).resolve())
    parser.add_argument('--decision-root',type=lambda x:Path(x).resolve())
    parser.add_argument('--retry-incomplete',action='store_true')
    parser.add_argument('--reference-judgments',type=Path)
    parser.add_argument('--reference-judgments-sha256')
    parser.add_argument('--prediction-judgments',type=Path)
    parser.add_argument('--summary-output',type=Path)
    parser.add_argument('--sensitivity',action='store_true')
    args = parser.parse_args()
    root = args.root/(A0_GRID_TRIAL if args.trial else A0_GRID_SERIES)
    filters = dict(dataset=args.dataset,group=args.group,seed=args.seed)
    if args.stage == 'config':
        configs = {p.relative_to(root).as_posix():
                   cfg_to_plain(a0_grid_configuration(PROJECT,root/'runs',d,s,g,os.environ))
                   for d,s,g,p in selected(root,**filters)}
        print(json.dumps(configs,indent=2))
        return
    if args.stage == 'matrix' or args.dry_run:
        print(json.dumps(schedule(root,args.reuse,trial=args.trial,**filters),indent=2))
        return
    if args.trial and args.stage not in ('preflight','train','trial-admit'):
        parser.error('Technical trial is train/validation only')
    if args.stage in ('preflight','freeze','summary') and any(v is not None for v in filters.values()):
        parser.error('This stage requires the full run matrix')
    if args.history_root and (args.root == args.history_root or args.history_root in args.root.parents or root == args.history_root or args.history_root in root.parents
                              or root in args.history_root.parents):
        parser.error('The output must be independent of historical data')
    if args.stage == 'preflight':
        if not args.trial and not args.decision_root:
            parser.error('Formal preflight needs recorded decisions for both historical baselines')
        preflight(root,args.trial,args.history_root,args.decision_root)
        return
    if args.stage in ('test','summary'):
        payload = frozen_checked(root)
        if args.stage == 'summary':
            scores,rows = score_rows(root,payload)
            report = dict(frozen_sha256=sha256_file(root/'frozen.json'), rows=rows,
                          ranking=payload['ranking'], paired=contrasts(scores,payload['ranking']))
            from utils.a0_grid_report import external_comparison, frozen_diagnostics, judgment_report
            report['external_comparison'] = external_comparison(PROJECT,scores,payload['ranking'])
            report['diagnostics'] = frozen_diagnostics(PROJECT,root,payload,args.sensitivity)
            report['judgments'] = judgment_report(PROJECT,args.reference_judgments,
                args.reference_judgments_sha256,args.prediction_judgments)
            summary_path = (args.summary_output or root/'summary.json').resolve()
            if summary_path.parent != root:
                raise ValueError('Summary output must be inside the registered experiment root')
            publish(summary_path,report)
            return
        for _,_,_,run in selected(root,**filters):
            item = payload['runs'][run.relative_to(root).as_posix()]
            if item.get('reuse'):
                verify_frozen_files(item)
            else:
                with exclusive_run(root,run.name):
                    test_one(root,item,args.retry_incomplete)
        return
    lock = checked_lock(root)
    if args.stage == 'freeze':
        freeze(root,lock)
        return
    if (root/'frozen.json').exists():
        raise ValueError('Training or selection forbidden after freeze')
    if args.stage == 'trial-admit':
        if not args.trial or args.group or args.seed:
            parser.error('Technical admission requires all four technical trial groups')
        trial_admit(root,lock,args.dataset)
        return
    for _,_,_,run in selected(root,**filters,trial=args.trial):
        key = run.relative_to(root).as_posix()
        if key in lock['reused']:
            continue
        if args.stage == 'select':
            with exclusive_run(root,run.name):
                if not (run/'best_snapshot_p1.json').is_file():
                    execute('scripts/select_best_snapshot_p1.py','--exp-dir',run,'--protocol-id',A0_GRID_PROTOCOL)
        elif args.stage == 'train':
            train_one(root,run,lock['configurations'][key],args.retry_incomplete,args.trial)


if __name__ == '__main__':
    main()
